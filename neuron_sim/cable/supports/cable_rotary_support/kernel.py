"""Runtime cable rotary supports with static slot-to-node connectivity."""

from math import tau
from typing import NamedTuple

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.runtime import conv as _conv
from neuron_sim.primitives.vector_math import kernel as _math
from neuron_sim.cable.core.cable_bending_geometry.kernel import _normalize
from neuron_sim.primitives.prim_rsqrt import emit_normalize3
from neuron_sim.primitives.prim_trig import _round_small, emit_atan2
from neuron_sim.types import Binding, make_data_class


class CableRotarySupport(NamedTuple):
    active: np.ndarray
    angle: np.ndarray
    spin: np.ndarray
    deflection: np.ndarray
    local_torque: np.ndarray
    torque: np.ndarray
    reaction: np.ndarray
    power: np.ndarray
    node_torque: np.ndarray
    fixed_reaction: np.ndarray


BINDING = Binding('cable_rotary_support', ('material', 'omega', 'support', 'support_omega', 'stiffness',
                  'damping', 'lower', 'upper', 'enabled', 'fixed', 'old_active', 'old_angle'),
                  CableRotarySupport._fields)
_Data = make_data_class(BINDING.reads + BINDING.writes)


def _masked(cx, mask, vector):
    result = cx.binary('fill', vector, 0.)
    for col in range(3):
        cx.issue('copy_if', result.cols(col), vector.cols(col), mask)
    return result


def _unwrap(cx, angle, previous):
    turns = cx.binary('sub', previous, angle)
    cx.issue('scale', turns, turns, 1. / tau)
    nearest = _round_small(cx, turns)
    cx.issue('scale', nearest, nearest, tau)
    cx.issue('add', angle, angle, nearest)
    _math._release(cx, turns, nearest)


def _angles(cx, axis, tangent, director, old):
    sine, resolved = _normalize(cx, axis, 4. * float(np.finfo(np.float32).eps))
    bend = cx.binary('copy', old)
    cx.issue('fill', bend.cols(2), bend.cols(2), 0.)
    fallback, length = emit_normalize3(cx, bend)
    for col in range(2):
        cx.issue('copy_if', fallback.cols(col), axis.cols(col), resolved)
    _math._release(cx, length, resolved, bend)
    swing = emit_atan2(cx, sine, tangent.cols(2))
    negative = cx.binary('neg', swing)
    undo = _math.emit_axis_angle_to_quat(cx, fallback, negative)
    straight = _math.emit_rotate(cx, director, undo)
    twist = emit_atan2(cx, straight.cols(1), straight.cols(0))
    projected = _math.emit_dot3(cx, old, fallback)
    _unwrap(cx, swing, projected)
    _unwrap(cx, twist, old.cols(2))
    angle = _math._scale(cx, swing, fallback)
    cx.issue('copy', angle.cols(2), twist)
    _math._release(cx, sine, fallback, swing, negative, undo, straight, twist, projected)
    return angle


def _response(cx, active, angle, spin):
    fields = cx.fields
    lower, upper = fields['lower'], fields['upper']
    below = cx.binary('greater', lower, angle)
    above = cx.binary('greater', angle, upper)
    clipped = cx.select(below, lower, angle)
    cx.issue('copy_if', clipped, upper, above)
    excess = cx.binary('sub', angle, clipped)
    deflection = _masked(cx, active, excess)
    _math._release(cx, below, above, clipped, excess)

    travel = cx.binary('greater', upper, lower)
    negative = cx.binary('lt', spin, 0.)
    away_lower = cx.binary('greater', angle, lower)
    away_upper = cx.binary('greater', upper, angle)
    away = cx.select(negative, away_lower, away_upper)
    cx.issue('mul', away, away, travel)
    zero = cx.binary('fill', spin, 0.)
    resisted = cx.select(away, zero, spin)
    spring = cx.binary('mul', fields['stiffness'], deflection)
    viscous = cx.binary('mul', fields['damping'], resisted)
    local = cx.binary('neg', spring)
    cx.issue('sub', local, local, viscous)
    _math._release(cx, travel, negative, away_lower, away_upper, away, zero, resisted, spring, viscous)
    fields.update(deflection=deflection, local_torque=local)
    return local


def emit(cx, nodes):
    fields = cx.fields
    inverse = _math.emit_mat_t(cx, fields['support'])
    relative = _math.emit_mat_mat(cx, inverse, fields['material'])
    cx.release(inverse)
    director, binormal, tangent = (_math._join(cx, *(relative.cols(col + 3 * row) for row in range(3)))
                                    for col in range(3))
    normal = _math.emit_cross(cx, director, binormal)
    determinant = _math.emit_dot3(cx, normal, tangent)
    zero = cx.binary('fill', determinant, 0.)
    positive = cx.binary('greater', determinant, zero)
    active = cx.temp(len(nodes), 1, nl.int32)
    cx.issue('fill', active, active, 0.)
    cx.issue('copy_if', active, fields['enabled'], positive)
    _math._release(cx, relative, binormal, normal, determinant, positive)
    axis = _math._join(cx, tangent.cols(1), tangent.cols(0), zero)
    cx.issue('neg', axis.cols(0), axis.cols(0))
    old = _masked(cx, fields['old_active'], fields['old_angle'])
    raw = _angles(cx, axis, tangent, director, old)
    angle = _masked(cx, active, raw)
    _math._release(cx, zero, axis, tangent, director, old, raw)

    velocity = _conv.gather_static(cx, fields['omega'], nodes)
    cx.issue('sub', velocity, velocity, fields['support_omega'])
    delta = _masked(cx, active, velocity)
    cx.release(velocity)
    spin = _math.emit_mat_t_vec(cx, fields['support'], delta)
    local = _response(cx, active, angle, spin)
    torque = _math.emit_mat_vec(cx, fields['support'], local)
    power = _math.emit_dot3(cx, torque, delta)
    cx.release(delta)
    total = cx.binary('fill', fields['omega'], 0.)
    _conv.scatter_add_static(cx, total, nodes, torque)
    balance = cx.binary('neg', total)
    fixed = _masked(cx, fields['fixed'], balance)
    cx.release(balance)
    fields.update(active=active, angle=angle, spin=spin, torque=torque, reaction=cx.binary('neg', torque),
                  power=power, node_torque=total, fixed_reaction=fixed)


def _empty_kernel(nnode, G):
    cx = _conv.Context(G)
    total = cx.temp(nnode, 3)
    cx.issue('fill', total, total, 0.)
    shape, ops = cx.shapes[0], tuple(cx.ops)
    cx.instructions['DMA'] = 2

    @nki.jit
    def kernel(omega):
        zero = nl.ndarray(shape, nl.float32, buffer=nl.sbuf)
        _conv.execute_ops([zero], ops)
        results = []
        for _index in range(2):
            result = nl.ndarray(shape, nl.float32, buffer=nl.shared_hbm)
            nisa.dma_copy(dst=result, src=zero)
            results.append(result)
        return tuple(results)

    return _conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions, cx.slot_bytes,
                        kernel, (shape,), input_names=('omega',), output_names=('node_torque', 'fixed_reaction'))


def build(nnode, node_id, G=1):
    indices = np.asarray(node_id)
    if indices.ndim != 1 or indices.dtype.kind not in 'iu' or any(not 0 <= node < nnode for node in indices):
        raise ValueError('expected one valid node index per slot')
    if not len(indices):
        return _empty_kernel(nnode, G)
    cx = _conv.Context(G)
    for name in BINDING.reads:
        rows = nnode if name in ('omega', 'fixed') else len(indices)
        mask = name in ('enabled', 'fixed', 'old_active')
        width = 1 if mask else (9 if name in ('material', 'support') else 3)
        cx.fields[name] = cx.temp(rows, width, nl.int32 if mask else nl.float32)
    emit(cx, indices.tolist())
    outputs = tuple(cx.fields[name].slot for name in BINDING.writes)
    shapes, dtypes, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    count = len(BINDING.reads)
    cx.instructions['DMA'] += count + len(outputs)

    @nki.jit
    def kernel(material, omega, support, support_omega, stiffness, damping, lower, upper, enabled, fixed,
               old_active, old_angle):
        inputs = (material, omega, support, support_omega, stiffness, damping, lower, upper, enabled, fixed,
                  old_active, old_angle)
        slots = [nl.ndarray(shape, dtypes[index], buffer=nl.sbuf) for index, shape in enumerate(shapes)]
        for index in range(count):
            nisa.dma_copy(dst=slots[index], src=inputs[index])
        _conv.execute_ops(slots, ops)
        results = []
        for index in outputs:
            result = nl.ndarray(shapes[index], dtypes[index], buffer=nl.shared_hbm)
            nisa.dma_copy(dst=result, src=slots[index])
            results.append(result)
        return tuple(results)

    return _conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions, cx.slot_bytes,
                        kernel, shapes[:count], tuple(np.dtype(kind) for kind in dtypes[:count]))


def prepare(material, node_id, omega, support, support_omega, stiffness, damping,
            lower=0, upper=0, enabled=True, fixed=False, previous=None):
    """Broadcast runtime fields without evaluating any support physics."""
    if material.ndim != 4 or material.shape[-2:] != (3, 3) or material.dtype != np.float32:
        raise ValueError('expected float32 material frames (nenv, nslot, 3, 3)')
    if omega.ndim != 3 or omega.shape[::2] != (len(material), 3) or omega.dtype != np.float32:
        raise ValueError('expected matching float32 angular velocities')
    slots = material.shape[:2]
    if np.shape(node_id) != slots[1:]:
        raise ValueError('expected one node per slot')
    enabled = np.broadcast_to(enabled, slots)
    fixed = np.broadcast_to(fixed, omega.shape[:2])
    if enabled.dtype != np.bool_ or fixed.dtype != np.bool_:
        raise ValueError('expected boolean masks')
    vectors = slots + (3,)
    support = np.broadcast_to(np.asarray(support, np.float32), material.shape)
    support_omega, stiffness, damping, lower, upper = (
        np.broadcast_to(np.asarray(value, np.float32), vectors)
        for value in (support_omega, stiffness, damping, lower, upper))
    if (any(low > high for low, high in zip(lower.flat, upper.flat, strict=True))
            or any(value < 0 for field in (stiffness, damping) for value in field.flat)):
        raise ValueError('expected ordered travel and nonnegative coefficients')
    if previous is None:
        old_active, old_angle = np.zeros(slots, bool), np.zeros(vectors, np.float32)
    else:
        old_active, old_angle = previous.active, previous.angle
        if old_angle.shape != vectors or old_angle.dtype != np.float32 or old_active.shape != slots:
            raise ValueError('expected matching history')
    return _Data(len(material), material.dtype, material, omega, support, support_omega, stiffness, damping,
                 lower, upper, enabled, fixed, old_active, old_angle, np.empty(slots, bool),
                 *(np.empty(vectors, np.float32) for _ in range(6)), np.empty(slots, np.float32),
                 np.empty_like(omega), np.empty_like(omega))


def run(material, node_id, omega, support, support_omega, stiffness, damping,
        lower=0, upper=0, enabled=True, fixed=False, previous=None):
    data = prepare(material, node_id, omega, support, support_omega, stiffness, damping,
                   lower, upper, enabled, fixed, previous)
    kernel = build(omega.shape[1], node_id)
    result = kernel.simulate(data) if omega.shape[1] else data
    return CableRotarySupport(*(getattr(result, name) for name in BINDING.writes))
