"""Single maximal-coordinate gear row, with static endpoint indices."""

from collections import namedtuple
from dataclasses import dataclass
from math import pi
from types import SimpleNamespace

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.primitives.prim_recip import emit_recip_or
from neuron_sim.primitives.prim_trig import emit_atan2
from neuron_sim.primitives.vector_math import kernel as _math
from neuron_sim.runtime import conv as _conv
from neuron_sim.types import Binding

BINDING = Binding('maximal_gear_joint',
                  ('xpos', 'xquat', 'local_anchor', 'velocity', 'omega', 'inv_inertia', 'inv_mass',
                   'local_axis', 'hinge', 'ratio', 'reference', 'beta', 'dt', 'valid'),
                  ('coordinate', 'speed', 'position_error', 'velocity_error', 'effective_mass', 'impulse',
                   'velocity', 'omega', 'committed'))
GearJointResult = namedtuple('GearJointResult', BINDING.writes)
_OUTPUTS = (*BINDING.writes, 'bad_env')


@dataclass(frozen=True)
class GearModel:
    nbody: int
    body_id: tuple


def _inverse(cx, denominator, enabled):
    return emit_recip_or(cx, denominator, enabled, 0., seed=lambda ctx, value: ctx.binary('recip_exact', value),
                         steps=0)


def _choose(cx, mask, yes, no):
    result = cx.binary('copy', no)
    for col in range(3):
        cx.issue('copy_if', result.cols(col), yes.cols(col), mask)
    return result


def _twist(cx, base, tip, local, axis):
    op = cx.binary
    inverse = _math.emit_quat_inv(cx, base)
    left, right = inverse.cols(1, 3), tip.cols(1, 3)
    real = op('sub', op('mul', inverse.cols(0), tip.cols(0)), _math.emit_dot3(cx, left, right))
    pair = _math.emit_scale_add(cx, _math._scale(cx, inverse.cols(0), right), tip.cols(0), left)
    axial = _math.emit_dot3(cx, op('add', pair, _math.emit_cross(cx, left, right)), local)
    norm = op('add', op('mul', real), op('mul', axial))
    positive = op('greater', norm, op('fill', norm, 0.))
    signed = cx.select(op('lt', real, 0.), op('neg', axial), axial)
    absolute = op('abs', real)
    angle = op('scale', emit_atan2(cx, signed, absolute), 2.)
    cx.issue('copy_if', angle, op('fill', angle, pi), op('le', absolute, 0.))
    total = op('add', axis, _math.emit_rotate(cx, local, tip))
    scale = _inverse(cx, op('scale', norm, 2.), positive)
    twist = _choose(cx, positive, _math._scale(cx, scale, total), op('fill', total, 0.))
    return cx.select(positive, angle, 0.), twist, op('le', norm, 0.)


def _joint_rows(cx, indices):
    fields, op = cx.fields, cx.binary
    base, tip = indices.T

    def endpoints(name):
        return (_conv.gather_static(cx, fields[name], ids) for ids in (base, tip))

    quat0, quat1 = endpoints('xquat')
    pos0, pos1 = endpoints('xpos')
    vel0, vel1 = endpoints('velocity')
    rot0, rot1 = endpoints('omega')
    local, hinge = fields['local_axis'], fields['hinge']
    anchors = fields['local_anchor']
    axis = _math.emit_rotate(cx, local, quat0)
    arm0 = _math.emit_rotate(cx, anchors.cols(0, 3), quat0)
    arm1 = _math.emit_rotate(cx, anchors.cols(3, 3), quat1)
    reach = op('add', op('sub', pos1, pos0), arm1)
    slide = _math.emit_dot3(cx, axis, op('sub', reach, arm0))
    angle, twist, singular = _twist(cx, quat0, quat1, local, axis)
    linear = _choose(cx, hinge, op('fill', axis, 0.), axis)
    start = _choose(cx, hinge, twist, _math.emit_cross(cx, reach, axis))
    end = _choose(cx, hinge, twist, _math.emit_cross(cx, arm1, axis))
    speed = _math.emit_dot3(cx, linear, op('sub', vel1, vel0))
    cx.issue('add', speed, speed, _math.emit_dot3(cx, end, rot1))
    cx.issue('sub', speed, speed, _math.emit_dot3(cx, start, rot0))
    return cx.select(hinge, angle, slide), speed, linear, start, end, op('mul', hinge, singular)


def _bad_env(cx, values):
    finite = cx.binary('fill', values[0].rows(0, 1), 1.)
    for value in values:
        mask = cx.binary('lt', cx.binary('abs', value), float('inf'))
        rows = mask
        if mask.shape[1] > 1:
            rows = cx.temp(mask.shape[0], 1)
            cx.issue('min_cols', rows, mask)
        for row in range(rows.shape[0]):
            cx.issue('mul', finite, finite, rows.rows(row, 1))
    return cx.binary('le', finite, 0.)


def emit(cx, model, constants=()):
    fields, op = cx.fields, cx.binary
    indices = np.asarray(model.body_id)
    ratio = fields['ratio']
    initial = set(range(len(cx.shapes))) - cx.free
    coordinate, speed, linear, start, end, singular = _joint_rows(cx, indices)

    def combine(values):
        return op('add', values.rows(0, 1), op('mul', ratio, values.rows(1, 1)))

    position_error = op('sub', combine(coordinate), fields['reference'])
    velocity_error = combine(speed)
    weights = op('fill', speed, 1.)
    cx.issue('copy', weights.rows(1, 1), ratio)
    ignored = op('le', op('abs', ratio), 0.)
    undefined = op('add', singular.rows(0, 1), cx.select(ignored, op('fill', ratio, 0.), singular.rows(1, 1)))
    enabled = op('mul', fields['valid'], op('le', undefined, 0.))
    force = op('fill', fields['velocity'], 0.)
    torque = op('fill', fields['omega'], 0.)
    for ids, angular, sign in zip(indices.T, (start, end), ('sub', 'add'), strict=True):
        for target, row in ((force, linear), (torque, angular)):
            weighted = _math._scale(cx, weights, row)
            for joint, body in enumerate(ids):
                dst = target.rows(int(body), 1)
                cx.issue(sign, dst, dst, weighted.rows(joint, 1))
    move = _math._scale(cx, fields['inv_mass'], force)
    spin = _math.emit_mat_vec(cx, fields['inv_inertia'], torque)
    parts = op('add', _math.emit_dot3(cx, force, move), _math.emit_dot3(cx, torque, spin))
    response = parts.rows(0, 1)
    for body in range(1, model.nbody):
        response = op('add', response, parts.rows(body, 1))
    committed = op('mul', enabled, op('greater', response, op('fill', response, 0.)))
    mass = _inverse(cx, response, committed)
    bias = op('mul', op('mul', fields['beta'], position_error), _inverse(cx, fields['dt'], committed))
    residual = op('add', velocity_error, cx.select(committed, bias, 0.))
    impulse = op('mul', op('neg', mass), residual)
    scale = op('mul_rows', op('fill', parts, 1.), impulse)
    velocity = _math.emit_scale_add(cx, fields['velocity'], scale, move)
    omega = _math.emit_scale_add(cx, fields['omega'], scale, spin)
    floats = coordinate, speed, position_error, velocity_error, mass, impulse, velocity, omega
    results = *floats, committed, _bad_env(cx, floats)
    fields.update(zip(_OUTPUTS, results, strict=True))
    keep = initial | {tile.slot for tile in results}
    for slot, shape in enumerate(cx.shapes):
        if slot not in keep and slot not in cx.free:
            cx.release(_conv.Tile(slot, 0, shape[2], 0, shape[3]))


def build(m, G=1):
    ids = np.asarray(m.body_id)
    if ids.shape != (2, 2) or not np.issubdtype(ids.dtype, np.integer):
        raise ValueError('expected two pairs of integer body indices')
    if np.any((ids < 0) | (ids >= m.nbody)) or np.any(ids[:, 0] == ids[:, 1]):
        raise ValueError('expected distinct in-range bodies per joint')
    cx = _conv.Context(G)
    sizes = [(m.nbody, 3), (m.nbody, 4), (2, 6), (m.nbody, 3), (m.nbody, 3), (m.nbody, 9),
             (m.nbody, 1), (2, 3), (2, 1)] + [(1, 1)] * 5
    for name, size in zip(BINDING.reads, sizes, strict=True):
        cx.fields[name] = cx.temp(*size)
    emit(cx, m)
    shapes, ops = tuple(cx.shapes), tuple(cx.ops)
    outputs = tuple(cx.fields[name].slot for name in _OUTPUTS)
    cx.instructions['DMA'] += len(sizes) + len(outputs)

    @nki.jit
    def kernel(xpos, xquat, local_anchor, velocity, omega, inv_inertia, inv_mass, local_axis, hinge,
               ratio, reference, beta, dt, valid):
        slots = [nl.ndarray(shape, dtype=nl.float32, buffer=nl.sbuf) for shape in shapes]
        inputs = (xpos, xquat, local_anchor, velocity, omega, inv_inertia, inv_mass, local_axis, hinge,
                  ratio, reference, beta, dt, valid)
        for index in range(len(inputs)):
            nisa.dma_copy(dst=slots[index], src=inputs[index])
        _conv.execute_ops(slots, ops)
        result = []
        for slot in outputs:
            out = nl.ndarray(shapes[slot], dtype=nl.float32, buffer=nl.shared_hbm)
            nisa.dma_copy(dst=out, src=slots[slot])
            result.append(out)
        return tuple(result)

    return _conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions, cx.peak,
                        kernel, shapes[:len(sizes)], output_names=_OUTPUTS)


def run(xpos, xquat, local_anchor, velocity, omega, inv_inertia, inv_mass, body_id, local_axis, hinge,
        ratio, reference, beta, dt, valid, *, launch=None, G=1):
    """Pack broadcast inputs and launch the same physical batches at either simulation level."""
    count, bodies, _ = xpos.shape
    state = SimpleNamespace(nenv=count, xpos=xpos, xquat=xquat, velocity=velocity, omega=omega,
                            inv_inertia=inv_inertia, inv_mass=inv_mass)
    if any(value.dtype != np.float32 for name, value in vars(state).items() if name != 'nenv'):
        raise ValueError('expected float32 body arrays')
    state.local_anchor = np.broadcast_to(local_anchor, (count, 2, 2, 3))
    state.local_axis = np.broadcast_to(local_axis, (count, 2, 3))
    state.hinge = np.broadcast_to(hinge, (count, 2))
    state.valid = np.broadcast_to(valid, (count,))
    if state.hinge.dtype != np.bool_ or state.valid.dtype != np.bool_:
        raise ValueError('expected boolean hinge and valid')
    state.ratio, state.reference, state.beta, state.dt = (
        np.broadcast_to(np.asarray(value, np.float32), (count,)) for value in (ratio, reference, beta, dt))
    if np.any(state.valid & (state.dt <= 0)):
        raise ValueError('expected positive dt')
    kernel = build(GearModel(bodies, body_id), G)
    chunks = [[] for name in BINDING.writes]
    for args in kernel.batches(state):
        outputs = kernel.simulate_batch(*args) if launch is None else launch(kernel, *args)
        for parts, output in zip(chunks, outputs[:-1], strict=True):
            parts.append(output.reshape(128 * G, -1))
    tails = ((2,), (2,), (), (), (), (), (bodies, 3), (bodies, 3), ())
    values = [np.concatenate(parts)[:count].reshape(count, *tail) if parts else np.empty((0, *tail), np.float32)
              for parts, tail in zip(chunks, tails, strict=True)]
    values[-1] = values[-1].astype(bool)
    return GearJointResult(*values)
