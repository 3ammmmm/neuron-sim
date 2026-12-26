"""Resident block Gauss-Seidel projection for rigid, triangle and segment anchors."""

from typing import NamedTuple

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.primitives.chol import kernel as _chol
from neuron_sim.runtime import conv as _conv
from neuron_sim.primitives.vector_math import kernel as _math
from neuron_sim.types import Binding, make_data_class


class JointResult(NamedTuple):
    point_velocity: np.ndarray
    response: np.ndarray
    rank_deficient: np.ndarray
    impulse: np.ndarray
    body_impulse: np.ndarray
    angular_impulse: np.ndarray
    cloth_impulse: np.ndarray
    cable_impulse: np.ndarray
    body_reaction: np.ndarray
    angular_reaction: np.ndarray
    cloth_reaction: np.ndarray
    cable_reaction: np.ndarray
    velocity: np.ndarray
    omega: np.ndarray
    cloth_velocity: np.ndarray
    cable_velocity: np.ndarray


BINDING = Binding('rigid_cloth_cable_joint', (
    'velocity', 'omega', 'xquat', 'inv_mass', 'inv_inertia', 'cloth_velocity', 'cloth_inv_mass',
    'cable_velocity', 'cable_inv_mass', 'local_anchor', 'weights', 'coordinate', 'compliance'), JointResult._fields)
_Data = make_data_class(BINDING.reads + BINDING.writes[:12])
_MASSES = ('inv_mass', 'inv_mass', 'cloth_inv_mass', 'cable_inv_mass')


def _rigid(cx, arm, mass, inertia):
    skew = cx.temp(1, 9)
    for axis in range(3):
        base = axis * 3
        head, tail = (axis + 1) % 3, (axis + 2) % 3
        cx.issue('fill', skew.cols(base + axis), mass, 0.)
        cx.issue('copy', skew.cols(base + head), arm.cols(tail))
        cx.issue('neg', skew.cols(base + tail), arm.cols(head))
    product = _math.emit_mat_mat(cx, skew, inertia)
    transpose = _math.emit_mat_t(cx, skew)
    rigid = _math.emit_mat_mat(cx, product, transpose)
    _math._release(cx, skew, product, transpose)
    for axis in range(3):
        entry = rigid.cols(4 * axis)
        cx.issue('add', entry, entry, mass)
    return rigid


def _factor(cx, rigid, fixed, sides, soft, response, rank):
    diagonal = []
    for side, nodes in enumerate(sides):
        total = cx.temp(1, 1)
        for index, (_, inverse, weight, _) in enumerate(nodes):
            term = cx.binary('mul', weight, weight)
            cx.issue('mul', term, term, inverse)
            if index:
                cx.issue('add', total, total, term)
            else:
                cx.issue('copy', total, term)
            cx.release(term)
        cx.issue('add', total, total, soft.cols(side))
        diagonal.append(total)
    null = [cx.binary('le', value, 0.) for value in diagonal]
    missing = [cx.binary('mul', fixed, mask) for mask in null]
    paired = cx.binary('mul', *null)
    zero = cx.binary('fill', fixed, 0.)
    cx.issue('copy_if', paired, zero, fixed)
    flags = cx.binary('add', *missing)
    cx.issue('add', flags, flags, paired)
    cx.issue('ge', rank, flags, 1.)
    _math._release(cx, flags, *null)
    lower = cx.temp(6, 6)
    for row in range(6):
        side, axis = divmod(row, 3)
        target = response.rows(row, 1)
        for offset in (0, 3):
            cx.issue('copy', target.cols(offset, 3), rigid.cols(axis * 3, 3))
        cx.issue('add', target.cols(row), target.cols(row), diagonal[side])
        work = lower.rows(row, 1)
        cx.issue('copy', work, target)
        cx.issue('add', work.cols(row), work.cols(row), missing[side])
        for col in range(3):
            same = work.cols(side * 3 + col)
            double = cx.binary('scale', same, 2.)
            cx.issue('copy_if', same, double, paired)
            cx.issue('copy_if', work.cols((1 - side) * 3 + col), zero, paired)
            cx.release(double)
    _math._release(cx, *diagonal, rigid, zero)
    inverse, failed = _chol.emit_factor(cx, lower)
    error = cx.temp(1, 1, nl.int32)
    cx.issue('fill', error, error, 2.)
    cx.issue('copy_if', rank, error, failed)
    _math._release(cx, error, failed)
    return lower, inverse, missing, paired


def _point(cx, linear, spin, arm):
    point = _math.emit_cross(cx, spin, arm)
    cx.issue('add', point, linear, point)
    return point


def _interpolate(cx, nodes, point=None):
    result = cx.temp(1, 3)
    for index, (speed, _, weight, _) in enumerate(nodes):
        value = speed if point is None else cx.binary('sub', point, speed)
        term = _math._scale(cx, weight, value)
        if index:
            cx.issue('add', result, result, term)
        else:
            cx.issue('copy', result, term)
        cx.release(term)
        if point is not None:
            cx.release(value)
    return result


def _solve(cx, point, sides, soft, impulse, lower, inverse, missing, paired):
    rhs = cx.temp(6, 1)
    zero = cx.binary('fill', paired, 0.)
    for side, nodes in enumerate(sides):
        residual = _interpolate(cx, nodes, point)
        correction = _math._scale(cx, soft.cols(side), impulse.rows(side, 1))
        cx.issue('sub', residual, residual, correction)
        for axis in range(3):
            entry = rhs.rows(side * 3 + axis, 1)
            cx.issue('copy', entry, residual.cols(axis))
            cx.issue('copy_if', entry, zero, missing[side])
        _math._release(cx, correction, residual)
    _math._release(cx, point, zero)
    for axis in range(3):
        left, right = rhs.rows(axis, 1), rhs.rows(axis + 3, 1)
        mean = cx.binary('add', left, right)
        cx.issue('scale', mean, mean, .5)
        cx.issue('copy_if', left, mean, paired)
        cx.issue('copy_if', right, mean, paired)
        cx.release(mean)
    _chol.emit_solve(cx, lower, inverse, rhs)
    delta = cx.temp(2, 3)
    for row in range(6):
        cx.issue('copy', delta.rows(row // 3, 1).cols(row % 3), rhs.rows(row, 1))
    cx.release(rhs)
    cx.issue('add', impulse, impulse, delta)
    return delta


def _commit(cx, speed, total, load, change):
    cx.issue('add', total, total, load)
    cx.issue('add', speed, speed, change)
    _math._release(cx, load, change)


def _reaction(cx, mask, total):
    reaction = cx.binary('fill', total, 0.)
    negative = cx.binary('neg', total)
    for axis in range(3):
        cx.issue('copy_if', reaction.cols(axis), negative.cols(axis), mask)
    cx.release(negative)
    return reaction


def emit(cx, bindings, iterations):
    fields = cx.fields
    count = len(bindings)
    if not count:
        for index, name in enumerate(BINDING.writes[-4:]):
            if name in fields:
                mask = cx.binary('le', fields[_MASSES[index]], 0.)
                total = cx.binary('fill', fields[name], 0.)
                fields[BINDING.writes[4 + index]] = total
                fields[BINDING.writes[8 + index]] = _reaction(cx, mask, total)
                cx.release(mask)
        return
    states = [fields[name] for name in BINDING.writes[-4:]]
    masses = [fields[name] for name in _MASSES]
    fixed = [cx.binary('le', mass, 0.) for mass in masses]
    speeds = [cx.binary('copy', state) for state in states]
    totals = [cx.binary('fill', state, 0.) for state in states]
    inertia = cx.temp(*fields['inv_inertia'].shape)
    cx.issue('fill', inertia, inertia, 0.)
    mobile = cx.binary('le', fixed[0], 0.)
    for col in range(9):
        cx.issue('copy_if', inertia.cols(col), fields['inv_inertia'].cols(col), mobile)
    cx.release(mobile)
    quats = _conv.gather_static(cx, fields['xquat'], bindings[:, 0])
    arms = _math.emit_rotate(cx, fields['local_anchor'], quats)
    cx.release(quats)
    fraction = fields['coordinate']
    complement = cx.binary('neg', fraction)
    cx.issue('offset', complement, complement, 1.)
    points = cx.temp(3 * count, 3)
    response = cx.temp(6 * count, 6)
    rank = cx.temp(count, 1, nl.int32)
    impulses = cx.temp(2 * count, 3)
    cx.issue('fill', impulses, impulses, 0.)
    blocks = []
    for joint, binding in enumerate(bindings.tolist()):
        owner = binding[0]
        arm = arms.rows(joint, 1)
        weights = fields['weights'].rows(joint, 1)
        basis = ([weights.cols(axis) for axis in range(3)], [complement.rows(joint, 1), fraction.rows(joint, 1)])
        sides = []
        for group, nodes in enumerate((binding[1:4], binding[4:]), 2):
            sides.append([(speeds[group].rows(node, 1), masses[group].rows(node, 1), weight,
                           totals[group].rows(node, 1))
                          for node, weight in zip(nodes, basis[group - 2], strict=True)])
        linear, spin = (speed.rows(owner, 1) for speed in speeds[:2])
        initial = [_point(cx, linear, spin, arm), *(_interpolate(cx, nodes) for nodes in sides)]
        for index, value in enumerate(initial):
            cx.issue('copy', points.rows(3 * joint + index, 1), value)
            cx.release(value)
        mass, tensor = masses[0].rows(owner, 1), inertia.rows(owner, 1)
        rigid = _rigid(cx, arm, mass, tensor)
        soft = fields['compliance'].rows(joint, 1)
        factor = _factor(cx, rigid, fixed[0].rows(owner, 1), sides, soft, response.rows(6 * joint, 6),
                         rank.rows(joint, 1))
        blocks.append((owner, linear, spin, arm, mass, tensor, sides, soft, factor))
    for _ in range(iterations):
        for joint, (owner, linear, spin, arm, mass, tensor, sides, soft, factor) in enumerate(blocks):
            point = _point(cx, linear, spin, arm)
            delta = _solve(cx, point, sides, soft, impulses.rows(2 * joint, 2), *factor)
            push = cx.binary('add', delta.rows(0, 1), delta.rows(1, 1))
            cx.issue('neg', push, push)
            twist = _math.emit_cross(cx, arm, push)
            _commit(cx, linear, totals[0].rows(owner, 1), push, _math._scale(cx, mass, push))
            _commit(cx, spin, totals[1].rows(owner, 1), twist, _math.emit_mat_vec(cx, tensor, twist))
            for side, nodes in enumerate(sides):
                for speed, inverse, weight, total in nodes:
                    load = _math._scale(cx, weight, delta.rows(side, 1))
                    _commit(cx, speed, total, load, _math._scale(cx, inverse, load))
            cx.release(delta)
    for *_, (lower, inverse, missing, paired) in blocks:
        _math._release(cx, lower, inverse, *missing, paired)
    _math._release(cx, arms, complement, inertia)
    reactions = []
    for mask, old, speed, total in zip(fixed, states, speeds, totals, strict=True):
        reactions.append(_reaction(cx, mask, total))
        for axis in range(3):
            cx.issue('copy_if', speed.cols(axis), old.cols(axis), mask)
        cx.release(mask)
    outputs = (points, response, rank, impulses, *totals, *reactions, *speeds)
    fields.update(zip(BINDING.writes, outputs, strict=True))


def build(bindings, nbody, ncloth, ncable, iterations=1, G=1):
    """Specialize topology and sweep count; all mechanical coefficients remain inputs."""
    bindings = np.asarray(bindings)
    if bindings.ndim != 2 or bindings.shape[1] != 6 or bindings.dtype.kind not in 'iu':
        raise ValueError('expected integer (joint, 6) bindings')
    if not isinstance(iterations, (int, np.integer)) or iterations < 0:
        raise ValueError('expected nonnegative integer iterations')
    for binding in bindings.tolist():
        for nodes, size in ((binding[:1], nbody), (binding[1:4], ncloth), (binding[4:], ncable)):
            if any(not 0 <= node < size for node in nodes):
                raise IndexError('joint index out of bounds')
            if len(set(nodes)) != len(nodes):
                raise ValueError('expected distinct nodes within each element')
    count = len(bindings)
    cx = _conv.Context(G)
    sizes = ((nbody, 3), (nbody, 3), (nbody, 4), (nbody, 1), (nbody, 9), (ncloth, 3), (ncloth, 1),
             (ncable, 3), (ncable, 1), (count, 3), (count, 3), (count, 1), (count, 2))
    for name, shape in zip(BINDING.reads, sizes, strict=True):
        if count or (shape[0] and name in (*_MASSES, *BINDING.writes[-4:])):
            cx.fields[name] = cx.temp(*shape)
    inputs = tuple(cx.fields)
    emit(cx, bindings, iterations)
    writes = tuple(name for name in BINDING.writes if name in cx.fields)
    outputs = tuple(cx.fields[name].slot for name in writes)
    shapes, dtypes, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    cx.instructions['DMA'] += len(inputs) + len(outputs)
    if cx.slot_bytes > _conv.CAPACITY:
        raise _conv.CapacityError(f'{cx.slot_bytes} bytes/partition exceeds {_conv.CAPACITY}')

    def launch(args):
        slots = [nl.ndarray(shape, dtypes[index], buffer=nl.sbuf) for index, shape in enumerate(shapes)]
        for index in range(len(inputs)):
            nisa.dma_copy(dst=slots[index], src=args[index])
        _chol.execute_ops(slots, ops)
        results = []
        for index in outputs:
            result = nl.ndarray(shapes[index], dtypes[index], buffer=nl.shared_hbm)
            nisa.dma_copy(dst=result, src=slots[index])
            results.append(result)
        return tuple(results)

    @nki.jit
    def kernel(velocity, omega, xquat, inv_mass, inv_inertia, cloth_velocity, cloth_inv_mass,
               cable_velocity, cable_inv_mass, local_anchor, weights, coordinate, compliance):
        return launch((velocity, omega, xquat, inv_mass, inv_inertia, cloth_velocity, cloth_inv_mass,
                       cable_velocity, cable_inv_mass, local_anchor, weights, coordinate, compliance))

    @nki.jit
    def isolated(arg0=None, arg1=None, arg2=None, arg3=None, arg4=None, arg5=None, arg6=None):
        return launch((arg0, arg1, arg2, arg3, arg4, arg5, arg6))

    return _conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions, cx.slot_bytes,
                        kernel if count else isolated, shapes[:len(inputs)], input_names=inputs, output_names=writes)


def prepare(velocity, omega, xquat, inv_mass, inv_inertia, cloth_velocity, cloth_inv_mass,
            cable_velocity, cable_inv_mass, bindings, local_anchor, weights, coordinate,
            *, compliance=0, iterations=1, G=1):
    states = velocity, omega, cloth_velocity, cable_velocity
    if any(value.dtype != np.float32 for value in states):
        raise TypeError('expected float32 velocities')
    nenv = len(velocity)
    if any(value.ndim != 3 or value.shape[::2] != (nenv, 3) for value in states) or velocity.shape != omega.shape:
        raise ValueError('expected (env, count, 3) velocities and matching rigid spin')
    kernel = build(bindings, velocity.shape[1], cloth_velocity.shape[1], cable_velocity.shape[1], iterations, G)
    shape = (nenv, len(bindings))

    def field(value, target):
        return np.broadcast_to(np.asarray(value, np.float32), target)

    bary = field(weights, (*shape, 3))
    fraction = field(coordinate, shape)
    if any(not 0 <= weight <= 1 for weight in bary.flat) or any(
            abs(sum(row) - 1) > 3 * np.finfo(np.float32).eps for row in bary.reshape(-1, 3)):
        raise ValueError('invalid barycentric weights')
    if any(not 0 <= value <= 1 for value in fraction.flat):
        raise ValueError('expected segment coordinate in [0, 1]')
    mass = field(inv_mass, velocity.shape[:2])
    cloth = field(cloth_inv_mass, cloth_velocity.shape[:2])
    cable = field(cable_inv_mass, cable_velocity.shape[:2])
    soft = field(compliance, (*shape, 2))
    for value in (mass, cloth, cable, soft):
        if any(not 0 <= item < np.inf for item in value.flat):
            raise ValueError('expected finite nonnegative inverse mass and compliance')
    data = _Data(nenv, velocity.dtype, velocity, omega, field(xquat, (*mass.shape, 4)), mass,
                 field(inv_inertia, (*mass.shape, 3, 3)), cloth_velocity, cloth, cable_velocity, cable,
                 field(local_anchor, (*shape, 3)), bary, fraction, soft, np.empty((*shape, 3, 3), np.float32),
                 np.empty((*shape, 6, 6), np.float32), np.empty(shape, np.int32), np.empty((*shape, 2, 3), np.float32),
                 *(np.empty_like(state) for state in states * 2))
    return kernel, data


def run(*args, **kwargs) -> JointResult:
    kernel, data = prepare(*args, **kwargs)
    result = kernel.simulate(data) if kernel.output_names else data
    if 2 in result.rank_deficient:
        raise ValueError('joint response is not numerically positive definite on its mobile modes')
    result = result.replace(rank_deficient=result.rank_deficient.astype(bool))
    return JointResult(*(getattr(result, name) for name in BINDING.writes))
