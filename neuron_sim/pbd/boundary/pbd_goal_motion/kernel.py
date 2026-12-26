"""Resident, batched XPBD projection against moving kinematic frames."""

from types import SimpleNamespace
from typing import NamedTuple

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.runtime import conv
from neuron_sim.primitives.vector_math import kernel as _math
from neuron_sim.primitives.prim_recip import emit_recip
from neuron_sim.primitives.prim_rsqrt import emit_normalize3
from neuron_sim.types import Binding


class GoalMotion(NamedTuple):
    predicted_position: np.ndarray
    position: np.ndarray
    velocity: np.ndarray
    target: np.ndarray
    multiplier: np.ndarray
    reaction_force: np.ndarray
    reaction_torque: np.ndarray


class Model(NamedTuple):
    particles: int
    frames: int
    bindings: np.ndarray
    iterations: int
    substeps: int


BINDING = Binding('pbd_goal_motion',
                  ('timestep', 'initial_position', 'initial_velocity', 'acceleration', 'inv_mass', 'reference',
                   'previous_pose', 'current_pose', 'weights', 'compliance', 'valid', 'constraint_valid'),
                  (*GoalMotion._fields, 'dynamic', 'active'))


def _masked(cx, vector, mask, default=0.):
    result = cx.binary('fill', vector, default)
    for col in range(vector.shape[1]):
        cx.issue('copy_if', result.cols(col), vector.cols(col), mask)
    return result


def _inverse(cx, denominator):
    return emit_recip(cx, denominator, seed=lambda ctx, value: ctx.binary('recip_exact', value), steps=0)


def _unit_pose(cx, pose):
    """Rescale extreme non-unit inputs by powers of two before squaring."""
    quat = pose.cols(3, 4)
    magnitude = cx.binary('abs', quat)
    cx.issue('neg', magnitude, magnitude)
    largest = cx.temp(quat.shape[0], 1)
    cx.issue('min_cols', largest, magnitude)
    cx.issue('neg', largest, largest)
    small = cx.binary('lt', largest, 2.**-40)
    large = cx.binary('ge', largest, 2.**40)
    factor = cx.binary('fill', largest, 1.)
    for mask, scale in ((small, 2.**100), (large, 2.**-100)):
        cx.issue('fill', largest, largest, scale)
        cx.issue('copy_if', factor, largest, mask)
    scaled = _math._scale(cx, factor, quat)
    _math._release(cx, magnitude, largest, small, large, factor)
    result = _math._normalize_quat(cx, scaled)
    cx.release(scaled)
    return result


def _rotation_path(cx, start, end, steps):
    last = _unit_pose(cx, end)
    if steps == 1:
        return [last]
    first = _unit_pose(cx, start)
    products = cx.binary('mul', first, last)
    dot = cx.temp(first.shape[0], 1)
    cx.issue('sum_cols', dot, products)
    flip = cx.binary('lt', dot, 0.)
    negative = cx.binary('neg', last)
    for col in range(4):
        cx.issue('copy_if', last.cols(col), negative.cols(col), flip)
    _math._release(cx, products, dot, flip, negative)
    if steps == 2:
        total = cx.binary('add', first, last)
        middle = _math._normalize_quat(cx, total)
        _math._release(cx, total, first)
        return [middle, last]
    arc = _math.emit_quat_sub(cx, last, first)
    axis, angle = emit_normalize3(cx, arc)
    stationary = cx.binary('le', angle, 0.)
    cx.release(arc)
    rotations = []
    for index in range(1, steps):
        partial = cx.binary('scale', angle, index / steps)
        delta = _math.emit_axis_angle_to_quat(cx, axis, partial)
        rotation = _math.emit_quat_mul(cx, first, delta)
        for col in range(4):
            cx.issue('copy_if', rotation.cols(col), first.cols(col), stationary)
        rotations.append(rotation)
        _math._release(cx, partial, delta)
    _math._release(cx, first, axis, angle, stationary)
    return [*rotations, last]


def _targets(cx, goals, rotation, fraction, active):
    fields = cx.fields
    origin = cx.binary('scale', fields['previous_pose'].cols(0, 3), 1. - fraction)
    offset = cx.binary('scale', fields['current_pose'].cols(0, 3), fraction)
    cx.issue('add', origin, origin, offset)
    centers = conv.gather_static(cx, origin, goals)
    orientations = conv.gather_static(cx, rotation, goals)
    _math._release(cx, origin, offset, rotation)
    rotated = _math.emit_rotate(cx, fields['reference'], orientations)
    arm = _masked(cx, rotated, active)
    cx.issue('add', centers, centers, arm)
    target = fields['target']
    cx.issue('fill', target, target, 0.)
    for axis in range(3):
        cx.issue('copy_if', target.cols(axis), centers.cols(axis), active)
    _math._release(cx, centers, orientations, rotated)
    return arm


def _project(cx, model, mass, weight, square, solve):
    fields = cx.fields
    multiplier = fields['multiplier']
    cx.issue('fill', multiplier, multiplier, 0.)
    if not model.iterations:
        return
    divisor = cx.binary('mul_rows', weight, square.cols(0))
    safe = cx.select(solve, divisor, 1.)
    stiffness = _inverse(cx, safe)
    soft = _masked(cx, fields['compliance'], solve)
    alpha = _math._scale(cx, stiffness, soft)
    _math._release(cx, divisor, safe, stiffness, soft)
    mass_xyz = cx.temp(*alpha.shape)
    solve_xyz = cx.temp(*alpha.shape)
    for axis in range(3):
        cx.issue('copy', mass_xyz.cols(axis), mass)
        cx.issue('copy', solve_xyz.cols(axis), solve)
    denominator = cx.binary('add', mass_xyz, alpha)
    safe = _masked(cx, denominator, solve, 1.)
    gain = _inverse(cx, safe)
    _math._release(cx, denominator, safe)
    delta = cx.temp(1, 3)
    residual = cx.temp(1, 3)
    for _ in range(model.iterations):
        for row, node in enumerate(model.bindings[:, 0]):
            point = fields['position'].rows(int(node), 1)
            value = multiplier.rows(row, 1)
            cx.issue('sub', delta, fields['target'].rows(row, 1), point)
            cx.issue('mul', residual, alpha.rows(row, 1), value)
            cx.issue('sub', delta, delta, residual)
            cx.issue('mul', delta, delta, gain.rows(row, 1))
            mask = solve_xyz.rows(row, 1)
            cx.issue('add', residual, value, delta)
            cx.issue('copy_if', value, residual, mask)
            cx.issue('mul', residual, delta, mass_xyz.rows(row, 1))
            cx.issue('add', residual, point, residual)
            cx.issue('copy_if', point, residual, mask)
    _math._release(cx, delta, residual, gain, alpha, mass_xyz, solve_xyz)


def emit(cx, model, constants):
    fields = cx.fields
    nodes, goals = model.bindings.T
    rows = len(nodes)
    step = cx.binary('scale', fields['timestep'], 1. / model.substeps)
    square = cx.binary('mul', step, step)
    inverse_step = _inverse(cx, step)
    zero = cx.binary('fill', fields['inv_mass'], 0.)
    positive = cx.binary('greater', fields['inv_mass'], zero)
    dynamic = fields['dynamic']
    cx.issue('fill', dynamic, dynamic, 0)
    cx.issue('copy_if', dynamic, fields['valid'], positive)
    _math._release(cx, zero, positive)
    clean_mass = cx.select(dynamic, fields['inv_mass'], 0.)
    mass = conv.gather_static(cx, clean_mass, nodes)
    cx.release(clean_mass)
    enabled = cx.temp(rows, 1, nl.int32)
    cx.issue('fill', enabled, enabled, 0)
    for row, node in enumerate(nodes):
        cx.issue('copy_if', enabled.rows(row, 1), fields['valid'].rows(int(node), 1),
                 fields['constraint_valid'].rows(row, 1))
    position, velocity = fields['position'], fields['velocity']
    original = _masked(cx, fields['initial_position'], fields['valid'])
    speed = _masked(cx, fields['initial_velocity'], dynamic)
    acceleration = _masked(cx, fields['acceleration'], dynamic)
    cx.issue('mul_rows', acceleration, acceleration, step)
    rotations = _rotation_path(cx, fields['previous_pose'], fields['current_pose'], model.substeps)
    for index, rotation in enumerate(rotations):
        weight = fields['weights'].rows(index * rows, rows)
        zero = cx.binary('fill', weight, 0.)
        positive = cx.binary('greater', weight, zero)
        active = fields['active']
        cx.issue('fill', active, active, 0)
        cx.issue('copy_if', active, enabled, positive)
        cx.issue('greater', positive, mass, zero)
        solve = cx.select(active, positive, 0.)
        _math._release(cx, zero, positive)
        fraction = float(np.float32((index + 1) / model.substeps))
        arm = _targets(cx, goals, rotation, fraction, active)
        predicted = fields['predicted_position']
        cx.issue('add', position, speed, acceleration)
        cx.issue('mul_rows', position, position, step)
        cx.issue('add', position, original, position)
        cx.issue('copy', predicted, original)
        for axis in range(3):
            cx.issue('copy_if', predicted.cols(axis), position.cols(axis), dynamic)
        cx.issue('copy', position, predicted)
        _project(cx, model, mass, weight, square, solve)
        cx.release(solve)
        cx.issue('sub', velocity, position, original)
        cx.issue('mul_rows', velocity, velocity, inverse_step)
        if index + 1 < model.substeps:
            cx.release(arm)
            cx.issue('copy', original, position)
            cx.issue('copy', speed, velocity)
    _math._release(cx, step, inverse_step, mass, enabled, original, speed, acceleration)
    factor = _inverse(cx, square)
    cx.issue('neg', factor, factor)
    reaction = cx.binary('mul_rows', fields['multiplier'], factor)
    moment = _math.emit_cross(cx, arm, reaction)
    for name, values in (('reaction_force', reaction), ('reaction_torque', moment)):
        total = fields[name]
        cx.issue('fill', total, total, 0.)
        conv.scatter_add_static(cx, total, goals, values)
    _math._release(cx, square, factor, reaction, arm, moment)


def build(m, G=1):
    """Specialize only the topology and iteration counts, never frame data."""
    cx = conv.Context(G)
    particles, frames, rows = m.particles, m.frames, len(m.bindings)
    shapes_in = ((1, 3), (particles, 3), (particles, 3), (particles, 3), (particles, 1), (rows, 3),
                 (frames, 7), (frames, 7), (m.substeps * rows, 1), (rows, 3), (particles, 1), (rows, 1))
    shapes_out = ((particles, 3),) * 3 + ((rows, 3),) * 2 + ((frames, 3),) * 2 + ((particles, 1), (rows, 1))
    for name, shape in zip(BINDING.reads + BINDING.writes, shapes_in + shapes_out, strict=True):
        mask = name in ('valid', 'constraint_valid', 'dynamic', 'active')
        cx.fields[name] = cx.temp(*shape, nl.int32 if mask else nl.float32)
    emit(cx, m, ())
    shapes, dtypes, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    outputs = tuple(cx.fields[name].slot for name in BINDING.writes)
    cx.instructions['DMA'] += len(shapes_in) + len(outputs)

    @nki.jit
    def goal_kernel(timestep, position, velocity, acceleration, inv_mass, reference, previous_pose, current_pose,
                    weights, compliance, valid, constraint_valid):
        slots = [nl.ndarray(shapes[index], dtype=dtypes[index], buffer=nl.sbuf) for index in range(len(shapes))]
        for index, field in enumerate((timestep, position, velocity, acceleration, inv_mass, reference, previous_pose,
                                       current_pose, weights, compliance, valid, constraint_valid)):
            nisa.dma_copy(dst=slots[index], src=field)
        conv.execute_ops(slots, ops)
        result = []
        for index in outputs:
            output = nl.ndarray(shapes[index], dtype=dtypes[index], buffer=nl.shared_hbm)
            nisa.dma_copy(dst=output, src=slots[index])
            result.append(output)
        return tuple(result)

    return conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions, cx.slot_bytes,
                       goal_kernel, shapes[:len(shapes_in)], (np.float32,) * 10 + (np.int32,) * 2)


def prepare(timestep, position, velocity, acceleration, inv_mass, reference, bindings, previous_pose, current_pose,
            weights, compliance, valid, constraint_valid, iterations, substeps):
    """Validate the inputs and pack physical rows, including empty topology padding."""
    for count, minimum in ((iterations, 0), (substeps, 1)):
        if isinstance(count, bool) or not isinstance(count, (int, np.integer)) or count < minimum:
            raise ValueError('expected nonnegative integer iterations and positive integer substeps')
    dt = np.asarray(timestep, dtype=np.float32)
    if dt.ndim or not np.isfinite(dt) or dt <= 0:
        raise ValueError('expected a finite positive scalar timestep')
    if (position.ndim != 3 or position.shape[2] != 3 or velocity.shape != position.shape
            or acceleration.shape != position.shape):
        raise ValueError('expected matching (E,P,3) particle vectors')
    envs, particles = position.shape[:2]
    if valid.shape != (envs, particles) or inv_mass.shape != valid.shape:
        raise ValueError('expected per-particle inverse mass and validity')
    if bindings.ndim != 2 or bindings.shape[1] != 2 or bindings.dtype.kind not in 'iu':
        raise ValueError('expected integer particle/frame pairs')
    if (previous_pose.shape != current_pose.shape or current_pose.ndim != 3
            or current_pose.shape[0] != envs or current_pose.shape[2] != 7):
        raise ValueError('expected matching (E,G,7) poses')
    frames, rows = current_pose.shape[1], len(bindings)
    nodes, goals = bindings.T
    if (bindings < 0).any() or (nodes >= particles).any() or (goals >= frames).any():
        raise ValueError('binding index out of range')
    if reference.shape != (envs, rows, 3) or compliance.shape != reference.shape:
        raise ValueError('expected (E,C,3) references and compliance')
    if constraint_valid.shape != (envs, rows) or weights.shape != (envs, substeps, rows):
        raise ValueError('expected (E,C) validity and (E,S,C) weights')
    if valid.dtype != np.bool_ or constraint_valid.dtype != np.bool_:
        raise ValueError('expected boolean validity masks')
    if any(array.dtype != np.float32 for array in (position, velocity, acceleration, inv_mass, reference,
                                                    previous_pose, current_pose, weights, compliance)):
        raise TypeError('kernel simulation requires float32 arrays')
    if not np.isfinite(inv_mass[valid]).all() or (inv_mass[valid] < 0).any():
        raise ValueError('expected finite nonnegative inverse masses')
    enabled = constraint_valid & valid[:, nodes]
    if (enabled[:, None] & ~((weights >= 0) & (weights <= 1))).any():
        raise ValueError('expected weights in [0,1]')
    used = enabled & (weights > 0).any(axis=1)
    if (not np.isfinite(reference[used]).all() or not np.isfinite(compliance[used]).all()
            or (compliance[used] < 0).any()):
        raise ValueError('expected finite offsets and finite nonnegative compliance')
    for pose in (previous_pose, current_pose):
        selected = pose[:, goals][used]
        if not np.isfinite(selected).all() or (selected[:, 3:] == 0).all(axis=1).any():
            raise ValueError('used poses require finite coordinates and nonzero quaternions')
    if not rows:
        bindings = np.zeros((1, 2), np.int32)
        reference = compliance = np.zeros((envs, 1, 3), np.float32)
        weights = np.zeros((envs, substeps, 1), np.float32)
        constraint_valid = np.zeros((envs, 1), bool)
        if not frames:
            previous_pose = current_pose = np.zeros((envs, 1, 7), np.float32)
        if not particles:
            position = velocity = acceleration = np.zeros((envs, 1, 3), np.float32)
            inv_mass = np.zeros((envs, 1), np.float32)
            valid = np.zeros((envs, 1), bool)
    model = Model(max(particles, 1), max(frames, 1), bindings, int(iterations), int(substeps))
    data = SimpleNamespace(nenv=envs, timestep=np.broadcast_to(dt, (envs, 3)), initial_position=position,
                           initial_velocity=velocity, acceleration=acceleration, inv_mass=inv_mass, reference=reference,
                           previous_pose=previous_pose, current_pose=current_pose, weights=weights,
                           compliance=compliance, valid=valid, constraint_valid=constraint_valid)
    return model, data


def pbd_goal_motion(timestep, position, velocity, acceleration, inv_mass, reference, bindings, previous_pose,
                    current_pose, weights, compliance, valid, constraint_valid, iterations, substeps) -> GoalMotion:
    """Launch one fused NKI simulation per 128 environments and return the seven goal-motion fields."""
    model, data = prepare(timestep, position, velocity, acceleration, inv_mass, reference, bindings, previous_pose,
                          current_pose, weights, compliance, valid, constraint_valid, iterations, substeps)
    sizes = (position.shape[1],) * 3 + (len(bindings),) * 2 + (current_pose.shape[1],) * 2
    if not data.nenv:
        return GoalMotion(*(np.empty((0, size, 3), np.float32) for size in sizes))
    kernel = build(model)
    batches = [kernel.simulate_batch(*args)[:7] for args in kernel.batches(data)]
    return GoalMotion(*(np.concatenate(parts)[:data.nenv, 0, :size] for size, parts in
                        zip(sizes, zip(*batches, strict=True), strict=True)))
