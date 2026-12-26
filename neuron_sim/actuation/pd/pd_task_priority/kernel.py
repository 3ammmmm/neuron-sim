"""Batched hierarchical PD on resident tiles, with persistent force stops."""

from collections import namedtuple

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.primitives.chol import kernel as _chol
from neuron_sim.runtime import conv as _conv
from neuron_sim.primitives.prim_recip import emit_recip
from neuron_sim.types import Binding, make_data_class

BINDING = Binding(
    'pd_task_priority',
    ('mass_response', 'jac', 'priority', 'xpos', 'initial_qvel', 'target_xpos', 'target_vel', 'kp', 'kd',
     'timestep', 'force_min', 'force_max', 'enabled', 'weight'),
    ('velocity', 'unmet', 'layer_force', 'layer_active', 'qfrc_actuator', 'qvel', 'active'),
)
_Data = make_data_class(BINDING.reads + BINDING.writes)
PriorityResult = namedtuple('PriorityResult', BINDING.writes)
_INTEGER = ('priority', 'enabled', 'layer_active', 'active')


def execute_ops(slots, ops):
    for instruction in ops:
        op, dest, left, right = instruction
        if op == 'priority_lt':
            nisa.tensor_tensor(dst=_conv._view(slots, dest), data1=_conv._view(slots, left),
                               data2=_conv._view(slots, right), op=nl.less, engine=nisa.engine.gpsimd)
        else:
            _chol.execute_ops(slots, (instruction,))


def _seed(cx, value):
    return cx.binary('recip_exact', value)


def emit(cx, model=None, constants=()):
    """Solve on the range of P using P H P + I - P, identity on the blocked subspace."""
    fields = cx.fields
    tasks, joints = fields['jac'].shape
    axes, rows = range(joints), range(tasks)

    def live():
        return set(range(len(cx.shapes))) - cx.free

    def release_except(saved, *vectors):
        retained = {tile.slot for vec in vectors for tile in vec}
        for slot in live() - saved - retained:
            shape = cx.shapes[slot]
            cx.release(_conv.Tile(slot, 0, shape[2], 0, shape[3]))

    resident = live()
    dt = fields['timestep']
    zero = cx.binary('fill', dt, 0.)
    one = cx.binary('fill', dt, 1.)
    select = cx.select

    def add(left, right):
        return cx.binary('add', left, right)

    def sub(left, right):
        return cx.binary('sub', left, right)

    def mul(left, right):
        return cx.binary('mul', left, right)

    def gt(left, right):
        return cx.binary('greater', left, right)

    def inverse(value):
        return emit_recip(cx, value, seed=_seed, steps=0)

    def vector(name):
        field = fields[name]
        return [field.rows(index, 1) for index in range(field.shape[0])]

    def matrix(name):
        return [[row.cols(axis) for axis in axes] for row in vector(name)]

    def dot(left, right):
        total = mul(left[0], right[0])
        for axis in range(1, joints):
            total = add(total, mul(left[axis], right[axis]))
        return total

    def mv(mat, vec):
        return [dot(row, vec) for row in mat]

    def clip(value, axis):
        return select(gt(value, upper[axis]), upper[axis], select(gt(lower[axis], value), lower[axis], value))

    mass, jac = matrix('mass_response'), matrix('jac')
    motion = [mv(mass, row) for row in jac]
    priority, pos, initial, goal, speed, kp, kd = map(vector, BINDING.reads[2:9])
    lower, upper, enabled, weight = map(vector, BINDING.reads[10:])
    enabled = [cx.binary('copy', flag) for flag in enabled]
    gain = [add(kd[row], mul(dt, kp[row])) for row in rows]
    target = [add(mul(kp[row], sub(goal[row], pos[row])), mul(kd[row], speed[row])) for row in rows]
    driven = [mul(enabled[row], mul(gt(weight[row], zero), gt(gain[row], zero))) for row in rows]
    cutoff = [cx.binary('scale', dot(row, row), ((tasks + joints) * 2.**-23)**2) for row in motion]
    identity = [[one if axis == col else zero for col in axes] for axis in axes]
    force, end = [zero] * joints, initial
    active = [sub(one, gt(upper[axis], lower[axis])) for axis in axes]
    snapshots, stops = matrix('layer_force'), matrix('layer_active')
    for name in ('layer_force', 'layer_active'):
        cx.issue('fill', fields[name], fields[name], 0.)

    def solve(protected, drive, damping, offset):
        free = [sub(one, bit) for bit in active]
        rank = free[0]
        for bit in free[1:]:
            rank = add(rank, bit)
        projector = [[free[axis] if axis == col else zero for col in axes] for axis in axes]
        for row in protected:
            direction = mv(projector, motion[row])
            norm = dot(direction, direction)
            keep = mul(protected[row], gt(norm, cutoff[row]))
            rank = sub(rank, keep)
            scale = select(keep, inverse(select(keep, norm, one)), zero)
            unit = [mul(scale, value) for value in direction]
            projector = [[sub(projector[axis][col], mul(unit[axis], direction[col]))
                          for col in axes] for axis in axes]
        if protected:
            available = gt(rank, zero)
            projector = [[mul(available, value) for value in row] for row in projector]
        left = [mv(mass, row) for row in projector]
        rhs = [sub(zero, dot(row, offset)) for row in left]
        system = [[add(dot(left[axis], projector[col]), sub(identity[axis][col], projector[axis][col]))
                   for col in axes] for axis in axes]
        for row in rows:
            projected = mv(projector, motion[row])
            valid = gt(dot(projected, projected), cutoff[row])
            residual = sub(drive[row], mul(damping[row], dot(motion[row], offset)))
            for axis in axes:
                component = select(valid, projected[axis], zero)
                rhs[axis] = add(rhs[axis], mul(component, residual))
                weighted = mul(component, damping[row])
                for col in axes:
                    system[axis][col] = add(system[axis][col], mul(weighted, projected[col]))
        factor, solution = cx.temp(joints, joints), cx.temp(joints, 1)
        for axis in axes:
            cx.issue('copy', solution.rows(axis, 1), rhs[axis])
            for col in axes:
                cx.issue('copy', factor.rows(axis, 1).cols(col), system[axis][col])
        pivots, failed = _chol.emit_factor(cx, factor)
        _chol.emit_solve(cx, factor, pivots, solution)
        delta = mv(projector, [solution.rows(axis, 1) for axis in axes])
        for tile in (factor, solution, pivots, failed):
            cx.release(tile)
        return delta

    ranks = []
    smaller = cx.temp(1, 1, nl.int32)
    for row in rows:
        rank = zero
        for other in rows:
            if other != row:
                cx.ops.append(('priority_lt', smaller.ref(), priority[other].ref(), priority[row].ref()))
                cx.instructions['GpSimd'] += 1
                rank = add(rank, cx.binary('copy', smaller))
        ranks.append(rank)
    flag = cx.temp(1, 1, nl.int32)
    sentinel = cx.binary('fill', dt, 2.**32)
    persistent = live()
    for level in rows:
        earlier = [cx.binary('lt', rank, level) for rank in ranks]
        chosen = [sub(cx.binary('le', ranks[row], level), earlier[row]) for row in rows]
        protected = {row: mul(earlier[row], driven[row]) for row in rows} if level else {}
        scale = [mul(chosen[row], mul(driven[row], weight[row])) for row in rows]
        drive = [mul(scale[row], sub(target[row], mul(gain[row], dot(jac[row], end)))) for row in rows]
        damping = [mul(dt, mul(scale[row], gain[row])) for row in rows]
        start, running = force, one
        layer = live()
        for _ in axes:
            delta = solve(protected, drive, damping, [sub(force[axis], start[axis]) for axis in axes])
            trial = [add(force[axis], delta[axis]) for axis in axes]
            bounds = [clip(trial[axis], axis) for axis in axes]
            first, fractions = sentinel, []
            for axis in axes:
                outside = add(gt(trial[axis], upper[axis]), gt(lower[axis], trial[axis]))
                ratio = mul(sub(bounds[axis], force[axis]), inverse(select(outside, delta[axis], one)))
                fraction = select(outside, ratio, sentinel)
                fractions.append(fraction)
                first = select(gt(first, fraction), fraction, first)
            more = gt(sentinel, first)
            step = select(gt(one, first), first, one)
            moved = []
            for axis in axes:
                hit = mul(more, sub(one, gt(fractions[axis], first)))
                value = clip(add(force[axis], mul(step, delta[axis])), axis)
                value = select(running, select(hit, bounds[axis], value), force[axis])
                changed = add(gt(value, start[axis]), gt(start[axis], value))
                interior = mul(gt(value, lower[axis]), gt(upper[axis], value))
                locked = select(mul(hit, running), one, active[axis])
                active[axis] = select(mul(changed, sub(one, interior)), one, locked)
                moved.append(value)
            force, running = moved, mul(running, more)
            release_except(layer, force, active, [running])
        end = [add(initial[axis], mul(dt, dot(mass[axis], force))) for axis in axes]
        for row in rows:
            for axis in axes:
                cx.issue('copy_if', snapshots[row][axis], force[axis], chosen[row])
                cx.issue('copy', flag, active[axis])
                cx.issue('copy_if', stops[row][axis], flag, chosen[row])
        release_except(persistent, end, force, active)
    velocity = mv(jac, end)
    desired = [mul(target[row], inverse(select(driven[row], gain[row], one))) for row in rows]
    unmet = [select(driven[row], sub(desired[row], velocity[row]), zero) for row in rows]
    for name, values in (('velocity', velocity), ('unmet', unmet), ('qfrc_actuator', force),
                         ('qvel', end), ('active', active)):
        for output, value in zip(vector(name), values, strict=True):
            cx.issue('copy', output, value)
    release_except(resident)


def _shapes(nv, ntask):
    joint, task = (nv, 1), (ntask, 1)
    jac = (ntask, nv)
    return ((nv, nv), jac, task, task, joint, task, task, task, task, (1, 1), joint, joint, task, task,
            task, task, jac, jac, joint, joint, joint)


def build(m=None, G=1, *, nv=None, ntask=None):
    if m is not None:
        size = m.nv if nv is None else nv
        count = m.ntask if ntask is None else ntask
        return m.cache((__name__, G, size, count), lambda: build(G=G, nv=size, ntask=count))
    if not all(type(dim) is int and dim > 0 for dim in (nv, ntask)):
        raise ValueError('Expected positive nv and ntask')
    cx = _conv.Context(G)
    for name, shape in zip(BINDING.reads + BINDING.writes, _shapes(nv, ntask), strict=True):
        cx.fields[name] = cx.temp(*shape, nl.int32 if name in _INTEGER else nl.float32)
    emit(cx)
    shapes, ops = tuple(cx.shapes), tuple(cx.ops)
    dtypes = tuple(cx.dtypes)
    outputs = tuple(cx.fields[name].slot for name in BINDING.writes)
    cx.instructions['DMA'] = len(cx.fields)

    @nki.jit
    def kernel(mass_response, jac, priority, xpos, initial_qvel, target_xpos, target_vel, kp, kd, timestep,
               force_min, force_max, enabled, weight):
        inputs = (mass_response, jac, priority, xpos, initial_qvel, target_xpos, target_vel, kp, kd, timestep,
                  force_min, force_max, enabled, weight)
        slots = [nl.ndarray(shape, dtype=dtypes[index], buffer=nl.sbuf) for index, shape in enumerate(shapes)]
        for index, field in enumerate(inputs):
            nisa.dma_copy(dst=slots[index], src=field)
        execute_ops(slots, ops)
        result = []
        for index in outputs:
            out = nl.ndarray(shapes[index], dtype=dtypes[index], buffer=nl.shared_hbm)
            nisa.dma_copy(dst=out, src=slots[index])
            result.append(out)
        return tuple(result)

    inputs = tuple(np.int32 if name in _INTEGER else np.float32 for name in BINDING.reads)
    return _conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions, cx.slot_bytes,
                        kernel, shapes[:len(BINDING.reads)], inputs)


def bind(mass_response, jac, priority, xpos, qvel, target_xpos, target_vel, kp, kd, timestep,
         force_min=-np.inf, force_max=np.inf, enabled=True, weight=1):
    """Pack runtime inputs for a fixed-size kernel; inverse mass must be SPD."""
    nenv, ntask, nv = np.shape(jac)
    if np.shape(mass_response) != (nenv, nv, nv) or not ntask or not nv:
        raise ValueError('Invalid inverse mass or task shape')
    priority = np.asarray(priority)
    if priority.dtype.kind not in 'iu' or (priority > 2**31 - 1).any() or (priority < -2**31).any():
        raise ValueError('Expected int32 priorities')
    shapes = [(nenv, *shape) if index in (0, 1, 16, 17) else (nenv,) if index == 9 else (nenv, shape[0])
              for index, shape in enumerate(_shapes(nv, ntask))]
    inputs = (mass_response, jac, priority, xpos, qvel, target_xpos, target_vel, kp, kd, timestep,
              force_min, force_max, enabled, weight)
    arrays = [np.broadcast_to(np.asarray(value, np.int32 if name == 'priority' else np.float32), shape)
              for name, value, shape in zip(BINDING.reads, inputs, shapes[:len(inputs)], strict=True)]
    if not all(np.isfinite(value).all() for index, value in enumerate(arrays) if index not in (10, 11)):
        raise ValueError('Expected finite inputs')
    if not ((arrays[10] <= 0) & (arrays[11] >= 0)).all() or not ((arrays[12] == 0) | (arrays[12] == 1)).all():
        raise ValueError('Invalid bounds or enabled mask')
    if (arrays[9] <= 0).any() or any((arrays[index] < 0).any() for index in (7, 8, 13)):
        raise ValueError('Invalid timestep, gains or weight')
    outputs = [np.empty(shape, np.bool_ if name.endswith('active') else np.float32)
               for name, shape in zip(BINDING.writes, shapes[len(inputs):], strict=True)]
    return _Data(nenv, np.float32, *arrays, *outputs)


def step(*args, **kwargs):
    """Simulate the batch accepted by bind and return only the seven response fields."""
    data = bind(*args, **kwargs)
    result = build(nv=data.jac.shape[2], ntask=data.jac.shape[1]).simulate(data)
    return PriorityResult(*(getattr(result, name) for name in BINDING.writes))
