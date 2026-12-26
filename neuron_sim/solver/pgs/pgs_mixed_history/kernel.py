"""Runtime mixed-row history and fixed-order velocity sweeps."""

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.runtime import conv as _conv
from neuron_sim.solver.pgs.pgs_warmstart import kernel as pgs_warmstart
from neuron_sim.solver.pgs.pgs_scalar import _vector_recip
from neuron_sim.primitives.prim_recip import emit_recip
from neuron_sim.types import Binding, ConstraintType

BINDING = Binding('pgs_mixed_history', (
    'qvel', 'inv_mass', 'efc_J', 'target_vel', 'efc_type', 'efc_id', 'direction', 'efc_active',
    'efc_frictionloss', 'timestep', 'old_type', 'old_id', 'old_direction', 'old_valid', 'old_impulse', 'old_timestep',
), (
    'source', 'seed_impulse', 'seed_qvel', 'round_impulse', 'round_qvel', 'impulse', 'qvel',
    'history_type', 'history_id', 'history_direction', 'history_valid', 'history_impulse', 'history_timestep',
))


def _execute(slots, ops):
    for instruction in ops:
        op, dest, left, right = instruction
        if op == 'scale_vector':
            vector = _conv._view(slots, left)
            factor = _conv._view(slots, right).broadcast(3, vector.shape[3])
            nisa.tensor_tensor(dst=_conv._view(slots, dest), data1=vector, data2=factor,
                               op=nl.multiply, engine=nisa.vector_engine)
        else:
            pgs_warmstart.execute_ops(slots, (instruction,))


def _claim(cx, keys, live, timestep, old):
    rows = live.shape[0]
    source = cx.temp(rows, 1, nl.int32)
    cx.issue('fill', source, source, -1)
    seed = cx.binary('fill', live, 0.)
    if not old:
        return source, seed
    old_type, old_id, old_side, valid, impulse, previous_dt = old
    available = cx.binary('copy', valid)
    zero = cx.binary('fill', available, 0.)
    diff = cx.temp(*available.shape, nl.int32)
    ordinal = cx.temp(1, 1, nl.int32)
    for row in range(rows):
        matches = cx.binary('mul_rows', available, live.rows(row, 1))
        for previous, current in zip((old_type, old_id, old_side), keys, strict=True):
            cx.ops.append(('id_xor', diff.ref(), previous.ref(), current.rows(row, 1).ref()))
            cx.instructions['Vector'] += 1
            cx.issue('copy_if', matches, zero, diff)
        cx.issue('sub', available, available, matches)
        for index in reversed(range(available.shape[0])):
            take = matches.rows(index, 1)
            cx.issue('fill', ordinal, ordinal, index)
            cx.issue('copy_if', source.rows(row, 1), ordinal, take)
            cx.issue('copy_if', seed.rows(row, 1), impulse.rows(index, 1), take)
        cx.release(matches)
    for tile in (available, zero, diff, ordinal):
        cx.release(tile)
    ratio = emit_recip(cx, previous_dt, seed=_vector_recip, steps=0)
    cx.issue('mul', ratio, timestep, ratio)
    cx.issue('mul_rows', seed, seed, ratio)
    cx.release(ratio)
    return source, seed


def _bounds(cx, kind, loss, timestep):
    limit = cx.binary('ge', kind, int(ConstraintType.LIMIT_JOINT))
    friction = cx.binary('ge', kind, int(ConstraintType.FRICTION_DOF))
    cx.issue('sub', friction, friction, limit)
    cap = cx.binary('mul_rows', loss, timestep)
    upper = cx.select(friction, cap, float('inf'))
    cx.issue('neg', cap, cap)
    lower = cx.select(friction, cap, -float('inf'))
    cx.issue('fill', cap, cap, 0.)
    cx.issue('copy_if', lower, cap, limit)
    for tile in (limit, friction, cap):
        cx.release(tile)
    return lower, upper


def _project(cx, value, lower, upper):
    for bound, left, right in ((lower, lower, value), (upper, value, upper)):
        outside = cx.binary('greater', left, right)
        cx.issue('copy_if', value, bound, outside)
        cx.release(outside)


def _dot(cx, left, right, dest):
    products = cx.binary('mul_rows', left, right)
    cx.issue('sum_cols', dest, products)
    cx.release(products)


def _scaled(cx, response, amount):
    delta = cx.temp(*response.shape)
    cx.ops.append(('scale_vector', delta.ref(), response.ref(), amount.ref()))
    cx.instructions['Vector'] += 1
    return delta


def _commit(cx, velocity, delta):
    updated = cx.binary('add', velocity, delta)
    cx.issue('mask_bits', delta, delta, 0x7fffffff)
    cx.issue('copy_if', velocity, updated, delta)
    cx.release(updated)
    cx.release(delta)


def emit(cx, inputs, iterations):
    """Borrow resident inputs and return physical outputs in binding order."""
    if len(inputs) == 2:
        free, timestep = inputs
        snapshots = cx.temp(iterations, free.shape[1]) if iterations else None
        for step in range(iterations):
            cx.issue('copy', snapshots.rows(step, 1), free)
        return (None, None, free, None, snapshots, None, free, None, None, None, None, None, timestep)

    free, mass, jacobian, target, kind, owner, side, active, loss, timestep, *old = inputs
    rows, nv = jacobian.shape
    jac = cx.binary('fill', jacobian, 0.)
    response = cx.temp(rows, nv)
    for axis in range(nv):
        cx.issue('copy_if', jac.cols(axis), jacobian.cols(axis), active)
    for axis in range(nv):
        _dot(cx, jac, mass.rows(axis, 1), response.cols(axis))
    products = cx.binary('mul', response, jac)
    diagonal = cx.temp(rows, 1)
    cx.issue('sum_cols', diagonal, products)
    cx.release(products)
    zero = cx.binary('fill', diagonal, 0.)
    live = cx.binary('greater', diagonal, zero)
    cx.release(zero)
    keys = kind, owner, side
    source, seed = _claim(cx, keys, live, timestep, old)
    lower, upper = _bounds(cx, kind, loss, timestep)
    _project(cx, seed, lower, upper)
    seed_vel = cx.binary('copy', free)
    warm = cx.binary('fill', free, 0.)
    for row in range(rows):
        delta = _scaled(cx, response.rows(row, 1), seed.rows(row, 1))
        cx.issue('add', warm, warm, delta)
        cx.release(delta)
    _commit(cx, seed_vel, warm)
    impulse = cx.binary('copy', seed)
    velocity = cx.binary('copy', seed_vel)
    impulses = velocities = None
    if iterations:
        safe = cx.select(live, diagonal, 1.)
        inverse = emit_recip(cx, safe, seed=_vector_recip, steps=0)
        cx.release(safe)
        impulses = cx.temp(iterations * rows, 1)
        velocities = cx.temp(iterations, nv)
        for step in range(iterations):
            for row in range(rows):
                current = impulse.rows(row, 1)
                candidate = cx.temp(1, 1)
                _dot(cx, jac.rows(row, 1), velocity, candidate)
                cx.issue('sub', candidate, target.rows(row, 1), candidate)
                cx.issue('mul', candidate, candidate, inverse.rows(row, 1))
                cx.issue('add', candidate, current, candidate)
                _project(cx, candidate, lower.rows(row, 1), upper.rows(row, 1))
                updated = cx.select(live.rows(row, 1), candidate, 0.)
                cx.issue('sub', candidate, updated, current)
                cx.issue('copy', current, updated)
                cx.release(updated)
                _commit(cx, velocity, _scaled(cx, response.rows(row, 1), candidate))
                cx.release(candidate)
            cx.issue('copy', impulses.rows(step * rows, rows), impulse)
            cx.issue('copy', velocities.rows(step, 1), velocity)
        cx.release(inverse)
    for tile in (jac, response, diagonal, lower, upper):
        cx.release(tile)
    history = []
    for key in keys:
        saved = cx.temp(rows, 1, nl.int32)
        cx.issue('fill', saved, saved, 0)
        cx.issue('copy_if', saved, key, live)
        history.append(saved)
    valid = cx.temp(rows, 1, nl.int32)
    cx.issue('copy', valid, live)
    cx.release(live)
    return source, seed, seed_vel, impulses, velocities, impulse, velocity, *history, valid, impulse, timestep


def build(m=None, G=1, *, rows, iterations, nv=None, nold=None):
    """Specialize capacities only. Zero-width fields have no physical DMA."""
    if nv is None:
        nv = m.nv
    if nold is None:
        nold = rows
    if min(rows, iterations, nold) < 0 or nv < 1:
        raise ValueError('nonnegative capacities and iterations, positive nv required')
    if m is not None:
        return m.cache((__name__, G, rows, iterations, nv, nold),
                       lambda: build(G=G, rows=rows, iterations=iterations, nv=nv, nold=nold))
    cx = _conv.Context(G)
    dims = [(1, nv), (nv, nv), (rows, nv), *[(rows, 1)] * 6, (1, 1), *[(nold, 1)] * 5, (1, 1)]
    indices = range(16 if nold else 10) if rows else (0, 9)
    types = tuple(np.int32 if index in (4, 5, 6, 7, 10, 11, 12, 13) else np.float32 for index in indices)
    inputs = [cx.temp(*dims[index], nl.int32 if dtype == np.int32 else nl.float32)
              for index, dtype in zip(indices, types, strict=True)]
    results = emit(cx, inputs, iterations)
    if cx.slot_bytes > _conv.CAPACITY:
        raise _conv.CapacityError(f'{cx.slot_bytes} bytes/partition exceeds {_conv.CAPACITY}')
    outputs = tuple(tile.slot for tile in results if tile is not None)
    names = tuple(name for name, tile in zip(BINDING.writes, results, strict=True) if tile is not None)
    shapes, dtypes, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    cx.instructions['DMA'] = len(inputs) + len(outputs)

    @nki.jit
    def kernel(qvel, second, jac=None, target=None, kind=None, owner=None, side=None, active=None,
               loss=None, timestep=None, old_type=None, old_id=None, old_side=None, valid=None,
               impulse=None, previous_dt=None):
        ports = (qvel, second, jac, target, kind, owner, side, active, loss, timestep,
                 old_type, old_id, old_side, valid, impulse, previous_dt)
        slots = [nl.ndarray(shape, dtypes[index], buffer=nl.sbuf) for index, shape in enumerate(shapes)]
        for index in range(len(types)):
            nisa.dma_copy(dst=slots[index], src=ports[index])
        _execute(slots, ops)
        arrays = []
        for index in outputs:
            out = nl.ndarray(shapes[index], dtypes[index], buffer=nl.shared_hbm)
            nisa.dma_copy(dst=out, src=slots[index])
            arrays.append(out)
        return tuple(arrays)

    return _conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions, cx.slot_bytes,
                        kernel, shapes[:len(inputs)], types, tuple(BINDING.reads[index] for index in indices), names)
