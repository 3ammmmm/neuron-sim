"""Fixed-round SPH viscosity with runtime incidence and conservative edge impulses."""

from types import SimpleNamespace

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.runtime import conv as _conv
from neuron_sim.primitives.vector_math.kernel import _release
from neuron_sim.primitives.prim_recip import emit_recip, emit_recip_or
from neuron_sim.types import Binding

BINDING = Binding('sph_implicit_viscosity',
                  ('vel', 'mass', 'valid', 'pair', 'pair_valid', 'weight', 'wall_id', 'dt'),
                  ('vel', 'residual', 'impulse', 'pair_impulse', 'wall_force'))


def _vector(cx, op, dst, left, right):
    cx.ops.append((op, dst.ref(), left.ref(), right.ref() if isinstance(right, _conv.Tile) else right))
    cx.instructions['Vector'] += 1


def execute_ops(slots, ops):
    for op, dest, left, right in ops:
        dst = _conv._view(slots, dest)
        src = _conv._view(slots, left)
        if op == 'match':
            nisa.tensor_scalar(dst=dst, data=src, op0=nl.equal, operand0=right, engine=nisa.vector_engine)
        elif op == 'owner':
            target = _conv._view(slots, right).broadcast(2, dst.shape[2])
            nisa.tensor_tensor(dst=dst, data1=src, data2=target, op=nl.equal, engine=nisa.vector_engine)
        elif op == 'row_max':
            nisa.tensor_reduce(dst=dst, data=src, axis=(2, 3), op=nl.maximum, engine=nisa.vector_engine)
        elif op == 'choose':
            mask = _conv._view(slots, right).view(nl.uint32)
            if src.shape[2] != dst.shape[2]:
                src = src.broadcast(2, dst.shape[2])
            if dst.shape[3] != 1:
                mask = mask.broadcast(3, dst.shape[3])
            nisa.tensor_copy_predicated(dst=dst, src=src, predicate=mask)
        elif op == 'scale_xyz':
            factor = _conv._view(slots, right)
            if factor.shape[2] != dst.shape[2]:
                factor = factor.broadcast(2, dst.shape[2])
            factor = factor.broadcast(3, 3)
            nisa.tensor_tensor(dst=dst, data1=src, data2=factor, op=nl.multiply, engine=nisa.vector_engine)
        else:
            _conv.execute_ops(slots, ((op, dest, left, right),))


def _owners(cx, ids, count):
    masks = []
    for index in range(count):
        mask = cx.temp(ids.shape[0], 1, nl.int32)
        _vector(cx, 'match', mask, ids, index)
        masks.append(mask)
    return masks


def _gather(cx, source, masks):
    result = cx.temp(masks[0].shape[0], source.shape[1])
    cx.issue('fill', result, result, 0.)
    for index, mask in enumerate(masks):
        _vector(cx, 'choose', result, source.rows(index, 1), mask)
    return result


def _scatter(cx, dst, source, owners, subtract=True):
    """Accumulate all first endpoints before second endpoints, preserving slot order."""
    term = cx.temp(*dst.shape)
    cx.issue('fill', dst, dst, 0.)
    for end, masks in enumerate(owners):
        for slot, mask in enumerate(masks):
            cx.issue('fill', term, term, 0.)
            _vector(cx, 'choose', term, source.rows(slot, 1), mask)
            cx.issue('sub' if end and subtract else 'add', dst, dst, term)
    cx.release(term)


def _target(cx, velocity, endpoints, coupling):
    first, second = (_gather(cx, velocity, masks) for masks in endpoints)
    cx.issue('sub', second, second, first)
    cx.release(first)
    _vector(cx, 'scale_xyz', second, second, coupling)
    return second


def emit(cx, model, constants):
    """Consume raw resident tiles, updating vel in place only after gathering both ends."""
    count, slots, walls, rounds = model
    velocity, mass, valid, pair, enabled, weight, wall_id, step = (cx.fields[name] for name in BINDING.reads)
    history, impulse, exchange, force = (cx.fields[name] for name in BINDING.writes[1:])
    for output in (history, impulse, exchange, force):
        cx.issue('fill', output, output, 0.)
    if not rounds:
        return

    initial = cx.binary('copy', velocity)
    fluid = cx.binary('lt', wall_id, 0)
    cx.issue('mul', fluid, fluid, valid)
    inverse = emit_recip_or(cx, mass, fluid, 0.)
    endpoints = [_owners(cx, pair.cols(end), count) for end in range(2)]
    flags = cx.temp(count, 2)
    cx.issue('copy', flags.cols(0), valid)
    cx.issue('copy', flags.cols(1), fluid)
    left, right = (_gather(cx, flags, masks) for masks in endpoints)
    cx.release(flags)
    active = cx.binary('mul', left.cols(0), right.cols(0))
    either = cx.binary('add', left.cols(1), right.cols(1))
    cx.issue('ge', either, either, 1.)
    cx.issue('mul', active, active, either)
    cx.issue('mul', active, active, enabled)
    coupling = cx.select(active, weight, 0.)
    cx.issue('mul_rows', coupling, coupling, step)
    for masks in endpoints:
        for mask in masks:
            cx.issue('mul', mask, mask, active)
    _release(cx, left, right, active, either)

    ordinal = cx.temp(count, 1, nl.int32)
    for index in range(count):
        row = ordinal.rows(index, 1)
        cx.issue('fill', row, row, index)
    owners = [[], []]
    for end in range(2):
        for slot in range(slots):
            mask = cx.temp(count, 1, nl.int32)
            _vector(cx, 'owner', mask, ordinal, pair.rows(slot, 1).cols(end))
            owners[end].append(mask)
    cx.release(ordinal)
    degree = cx.temp(count, 1)
    _scatter(cx, degree, coupling, owners, subtract=False)
    cx.issue('mul', degree, degree, inverse)
    bound = cx.temp(1, 1)
    _vector(cx, 'row_max', bound, degree, None)
    cx.release(degree)
    cx.issue('scale', bound, bound, 2.)
    cx.issue('offset', bound, bound, 1.)
    alpha = emit_recip(cx, bound)
    cx.release(bound)
    retain = cx.binary('scale', alpha, -1.)
    cx.issue('offset', retain, retain, 1.)
    target = _target(cx, velocity, endpoints, coupling)
    change = cx.temp(count, 3)
    for iteration in range(rounds):
        _vector(cx, 'scale_xyz', exchange, exchange, retain)
        _vector(cx, 'scale_xyz', target, target, alpha)
        cx.issue('add', exchange, exchange, target)
        cx.release(target)
        _scatter(cx, impulse, exchange, owners)
        _vector(cx, 'scale_xyz', change, impulse, inverse)
        cx.issue('add', change, initial, change)
        _vector(cx, 'choose', velocity, change, fluid)
        target = _target(cx, velocity, endpoints, coupling)
        residual = history.rows(iteration * count, count)
        _scatter(cx, change, target, owners)
        inertia = cx.binary('sub', velocity, initial)
        _vector(cx, 'scale_xyz', inertia, inertia, mass)
        cx.issue('sub', change, change, inertia)
        cx.release(inertia)
        _vector(cx, 'choose', residual, change, fluid)

    _release(cx, target, alpha, retain, initial, coupling, inverse)
    for masks in (*endpoints, *owners):
        _release(cx, *masks)
    if walls:
        wall_masks = _owners(cx, wall_id, walls)
        for index, mask in enumerate(wall_masks):
            cx.issue('fill', change, change, 0.)
            _vector(cx, 'choose', change, impulse, mask)
            row = force.rows(index, 1)
            for node in range(count):
                cx.issue('add', row, row, change.rows(node, 1))
            cx.release(mask)
        zero = cx.binary('fill', step, 0.)
        positive = cx.binary('greater', step, zero)
        rate = emit_recip_or(cx, step, positive, 0.)
        _vector(cx, 'scale_xyz', force, force, rate)
        _release(cx, zero, positive, rate)
    cx.issue('fill', change, change, 0.)
    _vector(cx, 'choose', change, impulse, fluid)
    cx.issue('copy', impulse, change)
    _release(cx, change, fluid)


def build(nparticle, nslot, nwall, iterations, G=1):
    """Specialize physical capacities; zero walls/rounds use a single padding row."""
    model = nparticle, nslot, nwall, iterations
    if any(type(size) is not int or size < 0 for size in model) or not nparticle or not nslot:
        raise ValueError('expected positive particle/slot capacities and nonnegative walls/rounds')
    cx = _conv.Context(G)
    cx.fields.update(vel=cx.temp(nparticle, 3), mass=cx.temp(nparticle, 1), valid=cx.temp(nparticle, 1, nl.int32),
                     pair=cx.temp(nslot, 2, nl.int32), pair_valid=cx.temp(nslot, 1, nl.int32), weight=cx.temp(nslot, 1),
                     wall_id=cx.temp(nparticle, 1, nl.int32), dt=cx.temp(1, 1),
                     residual=cx.temp(max(1, iterations * nparticle), 3), impulse=cx.temp(nparticle, 3),
                     pair_impulse=cx.temp(nslot, 3), wall_force=cx.temp(max(1, nwall), 3))
    emit(cx, model, ())
    if cx.slot_bytes > _conv.CAPACITY:
        raise _conv.CapacityError(f'{cx.slot_bytes} bytes/partition exceeds {_conv.CAPACITY}')
    shapes, dtypes, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    outputs = tuple(cx.fields[name].slot for name in BINDING.writes)
    cx.instructions['DMA'] = len(BINDING.reads) + len(outputs)

    @nki.jit
    def kernel(vel, mass, valid, pair, pair_valid, weight, wall_id, dt):
        tiles = [nl.ndarray(shapes[idx], dtype=dtypes[idx], buffer=nl.sbuf) for idx in range(len(shapes))]
        for idx, source in enumerate((vel, mass, valid, pair, pair_valid, weight, wall_id, dt)):
            nisa.dma_copy(dst=tiles[idx], src=source)
        execute_ops(tiles, ops)
        results = []
        for idx in outputs:
            result = nl.ndarray(shapes[idx], dtype=dtypes[idx], buffer=nl.shared_hbm)
            nisa.dma_copy(dst=result, src=tiles[idx])
            results.append(result)
        return tuple(results)

    inputs = (np.float32, np.float32, np.int32, np.int32, np.int32, np.float32, np.int32, np.float32)
    return _conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions, cx.slot_bytes,
                        kernel, shapes[:len(inputs)], inputs)


def run(vel, mass, valid, pair, pair_valid, weight, wall_id, nwall, dt, iterations, *, G=1):
    """Validate reference arrays and simulate physical batches, trimming empty dimensions."""
    vel = np.asarray(vel)
    if vel.ndim != 3 or vel.shape[-1] != 3 or vel.dtype != np.float32:
        raise ValueError('expected float32 vel (env, particle, 3)')
    nenv, count = vel.shape[:2]
    for size in (iterations, nwall):
        if not isinstance(size, (int, np.integer)) or isinstance(size, bool) or size < 0:
            raise ValueError('iterations and nwall must be nonnegative integers')
    mass, valid, wall_id = np.asarray(mass, np.float32), np.asarray(valid, bool), np.asarray(wall_id)
    if not mass.shape == valid.shape == wall_id.shape == (nenv, count) or wall_id.dtype.kind != 'i':
        raise ValueError('invalid node fields')
    if any(not -1 <= owner < nwall for owner in wall_id[valid]):
        raise ValueError('invalid wall ID')
    fluid_mass = mass[valid & (wall_id == -1)]
    if not np.isfinite(vel[valid]).all() or not all(np.isfinite(value) and value > 0 for value in fluid_mass):
        raise ValueError('expected finite velocity and positive finite fluid mass')
    dt = np.broadcast_to(np.asarray(dt, np.float32), (nenv,))
    if not all(np.isfinite(value) and value >= 0 for value in dt):
        raise ValueError('expected finite nonnegative dt')
    pair, pair_valid, weight = np.asarray(pair), np.asarray(pair_valid, bool), np.asarray(weight, np.float32)
    if pair_valid.ndim != 2 or pair_valid.shape[0] != nenv or weight.shape != pair_valid.shape:
        raise ValueError('invalid pair fields')
    if pair.dtype.kind not in 'iu' or pair.shape != (*pair_valid.shape, 2):
        raise ValueError('expected integer pair (env, slot, 2)')
    if any(not (0 <= first < count and 0 <= second < count and first != second) for first, second in pair[pair_valid]):
        raise ValueError('invalid enabled pair')
    if not all(np.isfinite(value) and value >= 0 for value in weight[pair_valid]):
        raise ValueError('expected finite nonnegative enabled weights')
    slots = pair_valid.shape[1]
    kernel = build(max(count, 1), max(slots, 1), int(nwall), int(iterations), G)
    shapes = ((count, 3), (iterations, count, 3), (count, 3), (slots, 3), (nwall, 3))
    result = {name: np.empty((nenv, *shape), np.float32) for name, shape in zip(kernel.writes, shapes, strict=True)}
    if not count:
        vel, mass = np.zeros((nenv, 1, 3), np.float32), np.zeros((nenv, 1), np.float32)
        valid, wall_id = np.zeros((nenv, 1), bool), np.zeros((nenv, 1), np.int32)
    if not slots:
        pair = np.zeros((nenv, 1, 2), np.int32)
        pair_valid, weight = np.zeros((nenv, 1), bool), np.zeros((nenv, 1), np.float32)
    data = SimpleNamespace(nenv=nenv, vel=vel, mass=mass, valid=valid, pair=pair, pair_valid=pair_valid,
                           weight=weight, wall_id=wall_id, dt=dt)
    width = 128 * G
    for batch, args in enumerate(kernel.batches(data)):
        start = batch * width
        for dest, raw in zip(result.values(), kernel.simulate_batch(*args), strict=True):
            view = dest[start:start + width]
            raw = raw.reshape(width, -1)[:len(view)]
            view[:] = raw[:, :view.size // len(view)].reshape(view.shape)
    return result
