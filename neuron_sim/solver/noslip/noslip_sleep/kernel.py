"""Frame-local dynamic connectivity and sequential tangential correction in SBUF."""

from types import SimpleNamespace
from typing import NamedTuple

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.runtime import conv as _conv
from neuron_sim.solver.tgs.friction_disk_projection import kernel as friction_disk_projection
from neuron_sim.primitives.prim_recip import emit_recip_or
from neuron_sim.types import Binding


class NoslipSleepResult(NamedTuple):
    request: np.ndarray
    wake: np.ndarray
    active: np.ndarray
    asleep: np.ndarray
    quiet_time: np.ndarray
    participating: np.ndarray
    delta_impulse: np.ndarray
    tangent_impulse: np.ndarray
    qvel: np.ndarray


BINDING = Binding('noslip_sleep', ('body_island', 'dynamic', 'asleep', 'quiet_time', 'qvel', 'body_id', 'valid',
                                   'normal_impulse', 'friction', 'jacobian', 'response', 'tangent_impulse',
                                   'external_slip', 'slip_threshold', 'selected'), NoslipSleepResult._fields)


def _execute(slots, ops):
    for op, dest, left, right in ops:
        if op in ('spread', 'xor_key', 'column', 'eq_id'):
            dst, src = _conv._view(slots, dest), _conv._view(slots, left)
            if op == 'spread':
                nisa.tensor_copy(dst=dst, src=src.broadcast(3, dst.shape[3]), engine=nisa.vector_engine)
            elif op == 'xor_key':
                key = _conv._view(slots, right).broadcast(3, dst.shape[3])
                nisa.tensor_tensor(dst=dst, data1=src, data2=key, op=nl.bitwise_xor, engine=nisa.vector_engine)
            elif op == 'column':
                nisa.tensor_copy(dst=dst, src=src[:, :, :, right::2], engine=nisa.vector_engine)
            else:
                nisa.tensor_scalar(dst=dst, data=src, op0=nl.equal, operand0=right, engine=nisa.vector_engine)
        else:
            _conv.execute_ops(slots, ((op, dest, left, right),))


def _vector(cx, op, dst, src, operand=None):
    cx.ops.append((op, dst.ref(), src.ref(), operand))
    cx.instructions['Vector'] += 1
    return dst


def _spread(cx, scalar, size):
    return _vector(cx, 'spread', cx.temp(1, size), scalar)


def _dofs(cx, bodies, width):
    if width == 1:
        return bodies
    result = cx.temp(1, bodies.shape[1] * width)
    for body in range(bodies.shape[1]):
        _vector(cx, 'spread', result.cols(body * width, width), bodies.cols(body))
    return result


def _dot(cx, left, right):
    product = cx.binary('mul', left, right)
    total = cx.temp(1, 1)
    cx.issue('sum_cols', total, product)
    cx.release(product)
    return total


def _merge(cx, row, other, enabled):
    mask = _spread(cx, enabled, row.shape[1])
    cx.issue('mul', mask, mask, other)
    cx.issue('add', row, row, mask)
    cx.issue('ge', row, row, 1.)
    cx.release(mask)


def _graph(cx, labels, dynamic, pairs, valid):
    count = labels.shape[1]
    endpoints = []
    for slot in range(pairs.shape[0]):
        pair = pairs.rows(slot, 1)
        ends = cx.temp(1, count)
        hits = cx.temp(1, 2)
        for body in range(count):
            _vector(cx, 'eq_id', hits, pair, body)
            cx.issue('sum_cols', ends.cols(body), hits)
        cx.release(hits)
        cx.issue('ge', ends, ends, 1.)
        cx.issue('mul', ends, ends, dynamic)
        cx.issue('mul', ends, ends, _spread(cx, valid.cols(slot), count))
        endpoints.append(ends)

    assigned = cx.binary('ge', labels, 0.)
    connected = []
    bits = cx.temp(1, count, nl.int32)
    for body in range(count):
        _vector(cx, 'xor_key', bits, labels, labels.cols(body).ref())
        row = _vector(cx, 'eq_id', cx.temp(1, count), bits, 0)
        cx.issue('mul', row, row, assigned)
        cx.issue('fill', row.cols(body), row.cols(body), 1.)
        cx.issue('mul', row, row, dynamic)
        cx.issue('mul', row, row, _spread(cx, dynamic.cols(body), count))
        for ends in endpoints:
            _merge(cx, row, ends, ends.cols(body))
        connected.append(row)
    cx.release(bits)
    for pivot, neighbors in enumerate(connected):
        for body, row in enumerate(connected):
            if body != pivot:
                _merge(cx, row, neighbors, row.cols(pivot))
    components = []
    for ends in endpoints:
        component = cx.binary('fill', ends, 0.)
        for body, row in enumerate(connected):
            _merge(cx, component, row, ends.cols(body))
        components.append(component)
    return endpoints, components


def _slip(cx, rows, velocity, bias):
    result = []
    for axis, row in enumerate(rows):
        value = _dot(cx, row, velocity)
        cx.issue('add', value, value, bias.cols(axis))
        result.append(value)
    return result


def _positive(cx, value):
    return cx.binary('greater', value, cx.binary('fill', value, 0.))


def _block(cx, rows, columns, *, solve=False):
    first = _dot(cx, rows[0], columns[0])
    cross = _dot(cx, rows[1], columns[0])
    last = _dot(cx, rows[1], columns[1])
    determinant = cx.binary('sub', cx.binary('mul', first, last), cx.binary('mul', cross, cross))
    usable = cx.binary('mul', _positive(cx, first), _positive(cx, determinant))
    if not solve:
        return usable
    inverse = emit_recip_or(cx, determinant, usable, 0.)
    return usable, tuple(cx.binary('mul', entry, inverse) for entry in (last, cross, first))


def _sweep(cx, velocity, blocks, normal, friction, participating, impulse):
    for slot, (rows, columns, bias, inverse) in enumerate(blocks):
        slip = _slip(cx, rows, velocity, bias)
        current = impulse.rows(slot, 1)
        trial = cx.temp(1, 2)
        for axis in range(2):
            direct = cx.binary('mul', inverse[2 * axis], slip[axis])
            coupled = cx.binary('mul', inverse[1], slip[1 - axis])
            cx.issue('sub', direct, direct, coupled)
            cx.issue('sub', trial.cols(axis), current.cols(axis), direct)
            cx.release(direct)
            cx.release(coupled)
        projected = friction_disk_projection.emit(cx, normal.cols(slot), friction.cols(slot), trial,
                                                  participating.cols(slot))
        cx.issue('sub', trial, projected, current)
        cx.issue('copy', current, projected)
        updates = []
        for axis, column in enumerate(columns):
            change = _spread(cx, trial.cols(axis), velocity.shape[1])
            cx.issue('mul', change, change, column)
            updates.append(change)
        cx.issue('add', updates[0], *updates)
        cx.issue('add', velocity, velocity, updates[0])
        for tile in (*slip, trial, projected, *updates):
            cx.release(tile)


def emit(cx, body_island, dynamic, asleep, quiet_time, qvel, body_id, valid, normal_impulse, friction,
         jacobian, response, tangent_impulse, external_slip, slip_threshold, selected, iterations):
    """Borrow frame inputs. Unselected lanes retain state and emit zero event fields."""
    count, slots = dynamic.shape[1], valid.shape[1]
    nv = qvel.shape[1]
    width = nv // count
    dynamic = cx.binary('mul', cx.binary('copy', dynamic), _spread(cx, selected, count))
    sleeping = cx.binary('copy', asleep)
    live = cx.binary('copy', valid)
    endpoints, components = _graph(cx, body_island, dynamic, body_id, live)
    awake = cx.binary('mul', dynamic, cx.binary('lt', sleeping, 1.))
    velocity = cx.select(_dofs(cx, awake, width), qvel, 0.)
    excited = cx.binary('fill', dynamic, 0.)
    loaded = cx.binary('mul', _positive(cx, normal_impulse), _positive(cx, friction))
    if not iterations:
        cx.issue('fill', loaded, loaded, 0.)
    request = cx.temp(1, slots)
    blocks = []
    for slot, component in enumerate(components):
        allowed = _dofs(cx, component, width)
        rows = [cx.select(allowed, jacobian.rows(2 * slot + axis, 1), 0.) for axis in range(2)]
        columns = []
        for axis in range(2):
            column = _vector(cx, 'column', cx.temp(1, nv), response.rows(slot, 1), axis)
            columns.append(cx.select(allowed, column, 0.))
            cx.release(column)
        bias = cx.select(_spread(cx, live.cols(slot), 2), external_slip.rows(slot, 1), 0.)
        usable = _block(cx, rows, columns)
        slip = _slip(cx, rows, velocity, bias)
        scale = friction_disk_projection._square_scale(cx, slip_threshold, slip)
        squares = []
        for value in (*slip, slip_threshold):
            scaled = cx.binary('mul', value, scale)
            cx.issue('mul', scaled, scaled, scaled)
            squares.append(scaled)
        length_sq = cx.binary('add', squares[0], squares[1])
        wanted = cx.binary('greater', length_sq, squares[2])
        cx.issue('mul', wanted, wanted, usable)
        cx.issue('mul', request.cols(slot), wanted, loaded.cols(slot))
        _merge(cx, excited, component, request.cols(slot))
        blocks.append((rows, columns, bias))

    wake = cx.binary('mul', excited, sleeping)
    active = cx.binary('add', awake, wake)
    active_dofs = _dofs(cx, active, width)
    remaining = cx.binary('sub', sleeping, wake)
    timers = cx.select(excited, cx.binary('fill', quiet_time, 0.), quiet_time)
    participating = cx.temp(1, slots)
    seed = cx.temp(slots, 2)
    preserve = cx.temp(slots, 2)
    sweep = []
    for slot, (rows, columns, bias) in enumerate(blocks):
        ends = endpoints[slot]
        any_active = _positive(cx, _dot(cx, ends, active))
        inactive = _dot(cx, ends, cx.binary('lt', active, 1.))
        scan = cx.binary('mul', any_active, cx.binary('le', inactive, 0.))
        keep = cx.binary('sub', live.cols(slot), scan)
        cx.issue('copy_if', keep, cx.binary('fill', keep, 1.), cx.binary('lt', selected, 1.))
        _vector(cx, 'spread', preserve.rows(slot, 1), keep)
        columns = [cx.select(active_dofs, column, 0.) for column in columns]
        usable, inverse = _block(cx, rows, columns, solve=True)
        use = cx.binary('mul', scan, usable)
        cx.issue('mul', participating.cols(slot), use, loaded.cols(slot))
        start = seed.rows(slot, 1)
        cx.issue('fill', start, start, 0.)
        cx.issue('copy_if', start, tangent_impulse.rows(slot, 1), _spread(cx, use, 2))
        sweep.append((rows, columns, bias, inverse))
    impulse = cx.binary('copy', seed)
    for _ in range(iterations):
        _sweep(cx, velocity, sweep, normal_impulse, friction, participating, impulse)
    delta = cx.binary('sub', impulse, seed)
    cx.issue('copy_if', impulse, tangent_impulse, preserve)
    corrected = cx.select(active_dofs, velocity, qvel)
    masks = []
    for field in (request, wake, active, remaining, participating):
        result = cx.temp(*field.shape, nl.int32)
        cx.issue('copy', result, field)
        masks.append(result)
    return *masks[:4], timers, masks[4], delta, impulse, corrected


def build(m=None, G=1, *, nbody, width, nslot, iterations):
    if any(type(size) is not int or size < 1 for size in (nbody, width, nslot)):
        raise ValueError('expected positive body, dof and contact capacities')
    if type(iterations) is not int or iterations < 0:
        raise ValueError('expected a nonnegative sweep count')
    if m is not None:
        return m.cache((__name__, G, nbody, width, nslot, iterations),
                       lambda: build(G=G, nbody=nbody, width=width, nslot=nslot, iterations=iterations))
    cx = _conv.Context(G)
    nv = nbody * width
    sizes = ((1, nbody),) * 4 + ((1, nv), (nslot, 2)) + ((1, nslot),) * 3 + (
        (2 * nslot, nv), (nslot, 2 * nv), (nslot, 2), (nslot, 2), (1, 1), (1, 1))
    integers = {'body_island', 'dynamic', 'asleep', 'body_id', 'valid', 'selected'}
    types = tuple(np.int32 if name in integers else np.float32 for name in BINDING.reads)
    inputs = [cx.temp(*size, nl.int32 if dtype == np.int32 else nl.float32)
              for size, dtype in zip(sizes, types, strict=True)]
    outputs = tuple(tile.slot for tile in emit(cx, *inputs, iterations))
    if cx.slot_bytes > _conv.CAPACITY:
        raise _conv.CapacityError(f'{cx.slot_bytes} bytes/partition exceeds {_conv.CAPACITY}')
    shapes, dtypes, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    cx.instructions['DMA'] = len(inputs) + len(outputs)

    @nki.jit
    def kernel(body_island, dynamic, asleep, quiet_time, qvel, body_id, valid, normal_impulse, friction,
               jacobian, response, tangent_impulse, external_slip, slip_threshold, selected):
        slots = [nl.ndarray(shape, dtypes[index], buffer=nl.sbuf) for index, shape in enumerate(shapes)]
        sources = (body_island, dynamic, asleep, quiet_time, qvel, body_id, valid, normal_impulse, friction,
                   jacobian, response, tangent_impulse, external_slip, slip_threshold, selected)
        for index, source in enumerate(sources):
            nisa.dma_copy(dst=slots[index], src=source)
        _execute(slots, ops)
        results = []
        for index in outputs:
            out = nl.ndarray(shapes[index], dtypes[index], buffer=nl.shared_hbm)
            nisa.dma_copy(dst=out, src=slots[index])
            results.append(out)
        return tuple(results)

    return _conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions, cx.slot_bytes,
                        kernel, shapes[:len(inputs)], types)


def run(body_island, dynamic, asleep, quiet_time, qvel, body_id, valid, normal_impulse, friction,
        jacobian, response, tangent_impulse, external_slip, iterations, slip_threshold=0, *, selected=True):
    """Simulate float32 frame ports, with optional per-environment commit selection."""
    nenv, nbody, width = qvel.shape
    nslot = valid.shape[1]
    bodies, contacts = (nenv, nbody), (nenv, nslot)
    nv = nbody * width
    if any(field.shape != bodies for field in (body_island, dynamic, asleep, quiet_time)):
        raise ValueError('inconsistent body shapes')
    if (any(field.shape != contacts for field in (valid, normal_impulse, friction))
            or any(field.shape != (*contacts, 2) for field in (body_id, tangent_impulse, external_slip))
            or jacobian.shape != (*contacts, 2, nv) or response.shape != (*contacts, nv, 2)):
        raise ValueError('inconsistent contact shapes')
    if any(field.dtype != bool for field in (dynamic, asleep, valid)):
        raise TypeError('expected boolean masks')
    if body_island.dtype.kind != 'i' or body_id.dtype.kind not in 'iu':
        raise TypeError('expected integer labels and endpoints')
    if not np.array_equal(body_island, body_island.astype(np.int32)):
        raise ValueError('island labels must fit int32')
    threshold = np.broadcast_to(np.asarray(slip_threshold, np.float32), (nenv,))
    selection = np.broadcast_to(np.asarray(selected, bool), (nenv,))
    if not np.isfinite(threshold).all() or (threshold < 0).any():
        raise ValueError('expected finite nonnegative slip thresholds')
    if ((body_id[valid] < 0) | (body_id[valid] >= nbody)).any():
        raise ValueError('valid endpoint out of range')
    values = (body_island, dynamic, asleep, quiet_time, qvel, body_id, valid, normal_impulse, friction,
              jacobian, response, tangent_impulse, external_slip, threshold, selection)
    kernel = build(nbody=nbody, width=width, nslot=max(1, nslot), iterations=iterations)
    fields = {}
    for name, value, dtype in zip(kernel.reads, values, kernel.dtypes, strict=True):
        if dtype == np.float32 and value.dtype != dtype:
            raise TypeError('expected float32 fields')
        if nslot == 0 and value.ndim > 1 and value.shape[1] == 0:
            value = np.zeros((nenv, 1, *value.shape[2:]), dtype)
        fields[name] = value
    data = SimpleNamespace(nenv=nenv, **fields)
    templates = (valid, asleep, asleep, asleep, quiet_time, valid, tangent_impulse, tangent_impulse, qvel)
    batches = [kernel.simulate_batch(*args) for args in kernel.batches(data)]
    results = []
    for index, template in enumerate(templates):
        if not template.size:
            results.append(np.empty_like(template))
        else:
            raw = np.concatenate([batch[index] for batch in batches])[:nenv]
            results.append(raw.reshape(template.shape).astype(template.dtype, copy=False))
    return NoslipSleepResult(*results)
