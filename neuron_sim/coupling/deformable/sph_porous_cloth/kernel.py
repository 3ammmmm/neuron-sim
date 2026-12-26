"""Two-sided porous exchange. Only connectivity and slot counts are static."""

from math import isfinite
from types import SimpleNamespace

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.runtime import conv as _conv
from neuron_sim.primitives.vector_math.kernel import _join, _scale, emit_cross, emit_dot3
from neuron_sim.primitives.prim_recip import emit_recip
from neuron_sim.primitives.prim_rsqrt import emit_rsqrt
from neuron_sim.types import Binding

BINDING = Binding('sph_porous_cloth',
                  ('pos', 'vel', 'mass', 'density', 'pressure', 'valid', 'node_pos', 'node_vel',
                   'smoothing_length', 'porosity', 'impedance', 'dt', 'fixed', 'active'),
                  ('area', 'normal', 'face_velocity', 'coupled', 'side_pressure', 'relative_velocity',
                   'pressure_jump', 'requested_flux', 'flux', 'limited', 'withdrawn', 'deposited',
                   'transfer', 'side_impulse', 'face_force', 'node_force', 'reaction', 'mass', 'vel', 'valid'))
_MASKS = ('valid', 'fixed', 'active', 'limited', 'coupled')


def _map(cx, op, source, rows, width):
    dest = cx.temp(rows, width)
    cx.ops.append((op, dest.ref(), source.ref(), None))
    cx.instructions['Vector'] += 1
    return dest


def _execute(slots, ops):
    for op, dest, source, other in ops:
        if op in ('particles', 'faces', 'sum_faces'):
            dst = _conv._view(slots, dest)
            src = _conv._view(slots, source)
            if op == 'sum_faces':
                nisa.tensor_reduce(dst=dst, data=src.permute((0, 1, 3, 2)), axis=(3,), op=nl.add,
                                   engine=nisa.vector_engine)
            elif op == 'particles':
                nisa.tensor_copy(dst=dst, src=src.permute((0, 1, 3, 2)).broadcast(2, dst.shape[2]),
                                 engine=nisa.vector_engine)
            else:
                nisa.tensor_copy(dst=dst, src=src.broadcast(3, dst.shape[3]), engine=nisa.vector_engine)
        else:
            _conv.execute_ops(slots, ((op, dest, source, other),))


def _positive(cx, value):
    return cx.binary('greater', value, cx.binary('fill', value, 0.))


def _inverse(cx, value):
    safe = cx.select(_positive(cx, value), value, 1.)
    return emit_recip(cx, safe, seed=lambda ctx, tile: ctx.binary('recip_exact', tile), steps=0)


def _masked(cx, mask, vector):
    result = cx.binary('fill', vector, 0.)
    for axis in range(3):
        cx.issue('copy_if', result.cols(axis), vector.cols(axis), mask)
    return result


def _geometry(cx, data, corners):
    op = cx.binary

    def vertices(field, mask):
        return [_masked(cx, mask, _conv.gather_static(cx, field, ids)) for ids in corners]

    def mean(points):
        return op('scale', op('add', op('add', points[0], points[1]), points[2]), 1 / 3)

    points = vertices(data.node_pos, data.active)
    cross = emit_cross(cx, op('sub', points[1], points[0]), op('sub', points[2], points[0]))
    square = emit_dot3(cx, cross, cross)
    enabled = _positive(cx, square)
    inverse = emit_rsqrt(cx, cx.select(enabled, square, 1.),
                         seed=lambda ctx, tile: ctx.binary('rsqrt_exact', tile), steps=0)
    area = op('scale', op('mul', square, inverse), 0.5)
    return mean(points), area, _scale(cx, inverse, cross), mean(vertices(data.node_vel, enabled)), enabled


def _particles(cx, data):
    op = cx.binary
    live = op('mul', op('copy', data.valid), op('mul', _positive(cx, data.mass), _positive(cx, data.density)))
    for field in (data.pos, data.vel, data.mass, data.density, data.pressure):
        finite = op('lt', op('abs', field), float('inf'))
        for col in range(field.shape[1]):
            cx.issue('mul', live, live, finite.cols(col))
    mass = cx.select(live, data.mass, 0.)
    volume = op('mul', mass, _inverse(cx, cx.select(live, data.density, 1.)))
    return (live, mass, volume, _masked(cx, live, data.pos), _masked(cx, live, data.vel),
            cx.select(live, data.pressure, 0.))


def _emit(cx, data, corners):
    op = cx.binary
    count, faces = data.mass.shape[0], data.active.shape[0]

    def particle(value):
        return _map(cx, 'particles', value, faces, count)

    def face(value):
        return _map(cx, 'faces', value, faces, count)

    def across_faces(value):
        return _map(cx, 'sum_faces', value, count, 1)

    def total(value):
        result = cx.temp(faces, 1)
        cx.issue('sum_cols', result, value)
        return result

    def weighted(weights, vector, expand, reduce):
        return _join(cx, *(reduce(op('mul', weights, expand(vector.cols(axis)))) for axis in range(3)))

    def add3(terms):
        return op('add', op('add', terms[0], terms[1]), terms[2])

    center, area, normal, surface, enabled = _geometry(cx, data, corners)
    live, mass, volume, pos, vel, pressure = _particles(cx, data)
    delta = [op('sub', particle(pos.cols(axis)), face(center.cols(axis))) for axis in range(3)]
    distance = add3([op('mul', delta[axis], face(normal.cols(axis))) for axis in range(3)])
    radius2 = add3([op('mul', component) for component in delta])
    inv_h2 = _inverse(cx, op('mul', data.smoothing_length))
    support = op('mul_rows', op('fill', area, 1.), inv_h2)
    base = op('sub', op('fill', radius2, 1.), op('mul', radius2, face(support)))
    base = cx.select(_positive(cx, base), base, 0.)
    sample = op('mul', op('mul', op('mul', base), base), particle(volume))
    weights, pressures, relative = [], [], []
    coupled = enabled
    for side in (op('lt', distance, 0.), _positive(cx, distance)):
        raw = op('mul', sample, side)
        weight_sum = total(raw)
        present = _positive(cx, weight_sum)
        coupled = op('mul', coupled, present)
        weight = op('mul', raw, face(_inverse(cx, weight_sum)))
        weights.append(weight)
        pressures.append(total(op('mul', weight, particle(pressure))))
        flow = weighted(weight, vel, particle, total)
        relative.append(_masked(cx, present, op('sub', flow, surface)))

    jump = op('sub', *pressures)
    speed = emit_dot3(cx, op('scale', op('add', *relative), 0.5), normal)
    impedance = cx.select(enabled, data.impedance, 1.)
    opening = cx.select(enabled, data.porosity, 0.)
    drive = cx.select(coupled, op('add', jump, op('mul', impedance, speed)), 0.)
    requested = op('mul', op('mul', op('mul', area, opening), drive), _inverse(cx, impedance))
    solid = op('sub', op('fill', area, 1.), opening)
    force = _scale(cx, op('mul', op('mul', area, solid), drive), normal)
    node_force = op('fill', data.node_pos, 0.)
    share = op('scale', force, 1 / 3)
    for ids in corners:
        _conv.scatter_add_static(cx, node_force, ids, share)
    reaction = _masked(cx, data.fixed, op('neg', node_force))

    forward = op('ge', requested, 0.)
    direction = face(forward)
    donor = cx.select(direction, *weights)
    receiver = cx.select(direction, *reversed(weights))
    step = op('mul_rows', op('fill', area, 1.), data.dt)
    demand = op('mul', donor, face(op('mul', op('abs', requested), step)))
    combined = across_faces(demand)
    over = op('greater', combined, volume)
    capacity = cx.select(over, combined, volume)
    fraction = op('mul', demand, particle(_inverse(cx, capacity)))
    limited = _positive(cx, total(op('mul', _positive(cx, demand), particle(over))))
    rate = op('mul', total(op('mul', fraction, particle(volume))), _inverse(cx, step))
    flux = cx.select(forward, rate, op('neg', rate))
    withdrawn = op('mul', fraction, particle(mass))
    deposited = op('mul', receiver, face(total(withdrawn)))
    remaining = op('sub', mass, across_faces(withdrawn))
    retained = cx.select(op('mul', op('greater', volume, combined), _positive(cx, remaining)), remaining, 0.)
    received = across_faces(deposited)
    next_mass = op('add', retained, received)
    half = _scale(cx, op('scale', step, -0.5), force)
    load = weighted(op('add', *weights), half, face, across_faces)
    loaded = op('add', vel, _scale(cx, _inverse(cx, mass), load))
    transfer = weighted(withdrawn, loaded, particle, total)
    incoming = weighted(receiver, transfer, face, across_faces)
    momentum = op('add', _scale(cx, retained, loaded), incoming)
    mixed = _scale(cx, _inverse(cx, next_mass), momentum)
    nonempty = _positive(cx, next_mass)
    changed = op('add', combined, received)
    for axis in range(3):
        cx.issue('add', changed, changed, op('abs', load.cols(axis)))
    changed = _positive(cx, changed)
    result_vel = op('copy', data.vel)
    for axis in range(3):
        value = cx.select(nonempty, mixed.cols(axis), loaded.cols(axis))
        cx.issue('copy_if', result_vel.cols(axis), value, changed)
    signed = _scale(cx, op('offset', op('scale', forward, 2.), -1.), transfer)
    impulse = _join(cx, op('sub', half, signed), op('add', half, signed))

    def bits(value):
        mask = cx.temp(*value.shape, nl.int32)
        cx.issue('copy', mask, value)
        return mask

    return (area, normal, surface, bits(coupled), _join(cx, *pressures), _join(cx, *relative), jump,
            requested, flux, bits(limited), withdrawn, deposited, transfer, impulse, force, node_force,
            reaction, cx.select(live, next_mass, data.mass), result_vel, bits(op('mul', live, nonempty)))


def emit(cx, data, corners):
    """Borrow input slots and return the twenty resident outputs in binding order."""
    borrowed = set(range(len(cx.shapes))) - cx.free
    outputs = _emit(cx, data, corners)
    keep = borrowed | {tile.slot for tile in outputs}
    for index, shape in enumerate(cx.shapes):
        if index not in keep and index not in cx.free:
            cx.release(_conv.Tile(index, 0, shape[2], 0, shape[3]))
    return outputs


def build(nparticle, nnode, triangles, G=1):
    triangles = np.asarray(triangles)
    if (triangles.ndim != 2 or triangles.shape[1] != 3 or not len(triangles) or triangles.dtype.kind not in 'iu'
            or any(not 0 <= index < nnode for index in triangles.flat) or nparticle < 1):
        raise ValueError('expected positive capacities and valid triangle indices')
    corners = triangles.T.tolist()
    cx = _conv.Context(G)
    sizes = (nparticle,) * 6 + (nnode, nnode, 1, len(triangles), len(triangles), 1, nnode, len(triangles))
    for name, size in zip(BINDING.reads, sizes, strict=True):
        width = 3 if name in ('pos', 'vel', 'node_pos', 'node_vel') else 1
        cx.fields[name] = cx.temp(size, width, nl.int32 if name in _MASKS else nl.float32)
    inputs = tuple(cx.shapes)
    outputs = tuple(tile.slot for tile in emit(cx, SimpleNamespace(**cx.fields), corners))
    shapes, dtypes, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    cx.instructions['DMA'] = len(inputs) + len(outputs)
    if cx.slot_bytes > _conv.CAPACITY:
        raise _conv.CapacityError(cx.slot_bytes)

    @nki.jit
    def kernel(pos, vel, mass, density, pressure, valid, node_pos, node_vel, smoothing_length,
               porosity, impedance, dt, fixed, active):
        slots = [nl.ndarray(shapes[idx], dtype=dtypes[idx], buffer=nl.sbuf) for idx in range(len(shapes))]
        sources = (pos, vel, mass, density, pressure, valid, node_pos, node_vel, smoothing_length,
                   porosity, impedance, dt, fixed, active)
        for idx, source in enumerate(sources):
            nisa.dma_copy(dst=slots[idx], src=source)
        _execute(slots, ops)
        results = []
        for idx in outputs:
            result = nl.ndarray(shapes[idx], dtype=dtypes[idx], buffer=nl.shared_hbm)
            nisa.dma_copy(dst=result, src=slots[idx])
            results.append(result)
        return tuple(results)

    types = tuple(np.int32 if name in _MASKS else np.float32 for name in BINDING.reads)
    return _conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions, cx.slot_bytes,
                        kernel, inputs, types)


def prepare(pos, vel, mass, density, pressure, valid, node_pos, node_vel, triangles, smoothing_length,
            porosity, impedance, dt, *, fixed=False, active=True, G=1):
    """Broadcast the standalone inputs without evaluating particle or face state."""
    pos, node_pos = np.asarray(pos), np.asarray(node_pos)
    if (pos.ndim != 3 or pos.shape[-1] != 3 or pos.dtype != np.float32 or np.shape(vel) != pos.shape
            or node_pos.ndim != 3 or node_pos.shape[::2] != pos.shape[::2] or np.shape(node_vel) != node_pos.shape):
        raise ValueError('expected float32 pos and matching particle and node vectors')
    if np.ndim(smoothing_length) or not isfinite(smoothing_length) or smoothing_length <= 0:
        raise ValueError('expected positive finite scalar smoothing length')
    kernel = build(pos.shape[1], node_pos.shape[1], triangles, G)
    data = SimpleNamespace(nenv=len(pos))
    values = (pos, vel, mass, density, pressure, valid, node_pos, node_vel, smoothing_length,
              porosity, impedance, dt, fixed, active)
    for name, value, shape in zip(kernel.reads, values, kernel.shapes, strict=True):
        tail = shape[2:] if shape[3] == 3 else shape[2:3]
        if name in ('dt', 'smoothing_length'):
            tail = ()
        array = np.asarray(value, bool if name in _MASKS else np.float32)
        setattr(data, name, np.broadcast_to(array, (len(pos), *tail)))
    if not all(isfinite(step) and step > 0 for step in data.dt):
        raise ValueError('expected positive finite dt')
    return kernel, data


def unpack(kernel, data, batches):
    """Restore host side/component axes and remove padded environments."""
    result = {}
    for name, parts in zip(kernel.writes, zip(*batches, strict=True), strict=True):
        rows, width = parts[0].shape[2:]
        tail = (rows, width)
        if name in ('relative_velocity', 'side_impulse'):
            tail = (rows, 2, 3)
        elif width == 1 and name not in ('withdrawn', 'deposited'):
            tail = (rows,)
        array = np.concatenate(parts).reshape(-1, *tail)[:data.nenv]
        result[name] = array.astype(bool) if name in _MASKS else array
    return result


def run(*args, **kwargs):
    kernel, data = prepare(*args, **kwargs)
    return unpack(kernel, data, (kernel.simulate_batch(*batch) for batch in kernel.batches(data)))
