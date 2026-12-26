"""Moving porous FEM triangles with simultaneous particle and store budgets."""

from types import SimpleNamespace

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.runtime import conv as _conv
from neuron_sim.primitives.vector_math.kernel import _join, _scale, emit_cross, emit_dot3
from neuron_sim.primitives.prim_rsqrt import emit_rsqrt
from neuron_sim.coupling.deformable.sph_porous_cloth.kernel import _execute, _inverse, _map, _masked, _positive
from neuron_sim.coupling.deformable.sph_fem_permeation.static import BINDING

_MASKS = ('valid', 'fixed', 'face_valid')


def _geometry(cx, data, corners):
    op = cx.binary

    def vertices(field, mask):
        return [_masked(cx, mask, _conv.gather_static(cx, field, ids)) for ids in corners]

    def mean(points):
        return op('scale', op('add', op('add', points[0], points[1]), points[2]), 1 / 3)

    points = vertices(data.position, data.face_valid)
    cross = emit_cross(cx, op('sub', points[1], points[0]), op('sub', points[2], points[0]))
    square = emit_dot3(cx, cross, cross)
    active = op('mul', _positive(cx, square), op('lt', square, float('inf')))
    safe = cx.select(active, square, 1.)
    inverse = emit_rsqrt(cx, safe, seed=lambda ctx, tile: ctx.binary('rsqrt_exact', tile), steps=0)
    area = cx.select(active, op('scale', op('mul', square, inverse), 0.5), 0.)
    normal = _masked(cx, active, _scale(cx, inverse, cross))
    wall = mean(vertices(data.velocity, active))
    return active, area, normal, wall, _masked(cx, active, mean(points))


def _exchange(cx, data, corners):
    op = cx.binary
    count, faces = data.mass.shape[0], data.inventory.shape[0]

    def particle(value):
        return _map(cx, 'particles', value, faces, count)

    def face(value):
        return _map(cx, 'faces', value, faces, count)

    def across_faces(value):
        return _map(cx, 'sum_faces', value, count, 1)

    def across_particles(value):
        result = cx.temp(faces, 1)
        cx.issue('sum_cols', result, value)
        return result

    active, area, normal, wall, center = _geometry(cx, data, corners)
    pos = _masked(cx, data.valid, data.pos)
    distance = cx.temp(faces, count)
    cx.issue('fill', distance, distance, 0.)
    for axis in range(3):
        offset = op('sub', particle(pos.cols(axis)), face(center.cols(axis)))
        cx.issue('add', distance, distance, op('mul', offset))
    ones = op('fill', area, 1.)
    inv_radius2 = op('mul_rows', ones, _inverse(cx, op('mul', data.smoothing_length)))
    base = op('sub', op('fill', distance, 1.), op('mul', distance, face(inv_radius2)))
    live = op('mul', face(active), particle(op('copy', data.valid)))
    base = cx.select(op('mul', live, _positive(cx, base)), base, 0.)
    raw = op('mul', op('mul', base), base)
    total = across_particles(raw)
    weights = op('mul', raw, face(_inverse(cx, total)))
    pressure = cx.select(data.valid, data.pressure, 0.)
    fluid = across_particles(op('mul', weights, particle(pressure)))
    jump = cx.select(_positive(cx, total), op('sub', fluid, data.solid_pressure), 0.)
    step = op('mul_rows', ones, data.dt)
    conductance = op('mul', area, cx.select(active, data.permeability, 0.))
    request = op('mul', op('mul', conductance, jump), step)

    forward = _positive(cx, request)
    reverse = op('lt', request, 0.)
    outgoing = op('mul', weights, face(cx.select(forward, request, 0.)))
    demand = across_faces(outgoing)
    stock = cx.select(data.valid, data.mass, 0.)
    limited = op('greater', demand, stock)
    spent = cx.select(limited, stock, demand)
    fraction = cx.select(limited, op('mul', spent, _inverse(cx, demand)), 1.)
    draw = cx.select(reverse, op('neg', request), 0.)
    available = cx.select(active, data.inventory, 0.)
    returned = cx.select(op('greater', draw, available), available, draw)
    incoming = op('mul', weights, face(returned))
    transfer = op('sub', op('mul', outgoing, particle(fraction)), incoming)
    actual = across_particles(transfer)
    received = across_faces(incoming)
    remaining = cx.select(_positive(cx, demand), op('sub', stock, spent), data.mass)
    mass = cx.select(_positive(cx, received), op('add', remaining, received), remaining)
    inventory = cx.select(forward, op('add', data.inventory, actual), data.inventory)
    cx.issue('copy_if', inventory, op('sub', data.inventory, returned), reverse)

    speed = _masked(cx, data.valid, data.vel)
    particle_impulse = _scale(cx, op('neg', across_faces(transfer)), speed)
    inventory_impulse = _scale(cx, actual, wall)
    rate = _inverse(cx, step)
    components = []
    for axis in range(3):
        relative = op('sub', particle(speed.cols(axis)), face(wall.cols(axis)))
        components.append(across_particles(op('mul', transfer, relative)))
    force = _scale(cx, rate, _join(cx, *components))
    share = op('scale', force, 1 / 3)
    nodes = op('fill', data.position, 0.)
    for ids in corners:
        _conv.scatter_add_static(cx, nodes, ids, share)
    reaction = _masked(cx, data.fixed, op('neg', nodes))
    bits = cx.temp(faces, 1, nl.int32)
    cx.issue('copy', bits, active)
    return (bits, area, normal, wall, fluid, request, transfer, actual, op('mul', actual, rate), mass,
            inventory, particle_impulse, inventory_impulse, force, nodes, reaction)


def emit(cx, data, corners):
    """Borrow the snapshot and retain only the ordered output tiles."""
    borrowed = set(range(len(cx.shapes))) - cx.free
    outputs = _exchange(cx, data, corners)
    keep = borrowed | {tile.slot for tile in outputs}
    for index, shape in enumerate(cx.shapes):
        if index not in keep and index not in cx.free:
            cx.release(_conv.Tile(index, 0, shape[2], 0, shape[3]))
    return outputs


def build(nparticle, nnode, faces, G=1):
    """Specialize only the capacities, winding and batch width."""
    faces = np.asarray(faces)
    if (faces.ndim != 2 or faces.shape[1] != 3 or faces.dtype.kind not in 'iu'
            or not len(faces) or nparticle < 1):
        raise ValueError('expected particles and integer triangles')
    if np.any(faces < 0) or np.any(faces >= nnode):
        raise IndexError('face node out of bounds')
    cx = _conv.Context(G)
    sizes = (nparticle,) * 5 + (nnode,) * 3 + (len(faces),) * 4 + (1, 1)
    for name, size in zip(BINDING.reads, sizes, strict=True):
        width = 3 if name in ('pos', 'vel', 'position', 'velocity') else 1
        cx.fields[name] = cx.temp(size, width, nl.int32 if name in _MASKS else nl.float32)
    inputs = tuple(cx.shapes)
    outputs = tuple(tile.slot for tile in emit(cx, SimpleNamespace(**cx.fields), faces.T.tolist()))
    shapes, dtypes, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    cx.instructions['DMA'] = len(inputs) + len(outputs)
    if cx.slot_bytes > _conv.CAPACITY:
        raise _conv.CapacityError(cx.slot_bytes)

    @nki.jit
    def kernel(pos, vel, mass, valid, pressure, position, velocity, fixed, face_valid, solid_pressure,
               inventory, permeability, smoothing_length, dt):
        slots = [nl.ndarray(shapes[idx], dtype=dtypes[idx], buffer=nl.sbuf) for idx in range(len(shapes))]
        sources = (pos, vel, mass, valid, pressure, position, velocity, fixed, face_valid, solid_pressure,
                   inventory, permeability, smoothing_length, dt)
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


def prepare(pos, vel, mass, valid, pressure, position, velocity, fixed, face_valid, solid_pressure,
            inventory, permeability, smoothing_length, dt, *, faces, G=1):
    """Broadcast ports without inspecting dynamic geometry or computing exchange."""
    if (pos.ndim != 3 or pos.shape[-1] != 3 or position.ndim != 3 or position.shape[::2] != pos.shape[::2]
            or vel.shape != pos.shape or velocity.shape != position.shape
            or any(field.dtype != np.float32 for field in (pos, vel, position, velocity))):
        raise ValueError('expected matching float32 particle and node vectors')
    kernel = build(pos.shape[1], position.shape[1], faces, G)
    data = SimpleNamespace(nenv=len(pos))
    values = (pos, vel, mass, valid, pressure, position, velocity, fixed, face_valid, solid_pressure,
              inventory, permeability, smoothing_length, dt)
    for name, value, shape in zip(kernel.reads, values, kernel.shapes, strict=True):
        tail = shape[2:] if shape[3] == 3 else shape[2:3]
        if name in ('dt', 'smoothing_length'):
            tail = ()
        array = np.asarray(value, bool if name in _MASKS else np.float32)
        setattr(data, name, np.broadcast_to(array, (len(pos), *tail)))
    if not (np.all(np.isfinite(data.dt) & (data.dt >= 0))
            and np.all(np.isfinite(data.smoothing_length) & (data.smoothing_length > 0))):
        raise ValueError('expected finite nonnegative dt and positive smoothing_length')
    return kernel, data


def unpack(kernel, data, batches):
    result = {}
    for name, parts in zip(kernel.writes, zip(*batches, strict=True), strict=True):
        rows, width = parts[0].shape[2:]
        tail = (rows, width) if width != 1 or name == 'transfer' else (rows,)
        array = np.concatenate(parts).reshape(-1, *tail)[:data.nenv]
        result[name] = array.astype(bool) if name == 'active' else array
    return result


def run(*args, **kwargs):
    kernel, data = prepare(*args, **kwargs)
    return unpack(kernel, data, (kernel.simulate_batch(*batch) for batch in kernel.batches(data)))
