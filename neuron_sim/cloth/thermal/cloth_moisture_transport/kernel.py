"""Resident material-face water budgets and current-slot swelling loads."""

from collections import namedtuple
from types import SimpleNamespace

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.runtime.conv import CAPACITY, CapacityError, Context, Kernel, gather_static, scatter_add_static
from neuron_sim.primitives.vector_math.kernel import _join, _release
from neuron_sim.cloth.thermal.cloth_hygrostrain.kernel import _elastic, _finite, _masked, _wet
from neuron_sim.cloth.thermal.cloth_moisture_mass.kernel import _fraction, _minimum, _positive
from neuron_sim.cloth.seams.cloth_tear_topology.kernel import _execute, _issue, _pairs, _weighted
from neuron_sim.cloth.thermal.cloth_thermal_relaxation.kernel import _forces, _material, _reference
from neuron_sim.primitives.prim_recip import emit_div
from neuron_sim.cloth.core.surface_triangle_deformation.kernel import _norm
from neuron_sim.cloth.thermal.cloth_moisture_transport.static import BINDING

ClothMoistureTransport = namedtuple('ClothMoistureTransport', BINDING.writes)


def _sides(faces):
    incidence = {}
    for row, triangle in enumerate(faces):
        if len(set(triangle)) != 3:
            raise ValueError('repeated vertex in triangle')
        for corner, start in enumerate(triangle):
            edge = tuple(sorted((start, triangle[(corner + 1) % 3])))
            incidence.setdefault(edge, []).append((row, corner))
    sides = []
    for _, pair in sorted(incidence.items()):
        if len(pair) == 1:
            continue
        if len(pair) != 2 or faces[pair[0]] == faces[pair[1]]:
            raise ValueError('expected consistently oriented manifold edges')
        sides.append(pair)
    return np.asarray(sides, int).reshape(-1, 2, 2)


def _geometry(cx):
    fields = cx.fields
    count = fields['water'].shape[0]
    position = fields['position']
    indices = cx.temp(count, 1)
    _issue(cx, 'indices', indices, indices)
    order = _pairs(cx, 'same', indices, fields['face_id'])
    cx.release(indices)
    slots, boundary = (cx.binary('fill', fields[name], 0.) for name in ('current_faces', 'boundary'))
    for row in range(count):
        for target, name in ((slots, 'current_faces'), (boundary, 'boundary')):
            _issue(cx, 'commit', target, fields[name].rows(row, 1), order.cols(row))
    cx.release(order)
    corners = []
    for corner in range(3):
        points = cx.temp(count, 3)
        cx.issue('fill', points, points, 0.)
        match = cx.temp(count, 1)
        for node in range(position.shape[0]):
            _issue(cx, 'is_node', match, slots.cols(corner), float(node))
            _issue(cx, 'commit', points, position.rows(node, 1), match)
        cx.release(match)
        corners.append(points)
    return slots, boundary, corners


def _requests(cx, sides, slots, boundary, corners, active):
    fields = cx.fields
    left, right = sides[:, :, 0].T
    shared = gather_static(cx, active, left)
    other = gather_static(cx, active, right)
    cx.issue('mul', shared, shared, other)
    cx.release(other)
    delta = cx.temp(len(sides), 3)
    match = cx.temp(1, 1)
    for index, ((first, start), (second, end)) in enumerate(sides.tolist()):
        gate = shared.rows(index, 1)
        for row, corner in ((first, start), (second, end)):
            cx.issue('lt', match, boundary.rows(row, 1).cols(corner), .5)
            cx.issue('mul', gate, gate, match)
        for src, dst in ((start, (end + 1) % 3), ((start + 1) % 3, end)):
            _issue(cx, 'same', match, slots.rows(first, 1).cols(src), slots.rows(second, 1).cols(dst))
            cx.issue('mul', gate, gate, match)
        cx.issue('sub', delta.rows(index, 1), corners[(start + 1) % 3].rows(first, 1), corners[start].rows(first, 1))
    cx.release(match)
    safe = _masked(cx, shared, delta)
    length = _norm(cx, safe)
    _release(cx, shared, delta, safe)
    denom = cx.select(active, fields['capacity'], 1.)
    saturation = emit_div(cx, fields['water'], denom)
    first = gather_static(cx, saturation, left)
    second = gather_static(cx, saturation, right)
    cx.issue('sub', first, first, second)
    request = cx.binary('mul_rows', fields['conductance'], fields['dt'])
    cx.issue('mul', request, request, length)
    cx.issue('mul', request, request, first)
    _release(cx, denom, saturation, first, second, length)
    return request


def _commit(cx, sides, request, active):
    fields = cx.fields
    water, capacity = fields['water'], fields['capacity']
    supply, drain = (cx.binary('mul_rows', fields[name], fields['dt']) for name in ('supply', 'drain'))
    incoming, outgoing = cx.binary('copy', supply), cx.binary('copy', drain)
    if len(sides):
        left, right = sides[:, :, 0].T
        forward = _positive(cx, request)
        cx.issue('neg', request, request)
        backward = _positive(cx, request)
        directions = ((left, right, forward), (right, left, backward))
        for donors, receivers, amount in directions:
            scatter_add_static(cx, outgoing, donors, amount)
            scatter_add_static(cx, incoming, receivers, amount)
    room = cx.binary('sub', capacity, water)
    give, take = _fraction(cx, water, outgoing), _fraction(cx, room, incoming)
    _release(cx, room, outgoing, incoming)
    cx.issue('mul', give, give, active)
    cx.issue('mul', take, take, active)
    absorbed, released = cx.binary('mul', supply, take), cx.binary('mul', drain, give)
    cx.issue('sub', supply, supply, absorbed)
    cx.issue('sub', drain, drain, released)
    change = cx.binary('sub', absorbed, released)
    if len(sides):
        for donors, receivers, amount in directions:
            source, target = gather_static(cx, give, donors), gather_static(cx, take, receivers)
            limit = _minimum(cx, source, target)
            cx.issue('mul', amount, amount, limit)
            _release(cx, source, target, limit)
        cx.issue('sub', request, forward, backward)
        _release(cx, forward, backward)
        negative = cx.binary('neg', request)
        scatter_add_static(cx, change, left, negative)
        scatter_add_static(cx, change, right, request)
        cx.release(negative)
    cx.issue('add', change, water, change)
    bounded = _positive(cx, change)
    updated = _minimum(cx, bounded, capacity)
    _release(cx, bounded, change, give, take)
    moisture = emit_div(cx, updated, fields['dry_mass'])
    return request, updated, absorbed, released, supply, drain, moisture


def _loads(cx, slots, material, gradient, stress):
    count = slots.shape[0]
    vertices = cx.fields['position'].shape[0]
    modes = _join(cx, stress.cols(0), stress.cols(3), stress.cols(1))
    addresses = np.arange(3 * count).reshape(count, 3)
    force, flat = _forces(cx, addresses, addresses.size, material, gradient, modes)
    cx.release(modes)
    ids = cx.temp(addresses.size, 1)
    for row, triangle in enumerate(addresses.tolist()):
        for corner, address in enumerate(triangle):
            cx.issue('copy', ids.rows(address, 1), slots.rows(row, 1).cols(corner))
    indices = cx.temp(vertices, 1)
    _issue(cx, 'indices', indices, indices)
    incidence = _pairs(cx, 'same', indices, ids)
    components = [_weighted(cx, incidence, flat.cols(axis)) for axis in range(3)]
    nodes = _join(cx, *components)
    _release(cx, flat, ids, indices, incidence, *components)
    reaction = _masked(cx, cx.fields['fixed'], nodes)
    cx.issue('neg', reaction, reaction)
    return force, nodes, reaction


def emit(cx, sides):
    fields = cx.fields
    slots, boundary, corners = _geometry(cx)
    valid = _finite(cx, fields['reference'])
    dry = _masked(cx, valid, fields['reference'])
    material = _material(cx, dry)
    zero = cx.binary('fill', valid, 0.)
    active = cx.binary('greater', fields['capacity'], zero)
    cx.release(zero)
    for mask in (valid, material.cols(5), fields['enabled']):
        cx.issue('mul', active, active, mask)
    cx.release(valid)
    old = emit_div(cx, fields['water'], fields['dry_mass'])
    alpha = fields['alpha_warp'], fields['alpha_weft']
    for value in (old, *alpha, *corners):
        finite = _finite(cx, value)
        cx.issue('mul', active, active, finite)
        cx.release(finite)
    _release(cx, *_wet(cx, dry, old, alpha, active), old)
    if len(sides):
        request = _requests(cx, sides, slots, boundary, corners, active)
    else:
        request = cx.binary('fill', fields['conductance'], 0.)
    cx.release(boundary)
    budget = _commit(cx, sides, request, active)
    moisture = budget[-1]
    valid = _finite(cx, moisture)
    cx.issue('mul', valid, valid, active)
    stretch, metric = _wet(cx, dry, moisture, alpha, valid)
    _release(cx, dry, active)
    moduli = fields['warp'], fields['weft'], fields['shear']
    gradient, strain, stress, energy = _elastic(cx, corners, material, stretch, valid, moduli)
    _release(cx, *corners)
    loads = _loads(cx, slots, material, gradient, stress)
    _release(cx, slots, material, gradient)
    return *budget, stretch, metric, strain, stress, energy, *loads, valid


def build(faces, vertices, G=1):
    sides = _sides(faces)
    count = len(faces)
    cx = Context(G)
    sizes = dict(reference=(count, 6), position=(vertices, 3), conductance=(max(1, len(sides)), 1),
                 dt=(1, 1), fixed=(vertices, 1), current_faces=(count, 3), boundary=(count, 3))
    names = tuple(name for name in BINDING.reads if name != 'faces')
    integer = {'current_faces', 'face_id', 'fixed', 'enabled', 'boundary'}
    inputs = {name: cx.temp(*sizes.get(name, (count, 1)), nl.int32 if name in integer else nl.float32)
              for name in names}
    for name, tile in inputs.items():
        cx.fields[name] = cx.binary('copy', tile) if name in integer else tile
    outputs = list(emit(cx, sides))
    valid = cx.temp(count, 1, nl.int32)
    cx.issue('copy', valid, outputs[-1])
    outputs[-1] = valid
    targets = tuple(tile.slot for tile in outputs)
    shapes, dtypes, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    if cx.slot_bytes > CAPACITY:
        raise CapacityError(f'{cx.slot_bytes} bytes per partition')
    cx.instructions['DMA'] = len(names) + len(targets)

    @nki.jit
    def kernel(reference, position, water, capacity, dry_mass, conductance, dt, supply, drain, alpha_warp,
               alpha_weft, warp, weft, shear, fixed, enabled, current_faces, face_id, boundary):
        args = (reference, position, water, capacity, dry_mass, conductance, dt, supply, drain, alpha_warp,
                alpha_weft, warp, weft, shear, fixed, enabled, current_faces, face_id, boundary)
        tiles = [nl.ndarray(shape, dtypes[index], buffer=nl.sbuf) for index, shape in enumerate(shapes)]
        for index, arg in enumerate(args):
            nisa.dma_copy(dst=tiles[index], src=arg)
        _execute(tiles, ops)
        results = []
        for index in targets:
            output = nl.ndarray(shapes[index], dtypes[index], buffer=nl.shared_hbm)
            nisa.dma_copy(dst=output, src=tiles[index])
            results.append(output)
        return tuple(results)

    types = tuple(np.int32 if name in integer else np.float32 for name in names)
    return Kernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions, cx.slot_bytes,
                  kernel, shapes[:len(names)], types, names)


def cloth_moisture_transport(reference, position, faces, water, capacity, dry_mass, conductance, dt, *,
                             supply=0., drain=0., alpha_warp=0., alpha_weft=0., warp=0., weft=0., shear=0.,
                             fixed=False, enabled=True, current_faces=None, face_id=None, boundary=False, G=1):
    if position.ndim != 3 or position.shape[-1] != 3 or water.ndim != 2:
        raise ValueError('expected batched positions and water')
    if position.dtype != np.float32 or water.dtype != np.float32:
        raise TypeError('expected float32 position and water')
    envs, vertices = position.shape[:2]
    faces = np.asarray(faces)
    if reference.ndim == 2 and reference.shape[1] == 2:
        reference = reference[faces]
    dry = _reference(reference, faces, vertices)
    count, edges = len(faces), len(_sides(faces))
    scalar = (envs, count)
    if water.shape != scalar:
        raise ValueError('expected one water mass per material triangle')
    if face_id is not None and current_faces is None:
        raise ValueError('face slots require current_faces')
    ids = np.broadcast_to(np.arange(count), scalar) if face_id is None else np.asarray(face_id)
    materials = set(range(count))
    if ids.shape != scalar or ids.dtype.kind not in 'iu' or any(set(row) != materials for row in ids):
        raise ValueError('face_id must permute material faces')
    slots = np.broadcast_to(faces if current_faces is None else current_faces, (*scalar, 3))
    if slots.dtype.kind not in 'iu' or (slots < 0).any() or (slots >= vertices).any():
        raise IndexError('invalid current vertex')

    def field(value, shape=scalar):
        return np.broadcast_to(np.asarray(value, np.float32), shape)

    data = SimpleNamespace(nenv=envs, position=position, reference=field(dry, (*scalar, 6)), water=water,
                           capacity=field(capacity), dry_mass=field(dry_mass),
                           conductance=field(conductance, (envs, edges)),
                           dt=field(field(dt, ()), (envs,)), supply=field(supply), drain=field(drain),
                           alpha_warp=field(alpha_warp), alpha_weft=field(alpha_weft), warp=field(warp),
                           weft=field(weft), shear=field(shear), fixed=np.broadcast_to(fixed, (envs, vertices)),
                           enabled=np.broadcast_to(enabled, scalar), current_faces=slots, face_id=ids,
                           boundary=np.broadcast_to(boundary, slots.shape))
    if any(mask.dtype != np.bool_ for mask in (data.fixed, data.enabled, data.boundary)):
        raise TypeError('expected boolean masks')
    for value in (water, data.capacity, data.dry_mass, data.conductance, data.dt, data.supply, data.drain):
        if not np.isfinite(value).all() or (value < 0).any():
            raise ValueError('expected finite nonnegative masses, rates, conductance and time')
    if (water > data.capacity).any() or (data.dry_mass == 0).any():
        raise ValueError('expected water within capacity and positive dry mass')
    matrix = (*scalar, 2, 2)
    sizes = ((envs, edges), *(scalar,) * 6, (*scalar, 2), matrix, matrix, matrix, scalar,
             (*scalar, 3, 3), position.shape, position.shape)
    result = ClothMoistureTransport(*(np.zeros(size, np.float32) for size in sizes), np.empty(scalar, bool))
    if not count or not envs:
        return result
    if not edges:
        data.conductance = np.zeros((envs, 1), np.float32)
    program = build(faces, vertices, G)
    width = 128 * G
    for batch, args in enumerate(program.batches(data)):
        for target, output in zip(result, program.simulate_batch(*args), strict=True):
            chunk = target[batch * width:(batch + 1) * width]
            if chunk.size:
                chunk[:] = output.reshape(width, *target.shape[1:])[:len(chunk)]
    for stiffness in (data.warp, data.weft, data.shear):
        values = stiffness[result.valid]
        if not np.isfinite(values).all() or (values < 0).any():
            raise ValueError('expected finite nonnegative stiffness')
    return result
