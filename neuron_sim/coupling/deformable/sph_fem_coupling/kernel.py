"""One fused SPH/volume-node step on a static tetrahedral topology."""

from itertools import combinations
from math import pi
from types import SimpleNamespace

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.runtime import conv
from neuron_sim.primitives.vector_math.kernel import _scale, emit_cross, emit_dot3
from neuron_sim.primitives.prim_recip import emit_recip
from neuron_sim.primitives.prim_rsqrt import emit_rsqrt
from neuron_sim.sph.core.sph_density.kernel import _accumulate, _exact
from neuron_sim.types import Binding

BINDING = Binding('sph_fem_coupling', (
    'pos', 'vel', 'mass', 'valid', 'position', 'velocity', 'inv_mass', 'fixed', 'weights', 'boundary_mass',
    'reference_density', 'pressure_coefficient', 'viscosity', 'dt', 'external_force', 'node_force', 'element_force',
    'element_valid'), (
    'boundary_valid', 'boundary_pos', 'boundary_vel', 'boundary_density', 'density', 'pressure',
    'boundary_pressure_force', 'boundary_viscosity_force', 'reaction', 'feedback', 'total_force', 'total_node_force',
    'bad_mass', 'pos', 'vel', 'position', 'velocity'))
MASKS = {'valid', 'fixed', 'element_valid', 'boundary_valid', 'bad_mass'}


def _surface(reference, tets, faces):
    """Index singleton reference faces with the outward winding used for collapse tests."""
    owners = {}
    for tet in tets:
        nodes = sorted(map(int, tet))
        start, second, third, last = reference[nodes]
        edge, left, right = second - start, third - start, last - start
        normal = [left[axis - 2] * right[axis - 1] - left[axis - 1] * right[axis - 2] for axis in range(3)]
        volume = sum(edge[axis] * normal[axis] for axis in range(3))
        if volume == 0 or len(set(nodes)) != 4:
            continue
        for opposite, key in enumerate(combinations(nodes, 3)):
            oriented = key[::-1] if (-1)**opposite * volume > 0 else key
            owners[key] = oriented if key not in owners else None
    return [owners.get(tuple(sorted(face))) for face in faces]


def _masked(cx, mask, vector, fallback=None):
    result = cx.binary('fill', vector, 0.) if fallback is None else cx.binary('copy', fallback)
    for axis in range(3):
        cx.issue('copy_if', result.cols(axis), vector.cols(axis), mask)
    return result


def _recover(cx, faces, surface):
    fields = cx.fields

    def gather(field, ids):
        return conv.gather_static(cx, fields[field], ids)

    points = [gather('position', ids) for ids in zip(*(face or (0, 0, 0) for face in surface), strict=True)]
    normal = emit_cross(cx, cx.binary('sub', points[1], points[0]), cx.binary('sub', points[2], points[0]))
    square = emit_dot3(cx, normal, normal)
    enabled = cx.binary('greater', square, cx.binary('fill', square, 0.))

    def interpolate(name):
        parts = [_scale(cx, fields['weights'].cols(corner), gather(name, ids))
                 for corner, ids in enumerate(faces.T)]
        return _masked(cx, enabled, cx.binary('add', cx.binary('add', parts[0], parts[1]), parts[2]))

    return enabled, interpolate('position'), interpolate('velocity')


def _inverse(cx, value):
    return emit_recip(cx, value, seed=_exact, steps=0)


def _pairs(cx, radius, active, source_pos, source_valid, source_mass, *, wall):
    """Source-major directed pairs, including the fluid self-density diagonal."""
    op = cx.binary
    count = active.shape[0]
    sources = source_valid.shape[0]
    target = list(range(count)) * sources
    source = [index for index in range(sources) for _ in range(count)]
    delta = op('sub', conv.gather_static(cx, cx.fields['pos'], target), conv.gather_static(cx, source_pos, source))
    square = emit_dot3(cx, delta, delta)
    enabled = op('mul', conv.gather_static(cx, active, target), conv.gather_static(cx, source_valid, source))
    limit = radius * radius
    inside = op('mul', enabled, op('lt', square, float(limit)))
    square = cx.select(inside, square, 0.)
    factor = op('offset', op('scale', square, float(-1 / limit)), 1.)
    peak = np.float32(315 / (64 * pi)) / (limit * radius)
    squared = op('mul', factor, factor)
    weight = op('scale', op('mul', squared, factor), float(peak))
    mass = cx.select(inside, conv.gather_static(cx, source_mass, source), 0.)
    contributions = op('mul', weight, mass)
    if wall:
        density = op('fill', active, 0.)
        conv.scatter_add_static(cx, density, target, contributions)
    else:
        density = _accumulate(cx, [op('copy', contributions.rows(index * count, count)) for index in range(sources)])
    return density, (target, source, inside, mass, delta, square, factor, float(-6 * peak / limit))


def _forces(cx, pairs, radius, mass, volume, stress, inverse, speed, *, wall):
    op = cx.binary
    target, source, inside, other_mass, delta, square, factor, slope = pairs
    first = conv.gather_static(cx, stress, target)
    second = first if wall else conv.gather_static(cx, stress, source)
    strength = op('mul', op('neg', conv.gather_static(cx, mass, target)), other_mass)
    strength = op('mul', strength, op('add', first, second))
    gradient = (op('mul', op('scale', factor, slope), factor) if wall
                else op('scale', op('mul', factor, factor), slope))
    normal = _masked(cx, inside, _scale(cx, strength, _scale(cx, gradient, delta)))
    positive = op('greater', square, op('fill', square, 0.))
    safe = cx.select(positive, square, 1.)
    distance = op('mul', square, emit_rsqrt(cx, safe, seed=lambda ctx, arg: ctx.binary('rsqrt_exact', arg), steps=0))
    gap = op('offset', op('neg', distance), float(radius))
    laplace = op('scale', gap, float(np.float32(45 / pi) / radius**6))
    other_volume = op('mul', other_mass, conv.gather_static(cx, inverse, target if wall else source))
    volumes = op('mul', conv.gather_static(cx, volume, target), other_volume)
    drag = op('mul', op('mul_rows', volumes, cx.fields['viscosity']), laplace)
    relative = op('sub', conv.gather_static(cx, speed, source), conv.gather_static(cx, cx.fields['vel'], target))
    viscous = _masked(cx, inside, _scale(cx, drag, relative))
    return normal, viscous


def _advance(cx, pos, vel, force, inverse, enabled, step):
    op = cx.binary
    moving = op('mul', enabled, op('greater', op('abs', step), op('fill', step, 0.)))
    next_vel = op('add', vel, _scale(cx, step, _scale(cx, inverse, force)))
    next_pos = op('add', pos, _scale(cx, step, next_vel))
    return _masked(cx, moving, next_pos, pos), _masked(cx, moving, next_vel, vel)


def emit(cx, tets, faces, surface, radius):
    fields, op = cx.fields, cx.binary
    enabled, point, speed = _recover(cx, faces, surface)
    mass = fields['mass']
    positive = op('greater', mass, op('fill', mass, 0.))
    valid = op('copy', fields['valid'])
    active = op('mul', valid, op('mul', positive, op('le', mass, float(np.finfo(np.float32).max))))
    bad = op('sub', valid, active)
    clean = cx.select(active, mass, 0.)
    base, fluid = _pairs(cx, radius, active, fields['pos'], active, clean, wall=False)
    increment, wall = _pairs(cx, radius, active, point, enabled, fields['boundary_mass'], wall=True)
    density = op('add', base, increment)
    pressure = cx.select(active, op('mul', fields['pressure_coefficient'],
                                    op('sub', density, fields['reference_density'])), 0.)
    safe = cx.select(active, density, 1.)
    inverse = _inverse(cx, safe)
    volume = op('mul', clean, inverse)
    stress = op('mul', pressure, _inverse(cx, op('mul', safe, safe)))
    normal, drag = _forces(cx, wall, radius, clean, volume, stress, inverse, speed, wall=True)
    normal_sum, drag_sum = (op('fill', fields['pos'], 0.) for _ in range(2))
    conv.scatter_add_static(cx, normal_sum, wall[0], normal)
    conv.scatter_add_static(cx, drag_sum, wall[0], drag)
    reaction = op('fill', point, 0.)
    conv.scatter_add_static(cx, reaction, wall[1], op('neg', op('add', normal, drag)))
    pair, friction = _forces(cx, fluid, radius, clean, volume, stress, inverse, fields['vel'], wall=False)
    viscous = op('fill', fields['pos'], 0.)
    conv.scatter_add_static(cx, viscous, fluid[0], friction)
    external = _masked(cx, active, fields['external_force'])
    total = op('add', op('add', op('add', normal_sum, drag_sum), viscous), external)
    conv.scatter_add_static(cx, total, fluid[0], pair)
    feedback = op('fill', fields['position'], 0.)
    for corner, nodes in enumerate(faces.T):
        conv.scatter_add_static(cx, feedback, nodes, _scale(cx, fields['weights'].cols(corner), reaction))
    internal = op('fill', fields['position'], 0.)
    mask = conv.gather_static(cx, fields['element_valid'], [index for index in range(len(tets)) for _ in range(4)])
    conv.scatter_add_static(cx, internal, tets.ravel(), _masked(cx, mask, fields['element_force']))
    load = op('add', internal, op('add', feedback, fields['node_force']))
    pos, vel = _advance(cx, fields['pos'], fields['vel'], total, _inverse(cx, cx.select(active, mass, 1.)),
                        active, fields['dt'].rows(0, mass.shape[0]))
    free = op('lt', op('copy', fields['fixed']), 1.)
    position, velocity = _advance(cx, fields['position'], fields['velocity'], load, fields['inv_mass'],
                                  free, fields['dt'].rows(0, free.shape[0]))
    def mask_output(value):
        result = cx.temp(*value.shape, nl.int32)
        cx.issue('copy', result, value)
        return result

    return (mask_output(enabled), point, speed, increment, density, pressure, normal_sum, drag_sum, reaction,
            feedback, total, load, mask_output(bad), pos, vel, position, velocity)


def build(reference, tets, faces, count, smoothing_length, G=1):
    """Specialize to the reference mesh, sample connectivity, particle count and support radius."""
    reference, tets, faces = map(np.asarray, (reference, tets, faces))
    radius = np.float32(smoothing_length)
    if not np.isfinite(radius) or radius <= 0:
        raise ValueError('expected finite positive smoothing length')
    if reference.dtype != np.float32 or reference.shape != (len(reference), 3) or not np.isfinite(reference).all():
        raise ValueError('expected finite float32 reference coordinates')
    for table, width in ((tets, 4), (faces, 3)):
        if table.shape != (len(table), width) or table.dtype.kind not in 'iu':
            raise ValueError('invalid connectivity')
        if (table < 0).any() or (table >= len(reference)).any():
            raise IndexError('node out of bounds')
    surface = _surface(reference, tets, faces)
    if not len(tets):
        tets = np.zeros((1, 4), dtype=np.int32)
    if not len(faces):
        faces, surface = np.zeros((1, 3), dtype=np.int32), [None]
    particles, nodes, samples, elements = max(1, count), max(1, len(reference)), len(faces), len(tets)
    dims = ((particles, 3), (particles, 3), (particles, 1), (particles, 1), (nodes, 3), (nodes, 3), (nodes, 1),
            (nodes, 1), (samples, 3), (samples, 1), (particles, 1), (particles, 1), (1, 1), (max(particles, nodes), 1),
            (particles, 3), (nodes, 3), (4 * elements, 3), (elements, 1))
    cx = conv.Context(G)
    for name, shape in zip(BINDING.reads, dims, strict=True):
        cx.fields[name] = cx.temp(*shape, nl.int32 if name in MASKS else nl.float32)
    indices = tuple(tile.slot for tile in emit(cx, tets, faces, surface, radius))
    shapes, dtypes, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    cx.instructions['DMA'] = len(dims) + len(indices)
    if cx.slot_bytes > conv.CAPACITY:
        raise conv.CapacityError(f'{cx.slot_bytes} bytes per partition')

    @nki.jit
    def kernel(pos, vel, mass, valid, position, velocity, inv_mass, fixed, weights, boundary_mass,
               reference_density, pressure_coefficient, viscosity, dt, external_force, node_force,
               element_force, element_valid):
        slots = [nl.ndarray(shape, dtype=dtypes[index], buffer=nl.sbuf) for index, shape in enumerate(shapes)]
        for index, value in enumerate((pos, vel, mass, valid, position, velocity, inv_mass, fixed, weights,
                                       boundary_mass, reference_density, pressure_coefficient, viscosity, dt,
                                       external_force, node_force, element_force, element_valid)):
            nisa.dma_copy(dst=slots[index], src=value)
        conv.execute_ops(slots, ops)
        outputs = []
        for index in indices:
            result = nl.ndarray(shapes[index], dtype=dtypes[index], buffer=nl.shared_hbm)
            nisa.dma_copy(dst=result, src=slots[index])
            outputs.append(result)
        return tuple(outputs)

    input_types = tuple(np.int32 if name in MASKS else np.float32 for name in BINDING.reads)
    return conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions, cx.slot_bytes,
                       kernel, shapes[:len(dims)], input_types)


def prepare(pos, vel, mass, valid, reference, tets, position, velocity, inv_mass, fixed, faces, weights,
            boundary_mass, smoothing_length, reference_density, pressure_coefficient, viscosity, dt, *,
            external_force=0, node_force=0, element_force=None, element_valid=True):
    """Broadcast raw inputs and provide one disabled physical row for each empty axis."""
    nenv, count, width = pos.shape
    nodes, samples, elements = len(reference), len(faces), len(tets)
    if width != 3 or pos.dtype != np.float32 or position.dtype != np.float32:
        raise TypeError('expected float32 particle and node positions')
    if position.shape != (nenv, nodes, 3) or velocity.shape != position.shape or vel.shape != pos.shape:
        raise ValueError('inconsistent particle or volume states')
    if np.shape(mass) != (nenv, count) or np.shape(valid) != (nenv, count):
        raise ValueError('expected per-particle mass and validity')
    if np.ndim(viscosity) or not np.isfinite(viscosity) or viscosity < 0:
        raise ValueError('expected finite nonnegative scalar viscosity')
    weights = np.asarray(weights, dtype=np.float32)
    if (weights.shape != (samples, 3) or not np.isfinite(weights).all() or (weights < 0).any()
            or (abs(weights.sum(axis=1) - 1) > 8 * np.finfo(np.float32).eps).any()):
        raise ValueError('expected barycentric weights')

    def field(value, rows, *tail, dtype=np.float32):
        data = np.broadcast_to(np.asarray(value, dtype=dtype), (nenv, rows, *tail))
        return data if rows else np.zeros((nenv, 1, *tail), dtype=dtype)

    step = np.broadcast_to(np.asarray(dt, np.float32), (nenv,))
    return SimpleNamespace(
        nenv=nenv, pos=field(pos, count, 3), vel=field(vel, count, 3), mass=field(mass, count),
        valid=field(valid, count, dtype=bool), position=field(position, nodes, 3), velocity=field(velocity, nodes, 3),
        inv_mass=field(inv_mass, nodes), fixed=field(fixed, nodes, dtype=bool), weights=field(weights, samples, 3),
        boundary_mass=field(boundary_mass, samples), reference_density=field(reference_density, count),
        pressure_coefficient=field(pressure_coefficient, count), viscosity=field(viscosity, 1),
        dt=field(step[:, None], max(count, nodes)), external_force=field(external_force, count, 3),
        node_force=field(node_force, nodes, 3), element_valid=field(element_valid, elements, dtype=bool),
        element_force=field(0 if element_force is None else element_force, elements, 4, 3))


def unpack(outputs, nenv, count, samples, nodes):
    """Strip physical padding and restore the logical output types."""
    sizes = (samples, samples, samples, count, count, count, count, count, samples, nodes, count, nodes,
             count, count, count, nodes, nodes)
    result = {}
    for name, tile, rows in zip(BINDING.writes, outputs, sizes, strict=True):
        if nenv == 0:
            tail = () if name in ('boundary_valid', 'boundary_density', 'density', 'pressure', 'bad_mass') else (3,)
            result[name] = np.empty((0, rows, *tail), dtype=bool if name in MASKS else np.float32)
            continue
        array = tile.reshape(-1, *tile.shape[2:])[:nenv, :rows]
        if array.shape[-1] == 1:
            array = array[..., 0]
        if name in MASKS:
            array = array.astype(bool)
        result[name] = array
    return result


def sph_fem_coupling(pos, vel, mass, valid, reference, tets, position, velocity, inv_mass, fixed,
                     faces, weights, boundary_mass, smoothing_length, reference_density,
                     pressure_coefficient, viscosity, dt, *, external_force=0, node_force=0,
                     element_force=None, element_valid=True, G=1):
    """Run the array interface through the NKI simulator."""
    data = prepare(pos, vel, mass, valid, reference, tets, position, velocity, inv_mass, fixed, faces, weights,
                   boundary_mass, smoothing_length, reference_density, pressure_coefficient, viscosity, dt,
                   external_force=external_force, node_force=node_force, element_force=element_force,
                   element_valid=element_valid)
    program = build(reference, tets, faces, pos.shape[1], smoothing_length, G)
    chunks = [program.simulate_batch(*args) for args in program.batches(data)]
    outputs = [np.concatenate(parts) for parts in zip(*chunks, strict=True)] if chunks else [None] * len(program.writes)
    return unpack(outputs, data.nenv, pos.shape[1], len(faces), len(reference))
