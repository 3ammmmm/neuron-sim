"""Moving triangular SPH boundary, with one resident tile per pair field."""

from collections import Counter
from math import pi, prod
from types import SimpleNamespace

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.runtime.conv import (
    CAPACITY,
    CapacityError,
    Context,
    Kernel,
    execute_ops,
    gather_static,
    scatter_add_static,
)
from neuron_sim.primitives.vector_math.kernel import _scale, emit_cross, emit_dot3
from neuron_sim.primitives.prim_recip import emit_recip, emit_recip_or
from neuron_sim.primitives.prim_rsqrt import emit_rsqrt
from neuron_sim.coupling.deformable.sph_cloth_pressure.static import BINDING

_DYNAMIC = BINDING.reads[:9] + BINDING.reads[12:]


def _positive(cx, value):
    return cx.binary('greater', value, cx.binary('fill', value, 0.))


def _inverse_length(cx, square):
    return emit_rsqrt(cx, cx.select(_positive(cx, square), square, 1.))


def _masked(cx, mask, vector, fallback=None):
    result = cx.binary('fill', vector, 0.) if fallback is None else cx.binary('copy', fallback)
    for axis in range(3):
        cx.issue('copy_if', result.cols(axis), vector.cols(axis), mask)
    return result


def _sum_at(cx, size, indices, values):
    total = cx.temp(size, values.shape[1])
    cx.issue('fill', total, total, 0.)
    scatter_add_static(cx, total, indices, values)
    return total


def _interpolate(cx, field, nodes, weights):
    result = cx.temp(len(nodes), 3)
    for sample, corners in enumerate(nodes):
        row = result.rows(sample, 1)
        for corner, vertex in enumerate(corners):
            source = field.rows(int(vertex), 1)
            term = cx.binary('scale', source, float(weights[sample, corner]))
            if corner:
                cx.issue('add', row, row, term)
            else:
                cx.issue('copy', row, term)
            cx.release(term)
    return result


def _geometry(cx, points, triangles, faces):
    corners = [gather_static(cx, points, column) for column in triangles.T]
    oriented = emit_cross(cx, *(cx.binary('sub', other, corners[0]) for other in corners[1:]))
    square = emit_dot3(cx, oriented, oriented)
    inverse = _inverse_length(cx, square)
    normal = _scale(cx, inverse, oriented)
    area = cx.binary('scale', cx.binary('mul', square, inverse), .5)
    portion = cx.temp(len(faces), 1)
    counts = Counter(faces)
    for sample, face in enumerate(faces):
        cx.issue('scale', portion.rows(sample, 1), area.rows(int(face), 1), 1. / int(counts[face]))
    return area, normal, portion


def _advance(cx, velocity, load, mass, enabled, step):
    inverse = emit_recip_or(cx, mass, enabled, 0.)
    change = _scale(cx, inverse, load)
    for axis in range(3):
        column = change.cols(axis)
        cx.issue('mul_rows', column, column, step)
    magnitude = cx.temp(load.shape[0], 1)
    cx.issue('sum_cols', magnitude, cx.binary('abs', load))
    moving = cx.binary('mul_rows', _positive(cx, magnitude), _positive(cx, step))
    return _masked(cx, cx.binary('mul', moving, enabled), cx.binary('add', velocity, change), velocity)


def emit(cx, triangles, faces, weights, pos, vel, mass, fluid_density, valid, node_pos, node_vel, node_mass,
         fixed, surface, radius, reference, coefficient, viscosity, step):
    """Gather current geometry, finish density before forces, then commit both sides."""
    op = cx.binary
    count, samples = pos.shape[0], len(faces)
    particles = [particle for particle in range(count) for _ in faces]
    owners = list(range(samples)) * count
    nodes = triangles[faces]
    valid, fixed = op('copy', valid), op('copy', fixed)
    finite = op('lt', op('mask_bits', mass, 0x7f800000), float('inf'))
    active = op('mul', valid, op('mul', finite, _positive(cx, mass)))
    bad = cx.temp(count, 1, nl.int32)
    cx.issue('sub', bad, valid, active)
    free = op('lt', fixed, .5)
    speed = _masked(cx, free, node_vel)
    area, normal, share = _geometry(cx, node_pos, triangles, faces)
    centers = _interpolate(cx, node_pos, nodes, weights)
    motion = _interpolate(cx, speed, nodes, weights)

    def particle(field):
        return gather_static(cx, field, particles)

    def sample(field):
        return gather_static(cx, field, owners)

    def per_pair(value):
        return op('mul_rows', op('fill', distance2, 1.), value)

    boundary = sample(op('mul_rows', share, surface))
    delta = op('sub', particle(_masked(cx, active, pos)), sample(centers))
    distance2 = emit_dot3(cx, delta, delta)
    radius2 = op('mul', radius)
    inside = op('greater', per_pair(radius2), distance2)
    hit = op('mul', inside, op('mul', particle(active), _positive(cx, boundary)))
    pair_valid = cx.temp(len(owners), 1, nl.int32)
    cx.issue('copy', pair_valid, hit)
    inverse2 = emit_recip(cx, radius2)
    radius3 = op('mul', radius2, radius)
    scale = op('scale', emit_recip(cx, radius3), 315 / (64 * pi))
    factor = op('sub', op('fill', distance2, 1.), op('mul_rows', distance2, inverse2))
    factor = cx.select(hit, factor, 0.)
    squared = op('mul', factor)
    pair_density = op('mul', boundary, op('mul_rows', op('mul', squared, factor), scale))
    increment = _sum_at(cx, count, particles, pair_density)
    density = op('add', cx.select(active, fluid_density, 0.), increment)
    pressure = cx.select(active, op('mul', coefficient, op('sub', density, reference)), 0.)

    rho = cx.select(hit, particle(density), 1.)
    inertia = cx.select(hit, particle(mass), 0.)
    gradient = op('mul_rows', squared, op('mul', op('scale', scale, -6.), inverse2))
    strength = op('mul', op('scale', particle(pressure), 2.), emit_recip(cx, op('mul', rho)))
    strength = op('mul', op('neg', op('mul', inertia, boundary)), strength)
    radial = _masked(cx, hit, _scale(cx, strength, _scale(cx, gradient, delta)))
    distance = op('mul', distance2, _inverse_length(cx, distance2))
    laplace = op('scale', emit_recip(cx, op('mul', radius3)), 45 / pi)
    laplace = op('mul_rows', op('sub', per_pair(radius), distance), laplace)
    inverse = emit_recip(cx, rho)
    drag = op('mul', op('mul', inertia, inverse), op('mul', boundary, inverse))
    drag = op('mul', op('mul_rows', drag, viscosity), laplace)
    shear = _masked(cx, hit, _scale(cx, drag, op('sub', sample(motion), particle(vel))))
    pressure_force = _sum_at(cx, count, particles, radial)
    viscosity_force = _sum_at(cx, count, particles, shear)
    force = op('add', pressure_force, viscosity_force)
    reaction = op('neg', _sum_at(cx, samples, owners, op('add', radial, shear)))
    contributions = cx.temp(3 * samples, 3)
    for index, weight in enumerate(weights.flat):
        cx.issue('scale', contributions.rows(index, 1), reaction.rows(index // 3, 1), float(weight))
    load = _sum_at(cx, node_pos.shape[0], nodes.ravel(), contributions)
    support = _masked(cx, fixed, op('neg', load))
    return (area, normal, share, centers, motion, pair_valid, pair_density, radial, shear, increment, density,
            pressure, pressure_force, viscosity_force, force, reaction, load, support,
            _advance(cx, vel, force, mass, active, step), _advance(cx, speed, load, node_mass, free, step), bad)


def build(*, count, node_count, triangles, sample_face, barycentric, G=1):
    """Specialize only topology, quadrature weights and sizes."""
    triangles, faces = np.asarray(triangles), np.asarray(sample_face)
    weights = np.asarray(barycentric, np.float32)
    if min(count, node_count) < 0:
        raise ValueError('negative size')
    if (triangles.ndim != 2 or triangles.shape[1] != 3 or triangles.dtype.kind not in 'iu'
            or any(not 0 <= index < node_count for index in triangles.flat)):
        raise ValueError('invalid triangles')
    if faces.ndim != 1 or faces.dtype.kind not in 'iu' or any(not 0 <= face < len(triangles) for face in faces):
        raise ValueError('invalid sample_face')
    if (weights.shape != (len(faces), 3) or not all(value >= 0 for value in weights.flat)
            or not all(abs(sum(row) - 1) <= 4 * np.finfo(np.float32).eps for row in weights)):
        raise ValueError('invalid barycentric coordinates')
    if not len(faces):
        triangles = np.concatenate((triangles, np.zeros((1, 3), triangles.dtype)))
        faces, weights = np.array([len(triangles) - 1]), np.zeros((1, 3))
    cx = Context(G)
    particles, vertices = max(count, 1), max(node_count, 1)
    rows = [particles] * 5 + [vertices] * 4 + [1, 1, particles, particles, 1, 1]
    types = tuple(np.int32 if name in ('valid', 'fixed') else np.float32 for name in _DYNAMIC)
    fields = [cx.temp(size, 3 if name.endswith(('pos', 'vel')) else 1, nl.int32 if kind == np.int32 else nl.float32)
              for name, size, kind in zip(_DYNAMIC, rows, types, strict=True)]
    indices = tuple(tile.slot for tile in emit(cx, triangles, faces.astype(int), weights, *fields))
    shapes, dtypes, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    cx.instructions['DMA'] = len(fields) + len(indices)
    if cx.slot_bytes > CAPACITY:
        raise CapacityError(f'{cx.slot_bytes} bytes/partition exceeds {CAPACITY}')

    @nki.jit
    def kernel(pos, vel, mass, fluid_density, valid, node_pos, node_vel, node_mass, fixed, surface_density,
               smoothing_length, reference_density, pressure_coefficient, viscosity, dt):
        inputs = (pos, vel, mass, fluid_density, valid, node_pos, node_vel, node_mass, fixed, surface_density,
                  smoothing_length, reference_density, pressure_coefficient, viscosity, dt)
        slots = [nl.ndarray(shapes[idx], dtype=dtypes[idx], buffer=nl.sbuf) for idx in range(len(shapes))]
        for idx in range(len(inputs)):
            nisa.dma_copy(dst=slots[idx], src=inputs[idx])
        execute_ops(slots, ops)
        outputs = []
        for idx in indices:
            result = nl.ndarray(shapes[idx], dtype=dtypes[idx], buffer=nl.shared_hbm)
            nisa.dma_copy(dst=result, src=slots[idx])
            outputs.append(result)
        return tuple(outputs)

    return Kernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions, cx.slot_bytes,
                  kernel, shapes[:len(fields)], types, input_names=_DYNAMIC)


def prepare(**state):
    """Broadcast the array interface and pad empty axes, without computing interactions."""
    pos = np.asarray(state['pos'])
    if pos.ndim != 3 or pos.shape[-1] != 3 or pos.dtype != np.float32:
        raise ValueError('expected float32 pos (E,N,3)')
    envs, count = pos.shape[:2]
    vertices = np.shape(state['node_pos'])[1]
    fields = SimpleNamespace(nenv=envs)
    for name in _DYNAMIC:
        size = vertices if name.startswith('node_') or name == 'fixed' else count
        shape = (envs,) if name in ('surface_density', 'smoothing_length', 'viscosity', 'dt') else (envs, size)
        if name.endswith(('pos', 'vel')):
            shape += (3,)
        kind = bool if name in ('valid', 'fixed') else np.float32
        value = np.broadcast_to(np.asarray(state[name], kind), shape)
        if len(shape) > 1 and not size:
            value = np.full((envs, 1, *shape[2:]), name == 'fixed', kind)
        setattr(fields, name, value)
    return fields


def unpack(batches, state):
    envs, count = np.shape(state['pos'])[:2]
    vertices = np.shape(state['node_pos'])[1]
    faces, samples = len(state['triangles']), len(state['sample_face'])
    pair = (count, samples)
    shapes = [(faces,), (faces, 3), (samples,), (samples, 3), (samples, 3), pair, pair, (*pair, 3), (*pair, 3),
              (count,), (count,), (count,), (count, 3), (count, 3), (count, 3), (samples, 3), (vertices, 3),
              (vertices, 3), (count, 3), (vertices, 3), (count,)]
    result = {}
    for name, shape, parts in zip(BINDING.writes, shapes, zip(*batches, strict=True), strict=True):
        flat = np.concatenate(parts).reshape(-1, prod(parts[0].shape[2:]))
        value = flat[:envs, :prod(shape)].reshape(envs, *shape)
        result[name] = value.astype(bool) if name in ('pair_valid', 'bad_mass') else value
    return result


def run(*args, G=1, **kwargs):
    state = dict(zip(BINDING.reads[:len(args)], args, strict=True)) | kwargs
    kernel = build(count=np.shape(state['pos'])[1], node_count=np.shape(state['node_pos'])[1], G=G,
                   **{name: state[name] for name in BINDING.reads[9:12]})
    return unpack([kernel.simulate_batch(*batch) for batch in kernel.batches(prepare(**state))], state)
