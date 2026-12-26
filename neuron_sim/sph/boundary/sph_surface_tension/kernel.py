"""Directed Poly6 surface tension, with particle rows parallel within each environment."""

from math import pi
from types import SimpleNamespace

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.runtime import conv
from neuron_sim.primitives.vector_math.kernel import _join, _release, _scale, emit_dot3
from neuron_sim.primitives.prim_recip import emit_div, emit_recip
from neuron_sim.primitives.prim_rsqrt import emit_rsqrt
from neuron_sim.types import Binding

BINDING = Binding('sph_surface_tension',
                  ('pos', 'vel', 'mass', 'density', 'neighbor_id', 'neighbor_valid', 'smoothing_length',
                   'surface_tension', 'dt', 'valid', 'gradient_threshold'),
                  ('gradient', 'surface', 'curvature', 'force', 'pos', 'vel'))


def _exact(cx, value):
    return cx.binary('recip_exact', value)


def _particles(cx, pos, vel, mass, density, valid):
    active = cx.binary('copy', valid)
    zero = cx.binary('fill', mass, 0.)
    for field in (mass, density, pos, vel):
        exponent = cx.binary('mask_bits', field, 0x7f800000)
        finite = cx.binary('lt', exponent, float('inf'))
        cx.release(exponent)
        for axis in range(field.shape[1]):
            cx.issue('mul', active, active, finite.cols(axis))
        cx.release(finite)
        if field.shape[1] == 1:
            positive = cx.binary('greater', field, zero)
            cx.issue('mul', active, active, positive)
            cx.release(positive)
    cx.release(zero)
    safe_mass = cx.select(active, mass, 1.)
    safe_density = cx.select(active, density, 1.)
    volume = emit_div(cx, safe_mass, safe_density, seed=_exact, steps=0)
    cx.release(safe_density)
    cx.issue('mul', volume, volume, active)
    clean = cx.binary('fill', pos, 0.)
    for axis in range(3):
        cx.issue('copy_if', clean.cols(axis), pos.cols(axis), active)
    return active, safe_mass, volume, clean


def _gather(cx, values, indices, enabled):
    """Broadcast each source once; select independently for every directed slot."""
    ones = cx.binary('fill', values, 1.)
    neighbors = [cx.binary('fill', values, 0.) for _ in range(indices.shape[1])]
    for source in range(values.shape[0]):
        lower = cx.binary('ge', indices, float(source))
        upper = cx.binary('le', indices, float(source))
        cx.issue('mul', lower, lower, upper)
        cx.issue('mul', lower, lower, enabled)
        cx.release(upper)
        lanes = cx.binary('mul_rows', ones, values.rows(source, 1))
        for slot, other in enumerate(neighbors):
            for axis in range(values.shape[1]):
                cx.issue('copy_if', other.cols(axis), lanes.cols(axis), lower.cols(slot))
        _release(cx, lanes, lower)
    cx.release(ones)
    return neighbors


def _geometry(cx, pos, volume, ids, flags, radius, active, threshold):
    radius2 = cx.binary('mul', radius)
    radius5 = cx.binary('mul', radius2)
    cx.issue('mul', radius5, radius5, radius)
    coefficient = cx.binary('fill', radius, 945 / (32 * pi))
    scale = emit_div(cx, coefficient, radius5, seed=_exact, steps=0)
    inverse = emit_recip(cx, radius2, seed=_exact, steps=0)
    _release(cx, coefficient, radius5)
    ones = cx.binary('fill', volume, 1.)
    limit = cx.binary('mul_rows', ones, radius2)
    cx.release(radius2)
    particles = _join(cx, pos, volume)
    gradient = cx.binary('fill', pos, 0.)
    edges = []
    indices = cx.binary('copy', ids)
    enabled = _scale(cx, active, flags)
    for other in _gather(cx, particles, indices, enabled):
        delta = cx.binary('sub', other.cols(0, 3), pos)
        squared = emit_dot3(cx, delta, delta)
        inside = cx.binary('greater', limit, squared)
        cx.issue('mul_rows', squared, squared, inverse)
        cx.issue('sub', squared, ones, squared)
        radial = cx.select(inside, squared, 0.)
        weight = cx.binary('mul_rows', other.cols(3), scale)
        cx.issue('mul', weight, weight, radial)
        cx.issue('mul', weight, weight, radial)
        term = _scale(cx, weight, delta)
        _release(cx, other, delta, squared, inside, radial, weight)
        cx.issue('add', gradient, gradient, term)
        edges.append(term)
    _release(cx, particles, scale, inverse, limit)

    squared = emit_dot3(cx, gradient, gradient)
    positive = cx.binary('ge', squared, 2.**-149)
    safe = cx.select(positive, squared, 1.)
    inv_length = emit_rsqrt(cx, safe)
    length = cx.binary('mul', squared, inv_length)
    cutoff = cx.binary('mul_rows', ones, threshold)
    surface = cx.binary('greater', length, cutoff)
    cx.issue('mul', inv_length, inv_length, surface)
    normal = _scale(cx, inv_length, gradient)
    _release(cx, squared, safe, positive, inv_length, length, cutoff, ones)
    normals = _join(cx, normal, surface)
    cx.release(normal)
    curvature = cx.binary('fill', volume, 0.)
    for term, other in zip(edges, _gather(cx, normals, indices, enabled), strict=True):
        diff = cx.binary('sub', normals.cols(0, 3), other.cols(0, 3))
        bend = emit_dot3(cx, diff, term)
        cx.issue('mul', bend, bend, surface)
        cx.issue('mul', bend, bend, other.cols(3))
        cx.issue('add', curvature, curvature, bend)
        _release(cx, term, other, diff, bend)
    _release(cx, normals, indices, enabled)
    return gradient, surface, curvature


def emit(cx, pos, vel, mass, density, ids, flags, radius, sigma, dt, valid, threshold):
    active, safe_mass, volume, clean = _particles(cx, pos, vel, mass, density, valid)
    gradient, surface, curvature = _geometry(cx, clean, volume, ids, flags, radius, active, threshold)
    cx.release(clean)
    cx.issue('mul_rows', volume, volume, sigma)
    cx.issue('mul', volume, volume, curvature)
    force = _scale(cx, volume, gradient)
    cx.release(volume)
    inverse = emit_recip(cx, safe_mass, seed=_exact, steps=0)
    cx.release(safe_mass)
    change = _scale(cx, inverse, force)
    cx.release(inverse)
    step = cx.binary('mask_bits', dt, 0x7fffffff)
    cx.issue('ge', step, step, 2.**-149)
    moving = cx.binary('mul_rows', active, step)
    _release(cx, step, active)
    new_vel = cx.binary('copy', vel)
    new_pos = cx.binary('copy', pos)
    for axis in range(3):
        component = change.cols(axis)
        cx.issue('mul_rows', component, component, dt)
        cx.issue('add', component, component, vel.cols(axis))
        cx.issue('copy_if', new_vel.cols(axis), component, moving)
        cx.issue('mul_rows', component, component, dt)
        cx.issue('add', component, component, pos.cols(axis))
        cx.issue('copy_if', new_pos.cols(axis), component, moving)
    _release(cx, change, moving)
    mask = cx.temp(*surface.shape, nl.int32)
    cx.issue('copy', mask, surface)
    cx.release(surface)
    return gradient, mask, curvature, force, new_pos, new_vel


def build(m=None, G=1, *, count=1, slots=1):
    if type(count) is not int or count < 1 or type(slots) is not int or slots < 1:
        raise ValueError('positive particle and slot counts required')
    if m is not None:
        return m.cache((__name__, G, count, slots), lambda: build(G=G, count=count, slots=slots))
    cx = conv.Context(G)
    vector, scalar, neighbors = (count, 3), (count, 1), (count, slots)
    layout = (vector, vector, scalar, scalar, neighbors, neighbors, (1, 1), (1, 1), (1, 1), scalar, (1, 1))
    types = tuple(np.int32 if index in (4, 5, 9) else np.float32 for index in range(len(layout)))
    inputs = [cx.temp(*shape, nl.int32 if dtype == np.int32 else nl.float32)
              for shape, dtype in zip(layout, types, strict=True)]
    indices = tuple(tile.slot for tile in emit(cx, *inputs))
    shapes, dtypes, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    if cx.slot_bytes > conv.CAPACITY:
        raise conv.CapacityError(f'{cx.slot_bytes} bytes/partition exceeds {conv.CAPACITY}')
    cx.instructions['DMA'] = len(inputs) + len(indices)

    @nki.jit
    def kernel(pos, vel, mass, density, neighbor_id, neighbor_valid, smoothing_length, surface_tension, dt,
               valid, gradient_threshold):
        tiles = [nl.ndarray(shapes[idx], dtype=dtypes[idx], buffer=nl.sbuf) for idx in range(len(shapes))]
        sources = (pos, vel, mass, density, neighbor_id, neighbor_valid, smoothing_length, surface_tension,
                   dt, valid, gradient_threshold)
        for idx, source in enumerate(sources):
            nisa.dma_copy(dst=tiles[idx], src=source)
        conv.execute_ops(tiles, ops)
        outputs = []
        for idx in indices:
            output = nl.ndarray(shapes[idx], dtype=dtypes[idx], buffer=nl.shared_hbm)
            nisa.dma_copy(dst=output, src=tiles[idx])
            outputs.append(output)
        return tuple(outputs)

    return conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions, cx.slot_bytes,
                       kernel, shapes[:len(inputs)], types)


def prepare(pos, vel, mass, density, neighbor_id, neighbor_valid, smoothing_length, surface_tension, dt,
            valid, *, gradient_threshold=0):
    pos = np.asarray(pos)
    if pos.ndim != 3 or pos.shape[2] != 3 or pos.dtype != np.float32:
        raise ValueError('expected float32 pos (env, particle, 3)')
    nenv, count = pos.shape[:2]
    vel, mass, density = (np.asarray(value, np.float32) for value in (vel, mass, density))
    valid = np.asarray(valid, bool)
    if vel.shape != pos.shape or not mass.shape == density.shape == valid.shape == pos.shape[:2]:
        raise ValueError('inconsistent particle fields')
    ids, flags = np.asarray(neighbor_id), np.asarray(neighbor_valid, bool)
    if ids.ndim != 3 or ids.shape[:2] != mass.shape or ids.dtype.kind not in 'iu' or flags.shape != ids.shape:
        raise ValueError('expected integer neighbor IDs and matching flags (env, particle, slot)')
    if np.any(ids[flags] < 0) or np.any(ids[flags] >= count):
        raise ValueError('active neighbor IDs must be in range')
    if not ids.shape[2]:
        ids = np.zeros((*mass.shape, 1), np.int32)
        flags = np.zeros_like(ids, bool)
    params = [np.asarray(value, np.float32) for value in (smoothing_length, surface_tension, gradient_threshold)]
    if any(value.ndim or not np.isfinite(value) or value < 0 for value in params) or params[0] == 0:
        raise ValueError('expected positive radius and nonnegative tension and threshold, all finite scalars')
    params.append(np.asarray(dt, np.float32))
    radius, sigma, threshold, step = (np.broadcast_to(value, (nenv,)) for value in params)
    return SimpleNamespace(nenv=nenv, pos=pos, vel=vel, mass=mass, density=density, neighbor_id=ids,
                           neighbor_valid=flags, smoothing_length=radius, surface_tension=sigma, dt=step,
                           valid=valid, gradient_threshold=threshold)


def run(*args, G=1, **kwargs):
    data = prepare(*args, **kwargs)
    result = {name: np.empty_like(data.mass if name in ('surface', 'curvature') else data.pos,
                                  dtype=bool if name == 'surface' else np.float32) for name in BINDING.writes}
    if data.mass.size:
        kernel = build(G=G, count=data.mass.shape[1], slots=data.neighbor_id.shape[2])
        width = 128 * G
        for batch, inputs in enumerate(kernel.batches(data)):
            for name, tile in zip(kernel.writes, kernel.simulate_batch(*inputs), strict=True):
                chunk = result[name][batch * width:(batch + 1) * width]
                chunk[:] = tile.reshape(width, *chunk.shape[1:])[:len(chunk)]
    return result


sph_surface_tension = run
