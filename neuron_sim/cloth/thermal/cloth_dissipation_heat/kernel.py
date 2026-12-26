"""Resident membrane dissipation, nodal heating and thermal rest metric."""

from types import SimpleNamespace
from typing import NamedTuple

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.runtime.conv import Context, Kernel, execute_ops, gather_static, scatter_add_static
from neuron_sim.primitives.vector_math.kernel import _products, _release, _scale, emit_dot3
from neuron_sim.primitives.prim_recip import emit_recip, emit_recip_or
from neuron_sim.cloth.core.surface_triangle_deformation.kernel import _norm
from neuron_sim.types import Binding


class ClothDissipationHeat(NamedTuple):
    strain_rate: np.ndarray
    power: np.ndarray
    face_heat: np.ndarray
    node_heat: np.ndarray
    temperature: np.ndarray
    face_temperature: np.ndarray
    stretch: np.ndarray
    reference_metric: np.ndarray
    valid: np.ndarray


BINDING = Binding('cloth_dissipation_heat', (
    'reference', 'position', 'velocity', 'temperature', 'heat_capacity', 'dt', 'warp', 'weft', 'shear',
    'reference_temperature', 'alpha_warp', 'alpha_weft', 'active',
), ClothDissipationHeat._fields)


def _geometry(cx, reference, active):
    first, second = edges = tuple(cx.binary('sub', reference.cols(col, 2), reference.cols(0, 2)) for col in (2, 4))
    det = cx.binary('mul', first.cols(0), second.cols(1))
    cross = cx.binary('mul', first.cols(1), second.cols(0))
    cx.issue('sub', det, det, cross)
    cx.release(cross)
    magnitude = cx.binary('abs', det)
    padded = cx.temp(det.shape[0], 3)
    cx.issue('fill', padded, padded, 0.)
    lengths = []
    for edge in edges:
        cx.issue('copy', padded.cols(0, 2), edge)
        lengths.append(_norm(cx, padded))
    threshold = cx.binary('mul', *lengths)
    _release(cx, padded, *lengths)
    cx.issue('scale', threshold, threshold, float(np.finfo(np.float32).eps))
    valid = cx.binary('greater', magnitude, threshold)
    cx.issue('mul', valid, valid, active)
    area = cx.select(valid, magnitude, 0.)
    cx.issue('scale', area, area, 0.5)
    _release(cx, threshold, magnitude)
    reciprocal = emit_recip_or(cx, det, valid, 0., seed=lambda ctx, value: ctx.binary('recip_exact', value), steps=0)
    cx.release(det)
    inverse = []
    for axis in (0, 1):
        left = cx.binary('mul', second.cols(1 - axis), reciprocal)
        right = cx.binary('mul', first.cols(1 - axis), reciprocal)
        negative = left if axis else right
        cx.issue('neg', negative, negative)
        inverse.append((left, right))
    cx.release(reciprocal)
    return edges, inverse, area, valid


def _gradient(cx, state, corners, inverse):
    origin, first, second = [gather_static(cx, state, indices) for indices in corners]
    for edge in (first, second):
        cx.issue('sub', edge, edge, origin)
    cx.release(origin)
    axes = []
    for left, right in inverse:
        axis = _scale(cx, left, first)
        term = _scale(cx, right, second)
        cx.issue('add', axis, axis, term)
        cx.release(term)
        axes.append(axis)
    _release(cx, first, second)
    return axes


def _work(cx, fields, corners, inverse, area, valid):
    gradient = _gradient(cx, fields['position'], corners, inverse)
    motion = _gradient(cx, fields['velocity'], corners, inverse)
    for pair in inverse:
        _release(cx, *pair)
    rate = cx.temp(valid.shape[0], 3)
    power = cx.temp(valid.shape[0], 3)
    for index, (name, row, col) in enumerate((('warp', 0, 0), ('weft', 1, 1), ('shear', 0, 1))):
        dot = emit_dot3(cx, gradient[row], motion[col])
        if index == 2:
            other = emit_dot3(cx, gradient[1], motion[0])
            cx.issue('add', dot, dot, other)
            cx.release(other)
        component = rate.cols(index)
        cx.issue('fill', component, component, 0.)
        cx.issue('copy_if', component, dot, valid)
        cx.issue('mul', dot, component, component)
        viscosity = cx.select(valid, fields[name], 0.)
        target = power.cols(index)
        cx.issue('mul', target, area, viscosity)
        cx.issue('mul', target, target, dot)
        _release(cx, dot, viscosity)
    _release(cx, *gradient, *motion, area)
    heat = cx.binary('add', power.cols(0), power.cols(1))
    cx.issue('add', heat, heat, power.cols(2))
    cx.issue('mul_rows', heat, heat, fields['dt'])
    return rate, power, heat


def _advance(cx, fields, corners, heat, valid):
    temperature = fields['temperature']
    nodal = cx.binary('fill', temperature, 0.)
    share = cx.binary('scale', heat, 1 / 3)
    for indices in corners:
        scatter_add_static(cx, nodal, indices, share)
    cx.release(share)
    updated = emit_recip(cx, fields['heat_capacity'])
    cx.issue('mul', updated, updated, nodal)
    cx.issue('add', updated, temperature, updated)
    total = gather_static(cx, updated, corners[0])
    for indices in corners[1:]:
        part = gather_static(cx, updated, indices)
        cx.issue('add', total, total, part)
        cx.release(part)
    mean = cx.select(valid, total, 0.)
    cx.release(total)
    cx.issue('scale', mean, mean, 1 / 3)
    return nodal, updated, mean


def _thermal(cx, fields, edges, mean, valid):
    delta = cx.binary('sub', mean, fields['reference_temperature'])
    stretch = cx.temp(mean.shape[0], 2)
    cx.issue('fill', stretch, stretch, 0.)
    for axis, name in enumerate(('alpha_warp', 'alpha_weft')):
        value = cx.binary('mul', delta, fields[name])
        cx.issue('offset', value, value, 1.)
        cx.issue('copy_if', stretch.cols(axis), value, valid)
        cx.release(value)
    cx.release(delta)
    for edge in edges:
        cx.issue('mul', edge, edge, stretch)
    metric = cx.temp(mean.shape[0], 4)
    for row, col in ((0, 0), (0, 1), (1, 1)):
        _products(cx, metric.cols(2 * row + col), ((edges[row].cols(axis), edges[col].cols(axis)) for axis in (0, 1)))
    cx.issue('copy', metric.cols(2), metric.cols(1))
    _release(cx, *edges)
    return stretch, metric


def emit(cx, faces):
    """Borrow BINDING reads in cx.fields; return nine resident output tiles."""
    fields = cx.fields
    corners = tuple(zip(*faces, strict=True))
    edges, inverse, area, valid = _geometry(cx, fields['reference'], fields['active'])
    rate, power, heat = _work(cx, fields, corners, inverse, area, valid)
    nodal, updated, mean = _advance(cx, fields, corners, heat, valid)
    stretch, metric = _thermal(cx, fields, edges, mean, valid)
    return rate, power, heat, nodal, updated, mean, stretch, metric, valid


def build(m=None, G=1, *, faces=((0, 1, 2),), vertices=None):
    """Specialize only the connectivity and tile sizes, not the material or state."""
    faces = np.asarray(faces)
    if faces.ndim != 2 or faces.shape[1] != 3 or not len(faces) or faces.dtype.kind not in 'iu':
        raise ValueError('expected nonempty integer triangle table')
    vertices = int(faces.max()) + 1 if vertices is None else vertices
    if (faces < 0).any() or (faces >= vertices).any():
        raise IndexError('face vertex out of bounds')
    topology = tuple(tuple(map(int, face)) for face in faces)
    if m is not None:
        return m.cache((__name__, G, topology, vertices), lambda: build(G=G, faces=topology, vertices=vertices))
    cx = Context(G)
    count = len(topology)
    sizes = ((count, 6), (vertices, 3), (vertices, 3), (vertices, 1), (vertices, 1), (1, 1)) + ((count, 1),) * 7
    for name, size in zip(BINDING.reads, sizes, strict=True):
        cx.fields[name] = cx.temp(*size)
    outputs = tuple(tile.slot for tile in emit(cx, topology))
    shapes, ops = tuple(cx.shapes), tuple(cx.ops)
    cx.instructions['DMA'] = len(sizes) + len(outputs)

    @nki.jit
    def kernel(reference, position, velocity, temperature, heat_capacity, dt, warp, weft, shear,
               reference_temperature, alpha_warp, alpha_weft, active):
        slots = [nl.ndarray(shape, dtype=nl.float32, buffer=nl.sbuf) for shape in shapes]
        inputs = (reference, position, velocity, temperature, heat_capacity, dt, warp, weft, shear,
                  reference_temperature, alpha_warp, alpha_weft, active)
        for index in range(len(inputs)):
            nisa.dma_copy(dst=slots[index], src=inputs[index])
        execute_ops(slots, ops)
        results = []
        for index in outputs:
            out = nl.ndarray(shapes[index], dtype=nl.float32, buffer=nl.shared_hbm)
            nisa.dma_copy(dst=out, src=slots[index])
            results.append(out)
        return tuple(results)

    return Kernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions, cx.slot_bytes,
                  kernel, shapes[:len(sizes)])


def _prepare(reference, position, velocity, faces, temperature, heat_capacity, dt, *,
             warp, weft, shear, reference_temperature, alpha_warp, alpha_weft, active=True):
    if position.ndim != 3 or position.shape[2] != 3 or velocity.shape != position.shape:
        raise ValueError('expected position and velocity (env, vertex, 3)')
    if temperature.shape != position.shape[:2]:
        raise ValueError('expected temperature (env, vertex)')
    if any(array.dtype != np.float32 for array in (reference, position, velocity, temperature)):
        raise TypeError('expected float32 coordinates, velocities and temperatures')
    nenv, vertices = temperature.shape
    shape = (nenv, len(faces))
    if reference.shape == (vertices, 2):
        reference = reference[faces]
    if reference.shape != (len(faces), 3, 2):
        raise ValueError('expected material coordinates per vertex or face corner')
    active = np.broadcast_to(active, shape)
    if active.dtype != np.bool_:
        raise TypeError('expected boolean activity')
    capacity = np.broadcast_to(np.asarray(heat_capacity, np.float32), temperature.shape)
    step = np.broadcast_to(np.asarray(dt, np.float32), (nenv,))
    if not (np.isfinite(capacity) & (capacity > 0)).all() or not (np.isfinite(step) & (step >= 0)).all():
        raise ValueError('expected finite positive capacity and finite nonnegative step')

    def material(value):
        return np.broadcast_to(np.asarray(value, np.float32), shape)

    return SimpleNamespace(nenv=nenv, reference=np.broadcast_to(reference, (nenv, *reference.shape)),
                           position=position, velocity=velocity, temperature=temperature, heat_capacity=capacity,
                           dt=step, warp=material(warp), weft=material(weft), shear=material(shear),
                           reference_temperature=material(reference_temperature), alpha_warp=material(alpha_warp),
                           alpha_weft=material(alpha_weft), active=active)


def cloth_dissipation_heat(reference, position, velocity, faces, temperature, heat_capacity, dt, *,
                           warp, weft, shear, reference_temperature, alpha_warp, alpha_weft, active=True, G=1):
    """Simulate nonempty float32 meshes; faces are static, all field values are runtime inputs."""
    program = build(G=G, faces=faces, vertices=position.shape[1])
    data = _prepare(reference, position, velocity, faces, temperature, heat_capacity, dt, warp=warp, weft=weft,
                    shear=shear, reference_temperature=reference_temperature, alpha_warp=alpha_warp,
                    alpha_weft=alpha_weft, active=active)
    shape = data.active.shape
    result = ClothDissipationHeat(*(np.empty(size, np.float32) for size in (
        (*shape, 3), (*shape, 3), shape, temperature.shape, temperature.shape, shape, (*shape, 2), (*shape, 2, 2),
    )), np.empty(shape, bool))
    for batch, args in enumerate(program.batches(data)):
        start = batch * 128 * G
        for target, output in zip(result, program.simulate_batch(*args), strict=True):
            chunk = target[start:start + 128 * G]
            chunk[:] = output.reshape(128 * G, *target.shape[1:])[:len(chunk)]
    for viscosity in (data.warp, data.weft, data.shear):
        values = viscosity[result.valid]
        if not (np.isfinite(values) & (values >= 0)).all():
            raise ValueError('expected finite nonnegative viscosities')
    stretches = result.stretch[result.valid]
    if not (np.isfinite(stretches) & (stretches > 0)).all():
        raise ValueError('expected finite positive thermal stretches')
    return result
