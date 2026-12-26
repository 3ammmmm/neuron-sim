"""Two-sided cloth evaporation on a static triangle topology, with runtime budgets."""

from types import SimpleNamespace
from typing import NamedTuple

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.runtime.conv import Context, Kernel, execute_ops, gather_static, scatter_add_static
from neuron_sim.primitives.vector_math.kernel import _release, _scale
from neuron_sim.primitives.prim_recip import emit_recip, emit_recip_or
from neuron_sim.cloth.core.surface_triangle_deformation.kernel import _edges
from neuron_sim.types import Binding


class ClothEvaporation(NamedTuple):
    area: np.ndarray
    requested_mass: np.ndarray
    flux: np.ndarray
    evaporated_mass: np.ndarray
    water_mass: np.ndarray
    temperature: np.ndarray
    fixed_heat: np.ndarray
    environment_water: np.ndarray
    environment_heat: np.ndarray


BINDING = Binding('cloth_evaporation', (
    'position', 'water_mass', 'temperature', 'heat_capacity', 'humidity', 'transfer', 'latent_heat', 'dt',
    'surface_humidity', 'minimum_temperature', 'fixed', 'active',
), ClothEvaporation._fields)


def _positive(cx, value):
    zero = cx.binary('fill', value, 0.)
    mask = cx.binary('greater', value, zero)
    cx.release(zero)
    return mask


def _inverse(cx, value):
    mask = _positive(cx, value)
    inverse = emit_recip_or(cx, value, mask, 0.)
    cx.release(mask)
    return inverse


def _requests(cx, corners, position, active, surface, humidity, transfer, step):
    vertices = cx.temp(len(corners[0]), 9)
    cx.issue('fill', vertices, vertices, 0.)
    for corner, indices in enumerate(corners):
        points = gather_static(cx, position, indices)
        for axis in range(3):
            cx.issue('copy_if', vertices.cols(3 * corner + axis), points.cols(axis), active)
        cx.release(points)
    first, second, area = _edges(cx, vertices)
    _release(cx, first, second, vertices)
    cx.issue('scale', area, area, 0.5)
    valid = _positive(cx, area)
    exposure = cx.binary('mul_rows', area, step)
    local = cx.select(valid, surface, 0.)
    request = cx.temp(*humidity.shape)
    for side in range(2):
        deficit = cx.select(valid, humidity.cols(side), 0.)
        cx.issue('sub', deficit, local, deficit)
        drying = _positive(cx, deficit)
        gradient = cx.select(drying, deficit, 0.)
        rate = cx.select(valid, transfer.cols(side), 0.)
        dest = request.cols(side)
        cx.issue('mul', dest, exposure, rate)
        cx.issue('mul', dest, dest, gradient)
        _release(cx, deficit, drying, rate, gradient)
    _release(cx, valid, exposure, local)
    return area, request


def _commit(cx, demand, water, temperature, capacity, floor, fixed, latent):
    warm = cx.binary('greater', temperature, floor)
    delta = cx.binary('sub', temperature, floor)
    sensible = cx.select(warm, delta, 0.)
    _release(cx, warm, delta)
    cx.issue('mul', sensible, sensible, capacity)
    inverse = emit_recip(cx, latent)
    available = cx.binary('mul_rows', sensible, inverse)
    _release(cx, sensible, inverse)
    cx.issue('copy_if', available, water, fixed)
    limited = cx.binary('greater', available, water)
    cx.issue('copy_if', available, water, limited)
    cx.release(limited)
    limited = cx.binary('greater', demand, available)
    loss = cx.select(limited, available, demand)
    _release(cx, available, limited)
    remaining = cx.binary('sub', water, loss)
    heat = cx.binary('mul_rows', loss, latent)
    supplied = cx.select(fixed, heat, 0.)
    inverse = _inverse(cx, capacity)
    cx.issue('mul', heat, heat, inverse)
    cx.release(inverse)
    cooled = cx.binary('sub', temperature, heat)
    cx.release(heat)
    below = cx.binary('greater', floor, cooled)
    cx.issue('copy_if', cooled, floor, below)
    cx.release(below)
    changed = _positive(cx, loss)
    updated = cx.select(changed, cooled, temperature)
    cx.issue('copy_if', updated, temperature, fixed)
    _release(cx, changed, cooled)
    return loss, remaining, updated, supplied


def emit(cx, faces, position, water, temperature, capacity, humidity, transfer, latent, step,
         surface, floor, fixed, active):
    """Borrow resident fields in binding order; return nine owned output tiles."""
    corners = tuple(zip(*faces, strict=True))
    area, request = _requests(cx, corners, position, active, surface, humidity, transfer, step)
    share = cx.binary('add', request.cols(0), request.cols(1))
    cx.issue('scale', share, share, 1 / 3)
    demand = cx.binary('fill', water, 0.)
    for indices in corners:
        scatter_add_static(cx, demand, indices, share)
    cx.release(share)
    loss, remaining, updated, supplied = _commit(cx, demand, water, temperature, capacity, floor, fixed, latent)
    ratio = _inverse(cx, demand)
    cx.issue('mul', ratio, loss, ratio)
    cx.release(demand)
    weight = gather_static(cx, ratio, corners[0])
    for indices in corners[1:]:
        part = gather_static(cx, ratio, indices)
        cx.issue('add', weight, weight, part)
        cx.release(part)
    cx.release(ratio)
    cx.issue('scale', weight, weight, 1 / 3)
    actual = _scale(cx, weight, request)
    cx.release(weight)
    received = cx.binary('copy', actual.rows(0, 1))
    for index in range(1, len(faces)):
        cx.issue('add', received, received, actual.rows(index, 1))
    energy = _scale(cx, latent, received)
    inverse = _inverse(cx, step)
    flux = cx.temp(*actual.shape)
    for side in range(2):
        cx.issue('mul_rows', flux.cols(side), actual.cols(side), inverse)
    _release(cx, inverse, actual)
    return area, request, flux, loss, remaining, updated, supplied, received, energy


def build(m=None, G=1, *, nnode, faces):
    """Specialize only the node count and the shared triangle indices."""
    faces = np.asarray(faces)
    if faces.ndim != 2 or faces.shape[1] != 3 or faces.dtype.kind not in 'iu' or not len(faces):
        raise ValueError('expected nonempty integer faces (face, 3)')
    topology = tuple(tuple(map(int, face)) for face in faces)
    if any(not 0 <= node < nnode for face in topology for node in face):
        raise IndexError('face vertex out of bounds')
    if m is not None:
        return m.cache((__name__, G, nnode, topology), lambda: build(G=G, nnode=nnode, faces=topology))
    cx = Context(G)
    node, face, sides, scalar = (nnode, 1), (len(faces), 1), (len(faces), 2), (1, 1)
    tails = ((nnode, 3), node, node, node, sides, sides, scalar, scalar, face, node, node, face)
    types = (nl.float32,) * 10 + (nl.int32, nl.int32)
    inputs = [cx.temp(*tail, dtype) for tail, dtype in zip(tails, types, strict=True)]
    outputs = tuple(tile.slot for tile in emit(cx, topology, *inputs))
    shapes, dtypes, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    cx.instructions['DMA'] = len(inputs) + len(outputs)

    @nki.jit
    def kernel(position, water, temperature, capacity, humidity, transfer, latent, step, surface, floor, fixed, active):
        slots = [nl.ndarray(shape, dtype=dtypes[index], buffer=nl.sbuf) for index, shape in enumerate(shapes)]
        sources = (position, water, temperature, capacity, humidity, transfer, latent, step,
                   surface, floor, fixed, active)
        for index, source in enumerate(sources):
            nisa.dma_copy(dst=slots[index], src=source)
        execute_ops(slots, ops)
        results = []
        for index in outputs:
            result = nl.ndarray(shapes[index], dtype=nl.float32, buffer=nl.shared_hbm)
            nisa.dma_copy(dst=result, src=slots[index])
            results.append(result)
        return tuple(results)

    return Kernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions, cx.slot_bytes,
                  kernel, shapes[:len(inputs)], (np.float32,) * 10 + (np.int32, np.int32))


def cloth_evaporation(position, faces, water_mass, temperature, heat_capacity, humidity, transfer, latent_heat, dt, *,
                      surface_humidity=1, minimum_temperature=0, fixed=False, active=True, G=1):
    """Simulate the reference evaporation for float32 states and broadcastable environmental fields."""
    nodes = position.shape[:2]
    if position.ndim != 3 or position.shape[2] != 3 or water_mass.shape != nodes or temperature.shape != nodes:
        raise ValueError('expected positions (env, vertex, 3) and node states (env, vertex)')
    if any(state.dtype != np.float32 for state in (position, water_mass, temperature)):
        raise TypeError('expected float32 states')
    nenv, nnode = nodes
    program = build(G=G, nnode=nnode, faces=faces)
    face = (nenv, len(faces))
    sides = (*face, 2)
    data = SimpleNamespace(nenv=nenv, position=position, water_mass=water_mass, temperature=temperature,
                           heat_capacity=np.broadcast_to(heat_capacity, nodes),
                           humidity=np.broadcast_to(humidity, sides),
                           transfer=np.broadcast_to(transfer, sides), latent_heat=np.broadcast_to(latent_heat, (nenv,)),
                           dt=np.broadcast_to(dt, (nenv,)), surface_humidity=np.broadcast_to(surface_humidity, face),
                           minimum_temperature=np.broadcast_to(minimum_temperature, nodes),
                           fixed=np.broadcast_to(fixed, nodes), active=np.broadcast_to(active, face))
    if data.fixed.dtype != np.bool_ or data.active.dtype != np.bool_:
        raise TypeError('expected boolean active and fixed masks')
    shapes = (face, sides, sides, nodes, nodes, nodes, nodes, (nenv, 2), (nenv, 2))
    results = ClothEvaporation(*(np.empty(shape, np.float32) for shape in shapes))
    for batch, args in enumerate(program.batches(data)):
        start = batch * 128 * G
        for dest, output in zip(results, program.simulate_batch(*args), strict=True):
            chunk = dest[start:start + 128 * G]
            chunk[:] = output.reshape(128 * G, *dest.shape[1:])[:len(chunk)]
    return results
