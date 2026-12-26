"""One resident moisture step on a static triangle mesh."""

from types import SimpleNamespace
from typing import NamedTuple

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.runtime.conv import Context, Kernel, execute_ops, gather_static, scatter_add_static
from neuron_sim.primitives.prim_recip import emit_recip_or
from neuron_sim.types import Binding


class ClothMoistureMass(NamedTuple):
    water: np.ndarray
    exchange: np.ndarray
    absorbed: np.ndarray
    released: np.ndarray
    wet_mass: np.ndarray
    mass: np.ndarray
    inv_mass: np.ndarray
    body_force: np.ndarray
    fixed_load: np.ndarray


BINDING = Binding('cloth_moisture_mass', ('reference_area', 'dry_mass', 'water', 'capacity', 'flux',
                                         'conductance', 'dt', 'fixed', 'gravity', 'valid'), ClothMoistureMass._fields)


def _minimum(cx, left, right):
    larger = cx.binary('greater', left, right)
    result = cx.select(larger, right, left)
    cx.release(larger)
    return result


def _positive(cx, value):
    positive = cx.binary('ge', value, 0.)
    result = cx.select(positive, value, 0.)
    cx.release(positive)
    return result


def _fraction(cx, available, requested):
    limited = cx.binary('greater', requested, available)
    inverse = emit_recip_or(cx, requested, limited, 0.)
    cx.issue('mul', inverse, inverse, available)
    result = cx.select(limited, inverse, 1.)
    cx.release(inverse)
    cx.release(limited)
    return result


def _exchange(cx, pairs, active, initial, capacity):
    exchange = cx.binary('fill', initial, 0.)
    if not pairs:
        return exchange
    left, right = zip(*pairs, strict=True)
    density = emit_recip_or(cx, cx.fields['reference_area'], active, 0.)
    cx.issue('mul', density, density, initial)
    rate = cx.binary('mul', cx.fields['dt'], cx.fields['conductance'])
    request = gather_static(cx, density, left)
    other = gather_static(cx, density, right)
    cx.issue('sub', request, request, other)
    cx.issue('mul_rows', request, request, rate)
    for tile in (density, rate, other):
        cx.release(tile)
    for endpoints in (left, right):
        enabled = gather_static(cx, active, endpoints)
        cx.issue('mul', request, request, enabled)
        cx.release(enabled)

    outgoing = cx.binary('fill', initial, 0.)
    incoming = cx.binary('fill', initial, 0.)
    forward = _positive(cx, request)
    cx.issue('scale', request, request, -1.)
    backward = _positive(cx, request)
    cx.release(request)
    directions = ((left, right, forward), (right, left, backward))
    for donors, receivers, amount in directions:
        scatter_add_static(cx, outgoing, donors, amount)
        scatter_add_static(cx, incoming, receivers, amount)
    supply = _fraction(cx, initial, outgoing)
    room = cx.binary('sub', capacity, initial)
    space = _fraction(cx, room, incoming)
    for tile in (room, outgoing, incoming):
        cx.release(tile)
    for donors, receivers, amount in directions:
        source = gather_static(cx, supply, donors)
        target = gather_static(cx, space, receivers)
        limit = _minimum(cx, source, target)
        cx.issue('mul', amount, amount, limit)
        for tile in (source, target, limit):
            cx.release(tile)
    cx.issue('sub', forward, forward, backward)
    scatter_add_static(cx, exchange, right, forward)
    cx.issue('scale', forward, forward, -1.)
    scatter_add_static(cx, exchange, left, forward)
    for tile in (forward, backward, supply, space):
        cx.release(tile)
    return exchange


def emit(cx, faces, pairs):
    """Borrow input fields, return resident outputs; pairs are unique and undirected."""
    fields = cx.fields
    area, fixed = fields['reference_area'], fields['fixed']
    zero = cx.binary('fill', area, 0.)
    active = cx.binary('greater', area, zero)
    cx.release(zero)
    cx.issue('mul', active, active, fields['valid'])
    initial = cx.select(active, fields['water'], 0.)
    capacity = cx.select(active, fields['capacity'], 0.)
    exchange = _exchange(cx, pairs, active, initial, capacity)
    cx.issue('add', initial, initial, exchange)
    nonnegative = _positive(cx, initial)
    internal = _minimum(cx, nonnegative, capacity)
    cx.release(initial)
    cx.release(nonnegative)
    external = cx.select(active, area, 0.)
    cx.issue('mul_rows', external, external, fields['dt'])
    flux = cx.select(active, fields['flux'], 0.)
    cx.issue('mul', external, external, flux)
    cx.release(flux)
    room = cx.binary('sub', capacity, internal)
    gain = _positive(cx, external)
    absorbed = _minimum(cx, gain, room)
    cx.issue('scale', external, external, -1.)
    loss = _positive(cx, external)
    released = _minimum(cx, loss, internal)
    for tile in (room, gain, loss, external):
        cx.release(tile)
    cx.issue('add', internal, internal, absorbed)
    updated = _minimum(cx, internal, capacity)
    cx.issue('sub', updated, updated, released)
    water = cx.select(active, updated, fields['water'])
    wet = cx.select(active, fields['dry_mass'], 0.)
    cx.issue('add', wet, wet, updated)
    for tile in (active, updated, internal, capacity):
        cx.release(tile)

    share = cx.binary('scale', wet, 1. / 3.)
    mass = cx.binary('fill', fixed, 0.)
    for corner in faces.T:
        scatter_add_static(cx, mass, corner, share)
    cx.release(share)
    free = cx.binary('lt', fixed, 1.)
    zero = cx.binary('fill', mass, 0.)
    movable = cx.binary('greater', mass, zero)
    cx.issue('mul', movable, movable, free)
    inverse = emit_recip_or(cx, mass, movable, 0.)
    for tile in (free, zero, movable):
        cx.release(tile)
    force = cx.temp(mass.shape[0], 3)
    load = cx.binary('fill', force, 0.)
    for axis in range(3):
        cx.issue('mul_rows', force.cols(axis), mass, fields['gravity'].cols(axis))
        cx.issue('copy_if', load.cols(axis), force.cols(axis), fixed)
    return water, exchange, absorbed, released, wet, mass, inverse, force, load


def build(m=None, G=1, *, faces=None, adjacency=None, vertices=None):
    if m is not None:
        return m.cache((__name__, G), lambda: build(G=G, faces=m.faces, adjacency=m.adjacency, vertices=m.vertices))
    faces, adjacency = np.asarray(faces), np.asarray(adjacency)
    for indices, width, size in ((faces, 3, vertices), (adjacency, 2, len(faces))):
        if indices.ndim != 2 or indices.shape[1] != width or indices.dtype.kind not in 'iu':
            raise ValueError('expected integer triangles and face pairs')
        if any(not 0 <= index < size for index in indices.flat):
            raise IndexError('cloth index out of bounds')
    pairs = sorted({(min(first, second), max(first, second)) for first, second in adjacency if first != second})
    cx = Context(G)
    for name in BINDING.reads:
        rows = vertices if name == 'fixed' else 1 if name in ('dt', 'conductance', 'gravity') else len(faces)
        cx.fields[name] = cx.temp(rows, 3 if name == 'gravity' else 1)
    inputs = tuple(cx.shapes)
    outputs = tuple(tile.slot for tile in emit(cx, faces, pairs))
    shapes, ops = tuple(cx.shapes), tuple(cx.ops)
    cx.instructions['DMA'] = len(inputs) + len(outputs)

    @nki.jit
    def kernel(area, dry, water, capacity, flux, conductance, dt, fixed, gravity, valid):
        args = (area, dry, water, capacity, flux, conductance, dt, fixed, gravity, valid)
        slots = [nl.ndarray(shape, nl.float32, buffer=nl.sbuf) for shape in shapes]
        for index in range(len(inputs)):
            nisa.dma_copy(dst=slots[index], src=args[index])
        execute_ops(slots, ops)
        result = []
        for index in outputs:
            field = nl.ndarray(shapes[index], nl.float32, buffer=nl.shared_hbm)
            nisa.dma_copy(dst=field, src=slots[index])
            result.append(field)
        return tuple(result)

    return Kernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions, cx.slot_bytes, kernel, inputs)


def run(faces, adjacency, reference_area, dry_mass, water, capacity, flux, conductance, dt, fixed, gravity,
        valid=True, *, G=1):
    """Simulate a step; feed the returned water into the next step."""
    water, fixed = np.asarray(water), np.asarray(fixed)
    if water.ndim != 2 or water.dtype != np.float32 or water.shape[1] != len(faces):
        raise ValueError('expected float32 water (environment, face)')
    if fixed.ndim not in (1, 2) or fixed.dtype != np.bool_:
        raise ValueError('expected boolean vertex flags')
    environments, count = water.shape
    vertices = fixed.shape[-1]
    program = build(G=G, faces=faces, adjacency=adjacency, vertices=vertices)
    data = SimpleNamespace(nenv=environments)
    args = (reference_area, dry_mass, water, capacity, flux, conductance, dt, fixed, gravity, valid)
    for name, value, shape in zip(program.reads, args, program.shapes, strict=True):
        tail = (shape[2],) if shape[3] == 1 else (shape[3],)
        setattr(data, name, np.broadcast_to(value, (environments, *tail)))
    sizes = [(count,)] * 5 + [(vertices,)] * 2 + [(vertices, 3)] * 2
    result = ClothMoistureMass(*(np.empty((environments, *size), np.float32) for size in sizes))
    for batch, inputs in enumerate(program.batches(data)):
        start = batch * 128 * G
        for dest, tile in zip(result, program.simulate_batch(*inputs), strict=True):
            chunk = dest[start:start + 128 * G]
            chunk[:] = tile.reshape(128 * G, *dest.shape[1:])[:len(chunk)]
    return result
