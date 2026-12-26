"""Standalone NKI deposition of work by the applied side-zero friction force."""

from types import SimpleNamespace
from typing import NamedTuple

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.runtime.conv import Context, Kernel, execute_ops, gather_static, scatter_add_static
from neuron_sim.primitives.vector_math.kernel import _release, _scale, emit_dot3
from neuron_sim.primitives.prim_recip import emit_div, emit_recip
from neuron_sim.types import Binding


class ClothSeamFrictionHeat(NamedTuple):
    power: np.ndarray
    work: np.ndarray
    heat: np.ndarray
    side_heat: np.ndarray
    node_heat: np.ndarray
    temperature: np.ndarray


BINDING = Binding('cloth_seam_friction_heat', (
    'point_velocity', 'tangential_force', 'coordinate', 'temperature', 'heat_capacity',
    'effusivity', 'dt', 'active', 'sliding', 'heat_fraction',
), ClothSeamFrictionHeat._fields)


def _masked_vector(cx, source, enabled):
    result = cx.binary('fill', source, 0.)
    for axis in range(3):
        cx.issue('copy_if', result.cols(axis), source.cols(axis), enabled)
    return result


def _sample(cx, velocity, enabled, edges, side, weights):
    if velocity.shape[1] == 6:
        return _masked_vector(cx, velocity.cols(3 * side, 3), enabled)
    terms = []
    for endpoint, weight in enumerate(weights):
        nodes = gather_static(cx, velocity, edges[:, side, endpoint])
        safe = _masked_vector(cx, nodes, enabled)
        terms.append(_scale(cx, weight.cols(side), safe))
        _release(cx, nodes, safe)
    cx.issue('add', terms[0], terms[0], terms[1])
    cx.release(terms[1])
    return terms[0]


def emit(cx, velocity, force, coordinate, temperature, capacity, effusivity, dt, active, sliding,
         fraction, *, edges):
    """Borrow resident tiles; edges are static, masks and all physical state are dynamic."""
    enabled = cx.binary('mul', active, sliding)
    complement = cx.binary('neg', coordinate)
    cx.issue('offset', complement, complement, 1.)
    weights = (complement, coordinate)
    first, second = (_sample(cx, velocity, enabled, edges, side, weights) for side in range(2))
    applied = _masked_vector(cx, force, enabled)
    cx.issue('sub', second, second, first)
    raw = emit_dot3(cx, applied, second)
    _release(cx, first, second, applied, enabled)
    positive = cx.binary('ge', raw, 0.)
    power = cx.select(positive, raw, 0.)
    _release(cx, raw, positive)
    work = cx.binary('mul', power, dt)
    heat = cx.binary('mul', work, fraction)

    total = cx.binary('add', effusivity.cols(0), effusivity.cols(1))
    inverse = emit_recip(cx, total)
    side_heat = _scale(cx, inverse, effusivity)
    _release(cx, total, inverse)
    node_heat = cx.binary('fill', temperature, 0.)
    for side in range(2):
        share = side_heat.cols(side)
        cx.issue('mul', share, share, heat)
        for endpoint, weight in enumerate(weights):
            deposit = cx.binary('mul', share, weight.cols(side))
            scatter_add_static(cx, node_heat, edges[:, side, endpoint], deposit)
            cx.release(deposit)
    cx.release(complement)
    delta = emit_div(cx, node_heat, capacity)
    cx.issue('add', delta, temperature, delta)
    unchanged = cx.binary('le', node_heat, 0.)
    cx.issue('copy_if', delta, temperature, unchanged)
    cx.release(unchanged)
    return power, work, heat, side_heat, node_heat, delta


def build(m=None, G=1, *, edges, nodes, nodal=False):
    edges = np.asarray(edges)
    if edges.ndim != 3 or edges.shape[1:] != (2, 2) or edges.dtype.kind not in 'iu':
        raise ValueError('expected integer edges (seam, side, endpoint)')
    if any(not 0 <= node < nodes for node in edges.flat):
        raise IndexError('cloth node index out of bounds')
    if m is not None:
        key = (__name__, G, nodes, nodal, tuple(edges.flat))
        return m.cache(key, lambda: build(G=G, edges=edges, nodes=nodes, nodal=nodal))
    seams = len(edges)
    cx = Context(G)
    reads = BINDING.reads
    if nodal:
        reads = ('velocity', *reads[1:])
    inputs = [cx.temp(nodes, 3) if nodal else cx.temp(seams, 6), cx.temp(seams, 3), cx.temp(seams, 2),
              cx.temp(nodes, 1), cx.temp(nodes, 1), cx.temp(seams, 2), *(cx.temp(seams, 1) for _ in range(4))]
    indices = tuple(tile.slot for tile in emit(cx, *inputs, edges=edges))
    shapes, ops = tuple(cx.shapes), tuple(cx.ops)
    cx.instructions['DMA'] = len(inputs) + len(indices)

    @nki.jit
    def kernel(velocity, force, coordinate, temperature, capacity, effusivity, dt, active, sliding, fraction):
        slots = [nl.ndarray(shape, dtype=nl.float32, buffer=nl.sbuf) for shape in shapes]
        sources = (velocity, force, coordinate, temperature, capacity, effusivity, dt, active, sliding, fraction)
        for index in range(len(sources)):
            nisa.dma_copy(dst=slots[index], src=sources[index])
        execute_ops(slots, ops)
        outputs = []
        for index in indices:
            out = nl.ndarray(shapes[index], dtype=nl.float32, buffer=nl.shared_hbm)
            nisa.dma_copy(dst=out, src=slots[index])
            outputs.append(out)
        return tuple(outputs)

    return Kernel(BINDING.segment, reads, BINDING.writes, G, cx.instructions, cx.slot_bytes, kernel,
                  shapes[:len(inputs)])


def cloth_seam_friction_heat(point_velocity, tangential_force, edges, coordinate, temperature, heat_capacity,
                             effusivity, dt, active=True, sliding=True, heat_fraction=1., *, G=1):
    """Simulate reference point velocities (E,S,2,3) or sample node velocities (E,V,3) on device."""
    if any(value.dtype != np.float32 for value in (point_velocity, tangential_force, temperature)):
        raise TypeError('expected float32 states')
    nenv, nodes = temperature.shape
    seams = len(edges)
    shape = (nenv, seams)
    nodal = point_velocity.ndim == 3
    velocity_shape = (nenv, nodes, 3) if nodal else (*shape, 2, 3)
    if point_velocity.shape != velocity_shape or tangential_force.shape != (*shape, 3):
        raise ValueError('expected node or point velocities and one applied force per seam')
    data = SimpleNamespace(nenv=nenv, velocity=point_velocity, point_velocity=point_velocity,
                           tangential_force=tangential_force, temperature=temperature)
    for name, value in (('active', active), ('sliding', sliding)):
        mask = np.broadcast_to(value, shape)
        if mask.dtype != np.bool_:
            raise TypeError('expected boolean masks')
        setattr(data, name, mask)
    data.coordinate = np.broadcast_to(np.broadcast_to(coordinate, (seams, 2)), (*shape, 2))
    data.heat_capacity = np.broadcast_to(heat_capacity, temperature.shape)
    data.effusivity = np.broadcast_to(effusivity, (*shape, 2))
    data.dt = np.broadcast_to(dt, shape)
    data.heat_fraction = np.broadcast_to(heat_fraction, shape)
    outputs = ClothSeamFrictionHeat(*(np.empty(size, np.float32) for size in
                                     (shape, shape, shape, (*shape, 2), temperature.shape, temperature.shape)))
    if not seams:
        outputs.node_heat.fill(0)
        outputs.temperature[:] = temperature
        return outputs
    program = build(G=G, edges=edges, nodes=nodes, nodal=nodal)
    batch_size = 128 * G
    for batch, args in enumerate(program.batches(data)):
        start = batch * batch_size
        for target, result in zip(outputs, program.simulate_batch(*args), strict=True):
            chunk = target[start:start + batch_size]
            chunk[:] = result.reshape(batch_size, *target.shape[1:])[:len(chunk)]
    return outputs
