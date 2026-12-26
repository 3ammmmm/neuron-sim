"""Environment-local MPM velocity gradients and explicit deformation update."""

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.runtime import conv as _conv
from neuron_sim.primitives.vector_math import kernel as _math
from neuron_sim.mpm.core.mpm_grid_to_particle.kernel import execute_ops
from neuron_sim.types import Binding

BINDING = Binding('mpm_deformation_update',
                  ('grid_velocity', 'node_index', 'weight_gradient', 'deformation_gradient', 'dt',
                   'particle_valid', 'neighbor_valid'),
                  ('velocity_gradient', 'deformation_gradient_new', 'volume_ratio', 'valid', 'flipped'))


def _accumulate(cx, gradient, valid):
    grid, index, weights, _, _, particles, neighbors = (cx.fields[name] for name in BINDING.reads)
    count, width = index.shape
    nodes = grid.shape[0]
    enabled = cx.temp(count, width, nl.int32)
    cx.issue('fill', enabled, enabled, 0)
    for slot in range(width):
        cx.issue('copy_if', enabled.cols(slot), neighbors.cols(slot), particles)
    safe = cx.temp(count, width, nl.int32)
    cx.issue('fill', safe, safe, nodes)
    components = []
    for axis in range(3):
        component = cx.temp(count, width)
        cx.issue('fill', component, component, 0.)
        for slot in range(width):
            cx.issue('copy_if', component.cols(slot), weights.cols(3 * slot + axis), enabled.cols(slot))
        magnitude = cx.binary('mask_bits', component, 0x7fffffff)
        cx.issue('copy_if', safe, index, magnitude)
        for slot in range(width):
            cx.issue('copy_if', valid, particles, magnitude.cols(slot))
        cx.release(magnitude)
        components.append(component)
    cx.release(enabled)

    table = cx.temp(nodes + 1, 1)
    padding = table.rows(nodes, 1)
    cx.issue('fill', padding, padding, 0.)
    values = cx.temp(count, width)
    for row in range(3):
        cx.issue('copy', table.rows(0, nodes), grid.cols(row))
        cx.ops.append(('gather', values.ref(), table.ref(), safe.ref()))
        cx.instructions['GpSimd'] += cx.G
        for col, component in enumerate(components):
            products = cx.binary('mul', values, component)
            target = gradient.cols(3 * row + col)
            for slot in range(width):
                cx.issue('add', target, target, products.cols(slot))
            cx.release(products)
    for tile in (table, values, safe, *components):
        cx.release(tile)


def emit(cx):
    previous = cx.fields['deformation_gradient']
    gradient, updated, ratio, valid, flipped = (cx.fields[name] for name in BINDING.writes)
    cx.issue('fill', gradient, gradient, 0.)
    cx.issue('fill', valid, valid, 0)
    cx.issue('copy', updated, previous)
    if 'node_index' in cx.fields:
        _accumulate(cx, gradient, valid)
        step = cx.fields['dt']
        increment = cx.temp(*gradient.shape)
        for col in range(9):
            target = increment.cols(col)
            cx.issue('mul_rows', target, gradient.cols(col), step)
            if col % 4 == 0:
                cx.issue('offset', target, target, 1.)
        candidate = _math.emit_mat_mat(cx, increment, previous)
        cx.release(increment)
        elapsed = cx.binary('mul_rows', valid, step)
        magnitude = cx.binary('mask_bits', elapsed, 0x7fffffff)
        moving = cx.select(valid, magnitude, 0.)
        cx.release(magnitude)
        cx.release(elapsed)
        for col in range(9):
            cx.issue('copy_if', updated.cols(col), candidate.cols(col), moving)
        cx.release(moving)
        cx.release(candidate)
    area = _math.emit_cross(cx, updated.cols(3, 3), updated.cols(6, 3))
    determinant = _math.emit_dot3(cx, updated.cols(0, 3), area)
    cx.issue('copy', ratio, determinant)
    cx.issue('lt', flipped, ratio, 0.)
    cx.release(determinant)
    cx.release(area)


def build(m=None, G=1, *, nnode, nparticle, nneighbor):
    """Bind capacities only; contributing indices must be local and in range."""
    sizes = nnode, nparticle, nneighbor
    if any(type(size) is not int or size < 0 for size in sizes) or not nparticle:
        raise ValueError('expected nonnegative node/neighbor counts and a positive particle count')
    if m is not None:
        return m.cache((__name__, G, *sizes), lambda: build(G=G, nnode=nnode, nparticle=nparticle, nneighbor=nneighbor))
    cx = _conv.Context(G)
    stencil = nparticle, nneighbor
    matrix = nparticle, 9
    scalar = nparticle, 1
    tails = ((nnode, 3), stencil, (nparticle, 3 * nneighbor), matrix, (1, 1), scalar, stencil)
    types = (np.float32, np.int32, np.float32, np.float32, np.float32, np.int32, np.int32)
    names = BINDING.reads
    if not nnode or not nneighbor:
        names, tails, types = ('deformation_gradient',), (matrix,), (np.float32,)
    for name, tail, dtype in zip(names, tails, types, strict=True):
        cx.fields[name] = cx.temp(*tail, dtype=nl.int32 if dtype == np.int32 else nl.float32)
    for name, tail in zip(BINDING.writes, (matrix, matrix, scalar, scalar, scalar), strict=True):
        cx.fields[name] = cx.temp(*tail, dtype=nl.int32 if name in ('valid', 'flipped') else nl.float32)
    emit(cx)
    shapes, dtypes, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    outputs = tuple(cx.fields[name].slot for name in BINDING.writes)
    cx.instructions['DMA'] += len(names) + len(outputs)

    def launch(sources):
        slots = [nl.ndarray(shape, dtype=dtypes[num], buffer=nl.sbuf) for num, shape in enumerate(shapes)]
        for num, source in enumerate(sources):
            nisa.dma_copy(dst=slots[num], src=source)
        execute_ops(slots, ops)
        results = []
        for slot in outputs:
            result = nl.ndarray(shapes[slot], dtype=dtypes[slot], buffer=nl.shared_hbm)
            nisa.dma_copy(dst=result, src=slots[slot])
            results.append(result)
        return tuple(results)

    @nki.jit
    def kernel(grid_velocity, node_index, weight_gradient, deformation_gradient, dt, particle_valid, neighbor_valid):
        return launch((grid_velocity, node_index, weight_gradient, deformation_gradient, dt,
                       particle_valid, neighbor_valid))

    @nki.jit
    def empty(deformation_gradient):
        return launch((deformation_gradient,))

    return _conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions, cx.peak,
                        kernel if nnode and nneighbor else empty, shapes[:len(names)], types, input_names=names)
