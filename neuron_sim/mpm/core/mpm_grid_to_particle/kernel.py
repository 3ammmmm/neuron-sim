"""Runtime, environment-local MPM interpolation following the reference."""

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.runtime import conv as _conv
from neuron_sim.types import Binding

BINDING = Binding("mpm_grid_to_particle",
                  ("grid_velocity", "node_index", "weight", "particle_valid", "neighbor_valid"),
                  ("particle_velocity",))


def emit(cx):
    grid, index, weight, particles, neighbors = (cx.fields[name] for name in BINDING.reads)
    velocity = cx.fields["particle_velocity"]
    count, width = weight.shape
    nodes = grid.shape[0]
    cx.issue("fill", velocity, velocity, 0.)
    if not nodes or not width:
        return

    effective = cx.select(neighbors, weight, 0.)
    masked = cx.temp(count, width)
    cx.issue("fill", masked, masked, 0.)
    for slot in range(width):
        cx.issue("copy_if", masked.cols(slot), effective.cols(slot), particles)
    cx.release(effective)
    magnitude = cx.binary("mask_bits", masked, 0x7fffffff)
    safe = cx.temp(count, width, nl.int32)
    cx.issue("fill", safe, safe, nodes)
    cx.issue("copy_if", safe, index, magnitude)
    cx.release(magnitude)

    table = cx.temp(nodes + 1, 1)
    padding = table.rows(nodes, 1)
    cx.issue("fill", padding, padding, 0.)
    values = cx.temp(count, width)
    for axis in range(3):
        cx.issue("copy", table.rows(0, nodes), grid.cols(axis))
        cx.ops.append(("gather", values.ref(), table.ref(), safe.ref()))
        cx.instructions["GpSimd"] += cx.G
        cx.issue("mul", values, values, masked)
        component = velocity.cols(axis)
        for slot in range(width):
            cx.issue("add", component, component, values.cols(slot))
    for tile in (values, table, safe, masked):
        cx.release(tile)


def execute_ops(slots, ops):
    for instruction in ops:
        kind, dest, source, keys = instruction
        if kind == "gather":
            target, table, index = (_conv._view(slots, ref) for ref in (dest, source, keys))
            for group in range(target.shape[1]):
                nisa.nc_n_gather(dst=target[:, group, :, :], data=table[:, group, :, 0],
                                 indices=index[:, group, :, :].view(nl.uint32))
        else:
            _conv.execute_ops(slots, (instruction,))


def build(m=None, G=1, *, nnode, nparticle, nneighbor):
    """Specialize only dimensions. Active indices must be in [0, nnode)."""
    sizes = (nnode, nparticle, nneighbor)
    if any(type(size) is not int or size < 0 for size in sizes) or not nparticle:
        raise ValueError("expected nonnegative node and neighbor counts and a positive particle count")
    if m is not None:
        return m.cache((__name__, G, *sizes), lambda: build(G=G, nnode=nnode, nparticle=nparticle, nneighbor=nneighbor))
    cx = _conv.Context(G)
    if not nnode or not nneighbor:
        shape = cx.temp(nparticle, 3).shape
        output_shape = (128, G, *shape)
        cx.instructions.update(Vector=1, DMA=1)

        @nki.jit
        def empty(particle_valid):
            zeros = nl.ndarray(output_shape, dtype=nl.float32, buffer=nl.sbuf)
            nisa.memset(dst=zeros, value=0., engine=nisa.vector_engine)
            velocity = nl.ndarray(output_shape, dtype=nl.float32, buffer=nl.shared_hbm)
            nisa.dma_copy(dst=velocity, src=zeros)
            return velocity

        return _conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions, cx.peak,
                            empty, ((128, G, nparticle, 1),), (np.int32,), input_names=("particle_valid",))
    stencil = (nparticle, nneighbor)
    tails = ((nnode, 3), stencil, stencil, (nparticle, 1), stencil)
    types = (nl.float32, nl.int32, nl.float32, nl.int32, nl.int32)
    for name, tail, dtype in zip(BINDING.reads, tails, types, strict=True):
        cx.fields[name] = cx.temp(*tail, dtype=dtype)
    output = cx.fields["particle_velocity"] = cx.temp(nparticle, 3)
    emit(cx)
    shapes, dtypes, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    result = output.slot
    cx.instructions["DMA"] += len(tails) + 1

    @nki.jit
    def kernel(grid_velocity, node_index, weight, particle_valid, neighbor_valid):
        sources = (grid_velocity, node_index, weight, particle_valid, neighbor_valid)
        slots = [nl.ndarray(shape, dtype=dtypes[num], buffer=nl.sbuf) for num, shape in enumerate(shapes)]
        for num, source in enumerate(sources):
            nisa.dma_copy(dst=slots[num], src=source)
        execute_ops(slots, ops)
        velocity = nl.ndarray(shapes[result], dtype=nl.float32, buffer=nl.shared_hbm)
        nisa.dma_copy(dst=velocity, src=slots[result])
        return velocity

    return _conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions, cx.peak,
                        kernel, shapes[:len(tails)], (np.float32, np.int32, np.float32, np.int32, np.int32))
