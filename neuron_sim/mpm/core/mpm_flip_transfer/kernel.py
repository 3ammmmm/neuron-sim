"""Two-snapshot MPM interpolation, PIC/FLIP blending and particle advection."""

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.runtime import conv as _conv
from neuron_sim.mpm.core.mpm_particle_advection import kernel as mpm_particle_advection
from neuron_sim.mpm.core.mpm_grid_to_particle.kernel import execute_ops
from neuron_sim.types import Binding

BINDING = Binding(
    "mpm_flip_transfer",
    ("position", "velocity", "node_index", "weight", "particle_valid", "neighbor_valid", "fixed",
     "grid_mass", "grid_velocity_before", "grid_velocity_after", "flip_ratio", "dt"),
    ("grid_delta", "pic_velocity", "flip_delta", "velocity", "position", "updated"),
)


def _gather(cx, values, table, index):
    cx.ops.append(("gather", values.ref(), table.ref(), index.ref()))
    cx.instructions["GpSimd"] += cx.G


def _indices(cx, nodes):
    fields = cx.fields
    weight = fields["weight"]
    count, width = weight.shape
    movable = cx.temp(count, 1, nl.int32)
    cx.issue("copy", movable, fields["particle_valid"])
    zero = cx.temp(count, 1, nl.int32)
    cx.issue("fill", zero, zero, 0)
    cx.issue("copy_if", movable, zero, fields["fixed"])
    cx.release(zero)
    valid = cx.select(fields["neighbor_valid"], weight, 0.)
    masked = cx.temp(count, width)
    cx.issue("fill", masked, masked, 0.)
    for slot in range(width):
        cx.issue("copy_if", masked.cols(slot), valid.cols(slot), movable)
    cx.release(valid)
    cx.release(movable)
    magnitude = cx.binary("mask_bits", masked, 0x7fffffff)
    cx.release(masked)
    index = cx.temp(count, width, nl.int32)
    cx.issue("fill", index, index, nodes)
    cx.issue("copy_if", index, fields["node_index"], magnitude)
    cx.release(magnitude)
    return index


def _interpolate(cx, delta, pic, change, updated):
    mass = cx.fields["grid_mass"]
    before, after = cx.fields["grid_velocity_before"], cx.fields["grid_velocity_after"]
    weight = cx.fields["weight"]
    nodes = mass.shape[0]
    index = _indices(cx, nodes)
    table = cx.temp(nodes + 1, 1)
    cx.issue("fill", table, table, 0.)
    data = table.rows(0, nodes)
    occupied = cx.binary("greater", mass, data)
    cx.issue("copy", data, occupied)
    values = cx.temp(*weight.shape)
    _gather(cx, values, table, index)
    coefficient = cx.select(values, weight, 0.)
    cx.issue("fill", updated, updated, 0)
    for slot in range(weight.shape[1]):
        cx.issue("copy_if", updated, cx.fields["particle_valid"], values.cols(slot))

    cx.issue("fill", pic, pic, 0.)
    cx.issue("fill", change, change, 0.)
    for axis in range(3):
        initial = cx.select(occupied, before.cols(axis), 0.)
        cx.issue("fill", data, data, 0.)
        cx.issue("copy_if", data, after.cols(axis), occupied)
        cx.issue("sub", delta.cols(axis), data, initial)
        cx.release(initial)
        for dest in (pic, change):
            if dest is change:
                cx.issue("copy", data, delta.cols(axis))
            _gather(cx, values, table, index)
            cx.issue("mul", values, values, coefficient)
            component = dest.cols(axis)
            for slot in range(weight.shape[1]):
                cx.issue("add", component, component, values.cols(slot))
    for tile in (index, table, occupied, values, coefficient):
        cx.release(tile)


def emit(cx):
    """Replace the particle state bindings with fresh tiles; retain the input slots."""
    fields = cx.fields
    velocity = fields["velocity"]
    delta = fields["grid_delta"] = cx.temp(*fields["grid_velocity_after"].shape)
    pic = fields["pic_velocity"] = cx.temp(*velocity.shape)
    change = fields["flip_delta"] = cx.temp(*velocity.shape)
    updated = fields["updated"] = cx.temp(*fields["particle_valid"].shape, nl.int32)
    _interpolate(cx, delta, pic, change, updated)

    ratio = cx.select(updated, fields["flip_ratio"], 0.)
    complement = cx.binary("fill", ratio, 1.)
    cx.issue("sub", complement, complement, ratio)
    speed = cx.binary("copy", velocity)
    for axis in range(3):
        flip = cx.select(updated, velocity.cols(axis), 0.)
        cx.issue("add", flip, flip, change.cols(axis))
        cx.issue("mul", flip, flip, ratio)
        mixed = cx.binary("mul", pic.cols(axis), complement)
        cx.issue("add", mixed, mixed, flip)
        cx.issue("copy_if", speed.cols(axis), mixed, updated)
        cx.release(mixed)
        cx.release(flip)
    cx.release(ratio)
    cx.release(complement)
    position = cx.temp(*velocity.shape)
    cx.fields = dict(fields, velocity_new=speed, particle_valid=updated, position_next=position)
    mpm_particle_advection.emit(cx)
    cx.fields = fields
    fields.update(position=position, velocity=speed)


def build(m=None, G=1, *, nnode, nparticle, nneighbor):
    """Use local in-range active indices, updated ratios in [0,1] and per-environment dt."""
    sizes = (nnode, nparticle, nneighbor)
    if any(type(size) is not int or size < 1 for size in sizes):
        raise ValueError("expected positive node, particle and neighbor counts")
    if m is not None:
        return m.cache((__name__, G, *sizes), lambda: build(G=G, nnode=nnode, nparticle=nparticle, nneighbor=nneighbor))
    cx = _conv.Context(G)
    vector, scalar, stencil = (nparticle, 3), (nparticle, 1), (nparticle, nneighbor)
    grid = (nnode, 3)
    tails = (vector, vector, stencil, stencil, scalar, stencil, scalar, (nnode, 1), grid, grid, scalar, (1, 1))
    integers = {"node_index", "particle_valid", "neighbor_valid", "fixed"}
    for name, tail in zip(BINDING.reads, tails, strict=True):
        cx.fields[name] = cx.temp(*tail, nl.int32 if name in integers else nl.float32)
    emit(cx)
    shapes, types, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    results = tuple(cx.fields[name].slot for name in BINDING.writes)
    cx.instructions["DMA"] += len(tails) + len(results)

    @nki.jit
    def kernel(position, velocity, node_index, weight, particle_valid, neighbor_valid, fixed,
               grid_mass, grid_velocity_before, grid_velocity_after, flip_ratio, dt):
        inputs = (position, velocity, node_index, weight, particle_valid, neighbor_valid, fixed,
                  grid_mass, grid_velocity_before, grid_velocity_after, flip_ratio, dt)
        slots = [nl.ndarray(shape, dtype=types[num], buffer=nl.sbuf) for num, shape in enumerate(shapes)]
        for num, source in enumerate(inputs):
            nisa.dma_copy(dst=slots[num], src=source)
        execute_ops(slots, ops)
        outputs = []
        for num in results:
            output = nl.ndarray(shapes[num], dtype=types[num], buffer=nl.shared_hbm)
            nisa.dma_copy(dst=output, src=slots[num])
            outputs.append(output)
        return tuple(outputs)

    dtypes = tuple(np.int32 if name in integers else np.float32 for name in BINDING.reads)
    return _conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions, cx.peak,
                        kernel, shapes[:len(tails)], dtypes)
