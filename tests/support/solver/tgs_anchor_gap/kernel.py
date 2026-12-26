"""Standalone NKI implementation of the tgs_anchor_gap reference geometry."""

from types import SimpleNamespace

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.runtime import conv as _conv
from neuron_sim.primitives.vector_math import kernel as _math
from neuron_sim.types import Binding

BINDING = Binding('tgs_anchor_gap', ('anchor', 'xpos0', 'xquat0', 'xpos', 'xquat', 'normal', 'gap0', 'valid'),
                  ('world', 'gap'))


def emit(cx, anchor, xpos0, xquat0, xpos, xquat, normal, gap0, valid):
    """Borrow [128,G,slots,width] tiles, with the two sides adjacent in width."""
    world = cx.temp(*anchor.shape)
    cx.issue('fill', world, world, 0.)
    motions = []
    for side in (0, 1):
        offset = 3 * side
        local = anchor.cols(offset, 3)
        initial = _math.emit_rotate(cx, local, xquat0.cols(4 * side, 4))
        cx.issue('add', initial, initial, xpos0.cols(offset, 3))
        current = _math.emit_rotate(cx, local, xquat.cols(4 * side, 4))
        cx.issue('add', current, current, xpos.cols(offset, 3))
        for axis in range(3):
            cx.issue('copy_if', world.cols(offset + axis), current.cols(axis), valid)
        cx.issue('sub', current, current, initial)
        cx.release(initial)
        motions.append(current)

    first, second = motions
    cx.issue('sub', second, second, first)
    cx.release(first)
    change = _math.emit_dot3(cx, normal, second)
    cx.release(second)
    cx.issue('add', change, gap0, change)
    gap = cx.select(valid, change, 0.)
    cx.release(change)
    return world, gap


def build(nslot, G=1):
    """Specialize the local array binding for a fixed nonempty contact capacity."""
    if nslot < 1:
        raise ValueError('expected a positive slot count')
    cx = _conv.Context(G)
    inputs = [cx.temp(nslot, width) for width in (6, 6, 8, 6, 8, 3, 1)]
    inputs.append(cx.temp(nslot, 1, nl.int32))
    world, gap = emit(cx, *inputs)
    outputs = world.slot, gap.slot
    shapes, dtypes, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    cx.instructions['DMA'] = len(inputs) + len(outputs)

    @nki.jit
    def kernel(anchor, xpos0, xquat0, xpos, xquat, normal, gap0, valid):
        slots = [nl.ndarray(shape, dtypes[index], buffer=nl.sbuf) for index, shape in enumerate(shapes)]
        for index, field in enumerate((anchor, xpos0, xquat0, xpos, xquat, normal, gap0, valid)):
            nisa.dma_copy(dst=slots[index], src=field)
        _conv.execute_ops(slots, ops)
        result = []
        for port in outputs:
            output = nl.ndarray(shapes[port], nl.float32, buffer=nl.shared_hbm)
            nisa.dma_copy(dst=output, src=slots[port])
            result.append(output)
        return tuple(result)

    return _conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions, cx.slot_bytes,
                        kernel, shapes[:len(inputs)], (np.float32,) * 7 + (np.int32,))


def tgs_anchor_gap(anchor, xpos0, xquat0, xpos, xquat, normal, gap0, valid, *, G=1):
    """Simulate fixed-anchor substeps on [environment, slot, ...] float32 arrays."""
    nenv, nslot = valid.shape
    fields = anchor, xpos0, xquat0, xpos, xquat, normal, gap0, valid
    if any(field.dtype != np.float32 for field in fields[:-1]) or valid.dtype != np.bool_:
        raise TypeError('expected float32 geometry and boolean valid')
    if not nenv or not nslot:
        return np.empty_like(anchor), np.empty_like(gap0)
    kernel = build(nslot, G)
    data = SimpleNamespace(nenv=nenv, **dict(zip(BINDING.reads, fields, strict=True)))
    batches = [kernel.simulate_batch(*args) for args in kernel.batches(data)]
    worlds, gaps = zip(*batches, strict=True)
    return (np.concatenate(worlds).reshape(-1, nslot, 2, 3)[:nenv],
            np.concatenate(gaps).reshape(-1, nslot)[:nenv])
