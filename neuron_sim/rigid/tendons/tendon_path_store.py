# Copyright 2021 DeepMind Technologies Limited
# Adapted from https://github.com/google-deepmind/mujoco; upstream terms apply to the original portions.
# Upstream files: src/engine/engine_core_smooth.c (MuJoCo 4.1.0).
# Changes: shared gather map.
"""Store current tendon paths into the caller's point-major SBUF tables."""

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.ops.operator import Operator
from neuron_sim.runtime import conv as _conv
from neuron_sim.rigid.tendons.tendon_path_slice import kernel as _tendon_path_slice
from neuron_sim.types import Binding

OPERATOR = Operator(
    name="tendon_path_store",
    summary="Store current tendon paths into caller-owned point-major tables.",
    reference=(),
    kernel=("build", "BINDING", "execute_ops", "emit"),
    static=(),
    host=(),
    device_entry=None,
    status="chip",
    internal=True,
)

BINDING = Binding('_tendon_path_store',
                  ('ten_wrapadr', 'ten_wrapnum', 'path_obj', 'path_xpos', 'wrap_obj', 'wrap_xpos'),
                  ('wrap_obj', 'wrap_xpos'))


def execute_ops(slots, ops):
    for op, dest, left, right in ops:
        if op == 'path_relative':
            dst = _conv._view(slots, dest)
            start = _conv._view(slots, right).broadcast(2, dst.shape[2])
            nisa.tensor_tensor(dst=dst, data1=_conv._view(slots, left), data2=start, op=nl.subtract,
                               engine=nisa.vector_engine)
        else:
            _tendon_path_slice.execute_ops(slots, ((op, dest, left, right),))


def emit(cx, ten_wrapadr, ten_wrapnum, path_obj, path_xpos, wrap_obj, wrap_xpos):
    """Update the last two tiles in place. Source rows flatten (tendon, local point)."""
    tendons, points = ten_wrapadr.shape[0], wrap_obj.shape[0]
    if not points or not tendons or not path_obj.shape[0]:
        return wrap_obj, wrap_xpos
    capacity, remainder = divmod(path_obj.shape[0], tendons)
    if remainder or path_xpos.shape != (tendons * capacity, 3) or wrap_xpos.shape != (points, 3):
        raise ValueError('incompatible paired path tables')
    offsets, index, relative, candidate, valid = (cx.temp(points, 1, nl.int32) for _ in range(5))
    cx.ops.append(('path_offsets', offsets.ref(), None, None))
    cx.instructions['GpSimd'] += 1
    cx.issue('copy', index, offsets)
    for tendon in range(tendons):
        start, count = ten_wrapadr.rows(tendon, 1), ten_wrapnum.rows(tendon, 1)
        cx.ops.append(('path_relative', relative.ref(), offsets.ref(), start.ref()))
        cx.ops.append(('path_valid', valid.ref(), relative.ref(), count.ref()))
        cx.instructions['Vector'] += 2
        cx.issue('ge', candidate, relative, 0)
        cx.issue('mul', valid, valid, candidate)
        cx.issue('offset', candidate, relative, points + tendon * capacity)
        cx.issue('copy_if', index, candidate, valid)
    for tile in (offsets, relative, candidate, valid):
        cx.release(tile)

    for paths, previous in ((path_obj, wrap_obj), (path_xpos, wrap_xpos)):
        width = previous.shape[1]
        table = cx.temp(points + paths.shape[0], width, cx.dtypes[paths.slot])
        cx.issue('copy', table.rows(0, points), previous)
        cx.issue('copy', table.rows(points, paths.shape[0]), paths)
        components = cx.temp(points, width, nl.uint32)
        result = cx.temp(points, width, cx.dtypes[previous.slot])
        for component in range(width):
            cx.ops.append(('contact_offset', components.cols(component).ref(), index.ref(), (width, component)))
            cx.instructions['Vector'] += 1
        cx.ops.append(('contact_gather', result.ref(), table.ref(), components.ref()))
        cx.instructions['GpSimd'] += cx.G
        cx.issue('copy', previous, result)
        for tile in (table, components, result):
            cx.release(tile)
    cx.release(index)
    return wrap_obj, wrap_xpos


def build(model, G=1, *, capacity=None):
    """Specialize only dimensions; capacity is the input point count per tendon."""
    cx = _conv.Context(G)
    tendons, points = len(model.tendon_type), 2 * len(model.wrap_type)
    rows = tendons * (points if capacity is None else capacity)
    fields = (cx.temp(tendons, 1, nl.int32), cx.temp(tendons, 1, nl.int32), cx.temp(rows, 1, nl.int32),
              cx.temp(rows, 3), cx.temp(points, 1, nl.int32), cx.temp(points, 3))
    targets = tuple(tile.slot for tile in emit(cx, *fields))
    shapes, dtypes, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    cx.instructions['DMA'] += len(fields) + len(targets)

    @nki.jit
    def kernel(ten_wrapadr, ten_wrapnum, path_obj, path_xpos, wrap_obj, wrap_xpos):
        slots = [nl.ndarray(shape, dtypes[num], buffer=nl.sbuf) for num, shape in enumerate(shapes)]
        for num, field in enumerate((ten_wrapadr, ten_wrapnum, path_obj, path_xpos, wrap_obj, wrap_xpos)):
            nisa.dma_copy(dst=slots[num], src=field)
        execute_ops(slots, ops)
        outputs = []
        for num in targets:
            out = nl.ndarray(shapes[num], dtypes[num], buffer=nl.shared_hbm)
            nisa.dma_copy(dst=out, src=slots[num])
            outputs.append(out)
        return tuple(outputs)

    return _conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions, cx.peak,
                        kernel, shapes[:6], (np.int32,) * 3 + (np.float32, np.int32, np.float32))
