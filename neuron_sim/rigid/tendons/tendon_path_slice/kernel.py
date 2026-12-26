# Copyright 2021 DeepMind Technologies Limited
# Adapted from https://github.com/google-deepmind/mujoco; upstream terms apply to the original portions.
# Upstream files: src/engine/engine_core_smooth.c (MuJoCo 4.1.0).
# Changes: bounded per-lane gather.
"""Read one tendon from explicit point-major path snapshots."""

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.contact.slots import contact_sensor_gather as _contact_sensor_gather
from neuron_sim.runtime import conv as _conv
from neuron_sim.types import Binding

BINDING = Binding('_tendon_path_slice', ('ten_wrapadr', 'ten_wrapnum', 'wrap_obj', 'wrap_xpos'),
                  ('valid', 'obj', 'xpos'))


def execute_ops(slots, ops):
    for op, dest, left, right in ops:
        if op == 'path_offsets':
            dst = _conv._view(slots, dest)
            nisa.iota(dst=dst, pattern=[[0, dst.shape[1]], [1, dst.shape[2]]])
        elif op in ('path_valid', 'path_index'):
            dst = _conv._view(slots, dest)
            scalar = _conv._view(slots, right).broadcast(2, dst.shape[2])
            nisa.tensor_tensor(dst=dst, data1=_conv._view(slots, left), data2=scalar,
                               op=nl.less if op == 'path_valid' else nl.add, engine=nisa.vector_engine)
        else:
            _contact_sensor_gather.execute_ops(slots, ((op, dest, left, right),))


def emit(cx, ten_wrapadr, ten_wrapnum, wrap_obj, wrap_xpos, tendon):
    """Return owned prefix-valid, object and xyz tiles. Invalid rows are zero."""
    start = ten_wrapadr.rows(tendon, 1)
    count = ten_wrapnum.rows(tendon, 1)
    points = wrap_obj.shape[0]
    valid = cx.temp(points, 1, nl.int32)
    index = cx.temp(points, 1, nl.int32)
    offsets = cx.temp(points, 1, nl.int32)
    cx.ops.append(('path_offsets', offsets.ref(), None, None))
    cx.ops.append(('path_valid', valid.ref(), offsets.ref(), count.ref()))
    cx.ops.append(('path_index', index.ref(), offsets.ref(), start.ref()))
    cx.instructions['GpSimd'] += 1
    cx.instructions['Vector'] += 2
    cx.release(offsets)
    obj, xpos = _contact_sensor_gather.emit(cx, valid, index, wrap_obj, wrap_xpos)
    cx.release(index)
    return valid, obj, xpos


def build(model, G=1, *, tendon=0):
    """Specialize the tendon number; all four snapshot tables are runtime ports."""
    cx = _conv.Context(G)
    tendons, points = len(model.tendon_type), 2 * len(model.wrap_type)
    fields = (cx.temp(tendons, 1, nl.int32), cx.temp(tendons, 1, nl.int32),
              cx.temp(points, 1, nl.int32), cx.temp(points, 3))
    targets = tuple(tile.slot for tile in emit(cx, *fields, tendon))
    shapes, dtypes, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    cx.instructions['DMA'] += len(fields) + len(targets)

    @nki.jit
    def kernel(ten_wrapadr, ten_wrapnum, wrap_obj, wrap_xpos):
        slots = [nl.ndarray(shape, dtypes[num], buffer=nl.sbuf) for num, shape in enumerate(shapes)]
        for num, field in enumerate((ten_wrapadr, ten_wrapnum, wrap_obj, wrap_xpos)):
            nisa.dma_copy(dst=slots[num], src=field)
        execute_ops(slots, ops)
        result = []
        for num in targets:
            out = nl.ndarray(shapes[num], dtypes[num], buffer=nl.shared_hbm)
            nisa.dma_copy(dst=out, src=slots[num])
            result.append(out)
        return tuple(result)

    return _conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions, cx.peak,
                        kernel, shapes[:4], (np.int32, np.int32, np.int32, np.float32))
