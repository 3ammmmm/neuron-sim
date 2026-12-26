# Copyright 2021 DeepMind Technologies Limited
# Adapted from https://github.com/google-deepmind/mujoco; upstream terms apply to the original portions.
# Changes: pack runtime segments in SBUF.
"""Pack each environment's current tendon segments into its own path table."""

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.ops.operator import Operator
from neuron_sim.runtime import conv as _conv
from neuron_sim.rigid.tendons import tendon_path_store as _tendon_path_store
from neuron_sim.types import Binding

OPERATOR = Operator(
    name="tendon_path_batch_write",
    summary="Pack each environment's current tendon segments into its own path table.",
    reference=(),
    kernel=("build", "BINDING", "emit"),
    static=(),
    host=(),
    device_entry=None,
    status="chip",
    internal=True,
)

BINDING = Binding('_tendon_path_batch_write', ('ten_wrapnum', 'path_obj', 'path_xpos', 'wrap_obj', 'wrap_xpos'),
                  ('ten_wrapadr', 'ten_wrapnum', 'wrap_obj', 'wrap_xpos'))


def emit(cx, ten_wrapnum, path_obj, path_xpos, wrap_obj, wrap_xpos):
    """Return new offsets, borrowed counts and the two updated caller-owned tables."""
    tendons = ten_wrapnum.shape[0]
    ten_wrapadr = cx.temp(tendons, 1, nl.int32)
    if tendons:
        first = ten_wrapadr.rows(0, 1)
        cx.issue('fill', first, first, 0)
    for tendon in range(1, tendons):
        cx.issue('add', ten_wrapadr.rows(tendon, 1), ten_wrapadr.rows(tendon - 1, 1), ten_wrapnum.rows(tendon - 1, 1))
    _tendon_path_store.emit(cx, ten_wrapadr, ten_wrapnum, path_obj, path_xpos, wrap_obj, wrap_xpos)
    return ten_wrapadr, ten_wrapnum, wrap_obj, wrap_xpos


def build(model, G=1, *, capacity=None):
    """Specialize dimensions only; all counts and path values are runtime inputs."""
    return model.cache((__name__, G, capacity), lambda: _build(model, G, capacity))


def _build(model, G, capacity):
    cx = _conv.Context(G)
    tendons, points = len(model.tendon_type), 2 * len(model.wrap_type)
    rows = tendons * (points if capacity is None else capacity)
    fields = (cx.temp(tendons, 1, nl.int32), cx.temp(rows, 1, nl.int32), cx.temp(rows, 3),
              cx.temp(points, 1, nl.int32), cx.temp(points, 3))
    targets = tuple(tile.slot for tile in emit(cx, *fields))
    shapes, dtypes, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    cx.instructions['DMA'] += len(fields) + len(targets)

    @nki.jit
    def kernel(ten_wrapnum, path_obj, path_xpos, wrap_obj, wrap_xpos):
        slots = [nl.ndarray(shape, dtypes[index], buffer=nl.sbuf) for index, shape in enumerate(shapes)]
        for index, field in enumerate((ten_wrapnum, path_obj, path_xpos, wrap_obj, wrap_xpos)):
            nisa.dma_copy(dst=slots[index], src=field)
        _tendon_path_store.execute_ops(slots, ops)
        outputs = []
        for index in targets:
            out = nl.ndarray(shapes[index], dtypes[index], buffer=nl.shared_hbm)
            nisa.dma_copy(dst=out, src=slots[index])
            outputs.append(out)
        return tuple(outputs)

    return _conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions, cx.peak,
                        kernel, shapes[:len(fields)], (np.int32, np.int32, np.float32, np.int32, np.float32))
