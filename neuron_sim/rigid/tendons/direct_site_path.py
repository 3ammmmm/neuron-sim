# Copyright 2021 DeepMind Technologies Limited
# Adapted from https://github.com/google-deepmind/mujoco; upstream terms apply to the original portions.
# Upstream files: src/engine/engine_core_smooth.c (MuJoCo 4.1.0).
# Changes: batched site-only paths. static site slices in SBUF.
"""Generate tendon-local direct path records from resident world-space sites."""

import nki
import nki.isa as nisa
import nki.language as nl

from neuron_sim.ops.operator import Operator
from neuron_sim.runtime import conv as _conv
from neuron_sim.types import Binding, WrapType

OPERATOR = Operator(
    name="direct_site_path",
    summary="Tendon-local direct path records from resident world-space sites.",
    reference=(),
    kernel=("build", "BINDING", "emit"),
    static=(),
    host=(),
    device_entry=None,
    status="chip",
    internal=True,
)

BINDING = Binding('_direct_site_path', ('site_xpos',), ('path_obj', 'path_xpos', 'ten_wrapnum'))


def emit(cx, model, site_xpos):
    """Borrow the current site tile; return owned (object, XYZ, count) tiles."""
    paths = []
    for start, size in zip(model.tendon_adr, model.tendon_num, strict=True):
        span = slice(start, start + size)
        paths.append(model.wrap_objid[span] if all(model.wrap_type[span] == WrapType.SITE) else ())
    capacity = max(map(len, paths), default=0)
    rows = len(paths) * capacity
    obj, xpos, count = cx.temp(rows, 1, nl.int32), cx.temp(rows, 3), cx.temp(len(paths), 1, nl.int32)
    if rows:
        cx.issue('fill', obj, obj, -1)
    for tendon, sites in enumerate(paths):
        prefix = tendon * capacity
        length = count.rows(tendon, 1)
        cx.issue('fill', length, length, len(sites))
        for offset, site, size in _conv._runs(sites):
            cx.issue('copy', xpos.rows(prefix + offset, size), site_xpos.rows(site, size))
        if len(sites) < capacity:
            unused = xpos.rows(prefix + len(sites), capacity - len(sites))
            cx.issue('fill', unused, unused, 0.)
    return obj, xpos, count


def build(model, G=1):
    return model.cache((__name__, G), lambda: _build(model, G))


def _build(model, group):
    cx = _conv.Context(group)
    sites = cx.temp(model.nsite, 3)
    records = emit(cx, model, sites)
    targets = tuple(tile.slot for tile in records if tile.shape[0])
    names = tuple(name for name, tile in zip(BINDING.writes, records, strict=True) if tile.shape[0])
    if not targets:
        marker = cx.temp(1, 1)
        cx.issue('fill', marker, marker, 0.)
        targets, names = (marker.slot,), ('_empty',)
    reads = BINDING.reads if records[0].shape[0] else ()
    shapes, dtypes, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    cx.instructions['DMA'] += len(reads) + len(targets)

    @nki.jit
    def kernel(site_xpos=None):
        slots = [nl.ndarray(shape, dtypes[index], buffer=nl.sbuf) if shape[2] else None
                 for index, shape in enumerate(shapes)]
        if reads:
            nisa.dma_copy(dst=slots[0], src=site_xpos)
        _conv.execute_ops(slots, ops)
        outputs = []
        for index in targets:
            out = nl.ndarray(shapes[index], dtypes[index], buffer=nl.shared_hbm)
            nisa.dma_copy(dst=out, src=slots[index])
            outputs.append(out)
        return tuple(outputs)

    return _conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, group, cx.instructions, cx.peak,
                        kernel, shapes[:len(reads)], input_names=reads, output_names=names)
