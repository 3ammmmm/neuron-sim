# Copyright 2021 DeepMind Technologies Limited
# Adapted from https://github.com/google-deepmind/mujoco; upstream terms apply to the original portions.
# Upstream files: src/engine/engine_core_smooth.c (MuJoCo 4.1.0).
# Changes: batched tendon path writeback. fuse resident record generators and compaction.
"""Generate and pack the current pose's spatial tendon records without an HBM intermediate."""

from dataclasses import replace

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.ops.operator import Operator
from neuron_sim.runtime import conv as _conv
from neuron_sim.rigid.tendons import (
    direct_site_path as _direct_site_path,
    multiwrap_path as _multiwrap_path,
    pack_tendon_paths as _pack_tendon_paths,
    pulley_path_records as _pulley_path_records,
    tendon_path_store as _tendon_path_store,
    tendon_single_wrap_records as _tendon_single_wrap_records,
)
from neuron_sim.rigid.tendons.spool_path_records import kernel as _spool_path_records
from neuron_sim.rigid.tendons.tendon.static import path_slots, spool_indices
from neuron_sim.types import Binding, EnableBit, WrapType

OPERATOR = Operator(
    name="tendon_path_from_pose",
    summary="Generate and pack the spatial tendon path records of the current pose.",
    reference=(),
    kernel=("build", "BINDING", "emit"),
    static=(),
    host=(),
    device_entry=None,
    status="chip",
    internal=True,
)

BINDING = Binding('_tendon_path_from_pose', _spool_path_records.BINDING.reads, _pack_tendon_paths.BINDING.writes)


def _pieces(model):
    """Yield (start, stop, shared leading site, record capacity) in model order."""
    sites, pulleys, singles, chains, drums = path_slots(model)
    static = set(sites) | set(pulleys)
    guides = set(singles) | set(chains) | set(drums)
    for start, size in zip(model.tendon_adr, model.tendon_num, strict=True):
        stop = int(start + size)
        cursor = int(start)
        pieces = []
        while cursor < stop:
            if cursor + 1 in guides or cursor in guides:
                skip = int(cursor in guides)
                begin = cursor - skip
                end = begin + 2
                while model.wrap_type[end] != WrapType.SITE:
                    end += 1
                pieces.append((begin, end + 1, skip, 2 * (end - begin) - skip))
                cursor = end + 1
            elif cursor in static:
                begin = cursor
                cursor += 1
                while cursor < stop and cursor in static and cursor + 1 not in guides:
                    cursor += 1
                pieces.append((begin, cursor, 0, cursor - begin))
            else:
                cursor += 1
        yield pieces


def _span(model, tendon, start, end):
    """Present a site-bounded run as one tendon to the whole-tendon emitters."""
    arrays = dict(model.arrays, tendon_type=model.tendon_type[tendon:tendon + 1],
                  tendon_adr=np.array([start], np.int32), tendon_num=np.array([end - start], np.int32))
    return replace(model, arrays=arrays, sizes=dict(model.sizes, ntendon=1))


def _generate(cx, model, tendon, start, end, drums):
    if start + 1 in drums and end > start + 2:
        return _spool_path_records.emit(cx, model, drums[start + 1])
    span = _span(model, tendon, start, end)
    kinds = model.wrap_type[start:end]
    sites = cx.fields['site_xpos']
    if all(kind == WrapType.SITE for kind in kinds):
        obj, xyz, count = _direct_site_path.emit(cx, span, sites)
    elif WrapType.PULLEY in kinds:
        obj, xyz = _pulley_path_records.emit(cx, span, sites, 0)
        count = cx.temp(1, 1, nl.int32)
        cx.issue('fill', count, count, end - start)
    else:
        generator = _tendon_single_wrap_records if len(kinds) == 3 else _multiwrap_path
        obj, xyz, count = generator.emit(cx, span, sites, cx.fields['geom_xpos'], cx.fields['geom_xmat'])
    return count, obj, xyz


def emit(cx, model):
    """Borrow cx.fields pose tiles; return four owned public outputs in binding order."""
    if model.opt.enableflags & EnableBit.SLEEP:
        raise NotImplementedError('tendon: enableflags SLEEP')
    paths = list(_pieces(model))
    stride = max((sum(piece[3] for piece in path) for path in paths), default=0)
    drums = dict(zip(path_slots(model)[4], spool_indices(model), strict=True))
    rows = model.ntendon * stride
    counts, objects, positions = cx.temp(model.ntendon, 1, nl.int32), cx.temp(rows, 1, nl.int32), cx.temp(rows, 3)
    for tile in (counts, objects, positions):
        if tile.shape[0]:
            cx.issue('fill', tile, tile, 0)
    for tendon, path in enumerate(paths):
        total = counts.rows(tendon, 1)
        ids, coords = (tile.rows(tendon * stride, stride) for tile in (objects, positions))
        for index, (start, end, skip, capacity) in enumerate(path):
            count, obj, xyz = _generate(cx, model, tendon, start, end, drums)
            src, points = obj.rows(skip, capacity), xyz.rows(skip, capacity)
            if skip:
                cx.issue('offset', count, count, -1)
            if index:
                _tendon_path_store.emit(cx, total, count, src, points, ids, coords)
                cx.issue('add', total, total, count)
            else:
                cx.issue('copy', ids.rows(0, capacity), src)
                cx.issue('copy', coords.rows(0, capacity), points)
                cx.issue('copy', total, count)
            for tile in (count, obj, xyz):
                cx.release(tile)
    outputs = _pack_tendon_paths.emit(cx, counts, objects, positions, model.nwrap)
    cx.release(objects)
    cx.release(positions)
    return outputs


def build(model, G=1):
    return model.cache((__name__, G), lambda: _build(model, G))


def _build(model, group):
    cx = _conv.Context(group)
    sites, _, singles, chains, drums = path_slots(model)
    sizes = ((1, model.nq), (model.nsite, 3), (model.ngeom, 3), (model.ngeom, 9), (model.njnt, 3))
    geom = bool(len(singles) or len(chains) or len(drums))
    needed = (len(drums), len(sites), geom, geom, len(drums))
    for name, size, used in zip(BINDING.reads, sizes, needed, strict=True):
        if used:
            cx.fields[name] = cx.temp(*size)
    reads = tuple(cx.fields)
    outputs = emit(cx, model)
    names = BINDING.writes
    if not model.ntendon:
        marker = cx.temp(1, 1)
        cx.issue('fill', marker, marker, 0.)
        outputs, names = (marker,), ('_empty',)
    targets = tuple(tile.slot for tile in outputs)
    shapes, dtypes, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    cx.instructions['DMA'] += len(reads) + len(targets)

    @nki.jit
    def kernel(first=None, second=None, third=None, fourth=None, fifth=None):
        fields = (first, second, third, fourth, fifth)
        slots = [nl.ndarray(shape, dtypes[index], buffer=nl.sbuf) if shape[2] else None
                 for index, shape in enumerate(shapes)]
        for index in range(len(reads)):
            nisa.dma_copy(dst=slots[index], src=fields[index])
        _tendon_path_store.execute_ops(slots, ops)
        results = []
        for index in targets:
            out = nl.ndarray(shapes[index], dtypes[index], buffer=nl.shared_hbm)
            nisa.dma_copy(dst=out, src=slots[index])
            results.append(out)
        return tuple(results)

    return _conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, group, cx.instructions, cx.peak,
                        kernel, shapes[:len(reads)], input_names=reads, output_names=names)
