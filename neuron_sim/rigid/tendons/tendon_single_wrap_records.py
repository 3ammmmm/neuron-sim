# Copyright 2021 DeepMind Technologies Limited
# Adapted from https://github.com/google-deepmind/mujoco; upstream terms apply to the original portions.
# Upstream files: src/engine/engine_core_smooth.c (MuJoCo 4.1.0).
# Changes: batched path prefixes. resident record tiles.
"""Ordered, current-frame path prefixes for isolated site-guide-site tendons."""

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.ops.operator import Operator
from neuron_sim.runtime import conv as _conv
from neuron_sim.rigid.tendons.tendon_wrap import kernel as _tendon_wrap
from neuron_sim.rigid.tendons.tendon.static import geom_indices
from neuron_sim.types import Binding

OPERATOR = Operator(
    name="tendon_single_wrap_records",
    summary="Ordered path records for isolated site-guide-site tendons in the current frame.",
    reference=(),
    kernel=("build", "BINDING", "emit"),
    static=(),
    host=(),
    device_entry=None,
    status="chip",
    internal=True,
)

BINDING = Binding('_tendon_single_wrap_records', ('site_xpos', 'geom_xpos', 'geom_xmat'),
                  ('path_obj', 'path_xpos', 'ten_wrapnum'))


def emit(cx, model, site_xpos, geom_xpos, geom_xmat):
    """Borrow pose tiles; return owned (obj, xpos, count) tiles, four rows per tendon in the paths."""
    obj = cx.temp(4 * model.ntendon, 1, nl.int32)
    xpos = cx.temp(4 * model.ntendon, 3)
    count = cx.temp(model.ntendon, 1, nl.int32)
    for tile, value in ((obj, -1), (xpos, 0.), (count, 0)):
        cx.issue('fill', tile, tile, value)

    ids, starts, ends, geoms, sides, spheres = geom_indices(model)[:6]
    single = model.tendon_num[ids] == 3
    for sphere in (False, True):
        for has_side in (False, True):
            group = np.flatnonzero(single & (spheres == sphere) & ((sides >= 0) == has_side))
            if not len(group):
                continue
            inputs = [_conv.gather_static(cx, tile, indices[group]) for tile, indices in
                      ((site_xpos, starts), (site_xpos, ends), (geom_xpos, geoms), (geom_xmat, geoms))]
            side = _conv.gather_static(cx, site_xpos, sides[group]) if has_side else None
            arc, near, far = _tendon_wrap.emit(cx, *inputs, side, model.geom_size[geoms[group], 0], sphere)
            wrapped = cx.binary('ge', arc, 0.)
            constant = cx.temp(1, 1, nl.int32)
            for row, index in enumerate(group):
                tendon = int(ids[index])
                mask = wrapped.rows(row, 1)
                num = count.rows(tendon, 1)
                cx.issue('fill', num, num, 2)
                cx.issue('fill', constant, constant, 4)
                cx.issue('copy_if', num, constant, mask)
                cx.issue('fill', constant, constant, int(geoms[index]))
                for offset in (1, 2):
                    cx.issue('copy_if', obj.rows(4 * tendon + offset, 1), constant, mask)
                for offset, source in enumerate((inputs[0], inputs[1], far, inputs[1])):
                    cx.issue('copy', xpos.rows(4 * tendon + offset, 1), source.rows(row, 1))
                contact = xpos.rows(4 * tendon + 1, 1)
                for axis in range(3):
                    cx.issue('copy_if', contact.cols(axis), near.rows(row, 1).cols(axis), mask)
            for tile in (*inputs, side, arc, near, far, wrapped, constant):
                if tile is not None:
                    cx.release(tile)
    return obj, xpos, count


def build(model, G=1):
    cx = _conv.Context(G)
    fields = (cx.temp(model.nsite, 3), cx.temp(model.ngeom, 3), cx.temp(model.ngeom, 9))
    targets = tuple(tile.slot for tile in emit(cx, model, *fields))
    shapes, dtypes, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    cx.instructions['DMA'] += len(fields) + len(targets)

    @nki.jit
    def kernel(site_xpos, geom_xpos, geom_xmat):
        slots = [nl.ndarray(shape, dtypes[index], buffer=nl.sbuf) for index, shape in enumerate(shapes)]
        for index, field in enumerate((site_xpos, geom_xpos, geom_xmat)):
            nisa.dma_copy(dst=slots[index], src=field)
        _conv.execute_ops(slots, ops)
        outputs = []
        for index in targets:
            out = nl.ndarray(shapes[index], dtypes[index], buffer=nl.shared_hbm)
            nisa.dma_copy(dst=out, src=slots[index])
            outputs.append(out)
        return tuple(outputs)

    return _conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions, cx.peak,
                        kernel, shapes[:len(fields)])
