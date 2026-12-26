# Copyright 2021 DeepMind Technologies Limited
# Adapted from https://github.com/google-deepmind/mujoco; upstream terms apply to the original portions.
# Upstream files: src/engine/engine_core_smooth.c (MuJoCo 4.1.0).
# Changes: batched site/pulley records. static row copies into local SBUF tiles.
"""Local, unpadded site/pulley records for one compiled spatial tendon."""

import nki
import nki.isa as nisa
import nki.language as nl

from neuron_sim.ops.operator import Operator
from neuron_sim.runtime import conv as _conv
from neuron_sim.types import Binding, WrapType

OPERATOR = Operator(
    name="pulley_path_records",
    summary="Local, unpadded site and pulley records for one compiled spatial tendon.",
    reference=(),
    kernel=("build", "BINDING", "emit"),
    static=(),
    host=(),
    device_entry=None,
    status="chip",
    internal=True,
)

BINDING = Binding('_pulley_path_records', ('site_xpos',), ('path_obj', 'path_xpos'))


def emit(cx, model, site_xpos, tendon):
    """Return the object and position tiles in the selected tendon's wrap order."""
    start = int(model.tendon_adr[tendon])
    count = int(model.tendon_num[tendon])
    objects, positions = cx.temp(count, 1, nl.int32), cx.temp(count, 3)
    cx.issue('fill', objects, objects, -1)
    for row in range(count):
        kind = model.wrap_type[start + row]
        point = positions.rows(row, 1)
        if kind == WrapType.SITE:
            site = int(model.wrap_objid[start + row])
            cx.issue('copy', point, site_xpos.rows(site, 1))
        elif kind == WrapType.PULLEY:
            tag = objects.rows(row, 1)
            cx.issue('fill', tag, tag, -2)
            cx.issue('fill', point, point, 0.)
        else:
            raise ValueError('pulley_path_records requires a site/pulley path')
    return objects, positions


def build(model, G=1, *, tendon=0):
    cx = _conv.Context(G)
    sites = cx.temp(model.nsite, 3)
    targets = tuple(tile.slot for tile in emit(cx, model, sites, tendon))
    shapes, dtypes, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    cx.instructions['DMA'] += 1 + len(targets)

    @nki.jit
    def kernel(site_xpos):
        slots = [nl.ndarray(shape, dtypes[index], buffer=nl.sbuf) for index, shape in enumerate(shapes)]
        nisa.dma_copy(dst=slots[0], src=site_xpos)
        _conv.execute_ops(slots, ops)
        outputs = []
        for index in targets:
            out = nl.ndarray(shapes[index], dtypes[index], buffer=nl.shared_hbm)
            nisa.dma_copy(dst=out, src=slots[index])
            outputs.append(out)
        return tuple(outputs)

    return _conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions, cx.peak,
                        kernel, shapes[:1])
