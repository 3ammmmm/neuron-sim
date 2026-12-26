"""Private fused height-field/sphere candidate table, in pair and prism order."""

import nki
import nki.isa as nisa
import nki.language as nl

from neuron_sim.runtime.layout_contact import make_contact_layout
from neuron_sim.runtime import conv as _conv
from neuron_sim.contact.hfield import hfield_interval_store as _hfield_interval_store
from neuron_sim.contact.hfield.hfield_sphere_pair import kernel as _hfield_sphere_pair
from neuron_sim.contact.convex_ccd.narrowphase_sphere_convex.kernel import execute_ops
from neuron_sim.contact.hfield.hfield_sphere_slot_ranges import hfield_sphere_slot_ranges
from neuron_sim.contact.core.mesh import make_convex
from neuron_sim.ops.operator import Operator
from neuron_sim.types import Binding

OPERATOR = Operator(
    name="hfield_sphere_mixed_ranges",
    summary="Fused height-field and sphere candidate table in pair and prism order.",
    reference=(),
    kernel=("build", "BINDING", "emit"),
    static=(),
    host=(),
    device_entry=None,
    status="simulator",
    internal=True,
)

BINDING = Binding('_hfield_sphere_mixed_ranges', ('geom_xpos', 'geom_xmat'),
                  ('valid', 'cand_dist', 'cand_pos', 'cand_frame'))


def emit(cx, model, geom_xpos, geom_xmat):
    layout = make_contact_layout(model)
    if tuple(family.name for family in layout.families) != ('hfield_sphere',):
        raise ValueError('expected a height-field/sphere-only candidate table')
    hfields = make_convex(model).hfields
    assets = model.geom_dataid[layout.pair_geom[:, 0]]
    ranges, capacity = hfield_sphere_slot_ranges(hfields, assets)
    valid = cx.temp(capacity, 1)
    tables = tuple(cx.temp(capacity, width) for width in (1, 3, 9))
    for (ground, sphere), asset, slots in zip(layout.pair_geom, assets, ranges, strict=True):
        ground, sphere = int(ground), int(sphere)
        records = _hfield_sphere_pair.emit(cx, hfields[asset], geom_xpos.rows(ground, 1), geom_xmat.rows(ground, 1),
                                           geom_xpos.rows(sphere, 1), model.geom_size[sphere, 0])
        interval = slots.start, len(slots)
        mask = valid.rows(*interval)
        cx.issue('copy', mask, records.valid)
        _hfield_interval_store.emit(cx, *tables, interval, mask, records.dist, records.pos, records.frame)
        for tile in records:
            cx.release(tile)
    return valid, *tables


def build(model, G=1):
    cx = _conv.Context(G)
    poses = tuple(cx.temp(model.ngeom, width) for width in (3, 9))
    outputs = tuple(tile.slot for tile in emit(cx, model, *poses))
    shapes, dtypes, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    cx.instructions['DMA'] += len(poses) + len(outputs)

    @nki.jit
    def kernel(geom_xpos, geom_xmat):
        slots = [nl.ndarray(shapes[index], dtypes[index], buffer=nl.sbuf) for index in range(len(shapes))]
        nisa.dma_copy(dst=slots[0], src=geom_xpos)
        nisa.dma_copy(dst=slots[1], src=geom_xmat)
        execute_ops(slots, ops)
        result = []
        for index in outputs:
            field = nl.ndarray(shapes[index], dtypes[index], buffer=nl.shared_hbm)
            nisa.dma_copy(dst=field, src=slots[index])
            result.append(field)
        return tuple(result)

    return _conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions, cx.peak, kernel, shapes[:2])
