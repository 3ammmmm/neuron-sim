"""Store selected sphere–ellipsoid records in uncompacted candidate tiles."""

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.contact.core.contact_params import make_contact_params
from neuron_sim.ops.operator import Operator
from neuron_sim.runtime import conv as _conv
from neuron_sim.runtime.layout_contact import CONTACT_INACTIVE_DIST, make_contact_layout
from neuron_sim.types import Binding

OPERATOR = Operator(
    name="sphere_ellipsoid_record_store",
    summary="Write selected sphere against ellipsoid contact records into uncompacted candidate tiles.",
    reference=(),
    kernel=("build", "BINDING", "emit"),
    static=(),
    host=(),
    device_entry=None,
    status="chip",
    internal=True,
)

_FIELDS = ('pair_hit', 'cand_dist', 'cand_pos', 'cand_frame')
BINDING = Binding('sphere_ellipsoid_record_store', _FIELDS + (
    'record_present', 'record_valid', 'record_dist', 'record_pos', 'record_frame'), _FIELDS)


def emit(cx, family, includemargin, candidates, present, valid, dist, pos, frame):
    """Update borrowed candidate tiles in place; record rows are family-relative.

    present=0 preserves all fields, including hit. present=1 and valid=0
    revokes the old record even if its supplied geometry is nonzero.
    """
    count = family.pairs.stop - family.pairs.start
    hit, *geometry = candidates
    cx.issue('copy_if', hit.rows(family.pairs.start, count), valid, present)
    selected = cx.temp(count, 1)
    for target, source in zip(geometry, (dist, pos, frame), strict=True):
        destination = target.rows(family.slots.start, count)
        for col in range(source.shape[1]):
            if source is dist:
                for offset in range(count):
                    row = selected.rows(offset, 1)
                    inactive = max(CONTACT_INACTIVE_DIST, float(includemargin[family.slots.start + offset]))
                    cx.issue('fill', row, row, inactive)
            else:
                cx.issue('fill', selected, selected, 0.)
            cx.issue('copy_if', selected, source.cols(col), valid)
            cx.issue('copy_if', destination.cols(col), selected, present)
    cx.release(selected)


def _build(model, group):
    layout = make_contact_layout(model)
    family = next((entry for entry in layout.families if entry.name == 'sphere_ellipsoid'), None)
    if family is None:
        raise ValueError('record store requires a sphere–ellipsoid family')
    count = family.pairs.stop - family.pairs.start
    cx = _conv.Context(group)
    candidates = (cx.temp(layout.npair, 1, nl.int32), *(cx.temp(layout.ncand, width) for width in (1, 3, 9)))
    masks = tuple(cx.temp(count, 1, nl.int32) for _ in range(2))
    payload = tuple(cx.temp(count, width) for width in (1, 3, 9))
    inputs = (*candidates, *masks, *payload)
    emit(cx, family, make_contact_params(model).includemargin, candidates, *masks, *payload)
    shapes, dtypes, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)

    @nki.jit
    def kernel(hit, distance, position, axes, present, valid, dist, pos, frame):
        slots = [nl.ndarray(shape, dtypes[index], buffer=nl.sbuf) for index, shape in enumerate(shapes)]
        for index, source in enumerate((hit, distance, position, axes, present, valid, dist, pos, frame)):
            nisa.dma_copy(dst=slots[index], src=source)
        _conv.execute_ops(slots, ops)
        result = []
        for index in range(4):
            output = nl.ndarray(shapes[index], dtypes[index], buffer=nl.shared_hbm)
            nisa.dma_copy(dst=output, src=slots[index])
            result.append(output)
        return tuple(result)

    cx.instructions['DMA'] += len(inputs) + len(candidates)
    return _conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, group, cx.instructions, cx.peak,
                        kernel, shapes[:len(inputs)], dtypes[:len(inputs)])


def build(m, G=1):
    return m.cache((__name__, G), lambda: _build(m.cast(np.float32), G))
