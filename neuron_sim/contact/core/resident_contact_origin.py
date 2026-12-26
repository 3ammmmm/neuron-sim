"""Decode the inverse destination map produced by contact assembly in SBUF."""

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.ops.operator import Operator
from neuron_sim.runtime.layout_contact import make_contact_layout
from neuron_sim.contact.core.contact_compact import kernel as compact
from neuron_sim.runtime import conv as _conv
from neuron_sim.types import Binding

OPERATOR = Operator(
    name="resident_contact_origin",
    summary="Decode the inverse destination map produced by contact assembly in SBUF.",
    reference=(),
    kernel=("build", "BINDING", "emit", "execute_ops"),
    static=(),
    host=(),
    device_entry=None,
    status="simulator",
    internal=False,
)

BINDING = Binding('resident_contact_origin', ('ncon', 'contact_cand'),
                  ('origin_geom', 'origin_pair', 'origin_local', 'origin_cand', 'origin_valid', 'origin_count'))
_FORWARD = ('cand_count', 'cand_target')


def _tables(layout):
    records = np.empty((layout.ncand, 5), np.int32)
    for entries in layout.candidates.values():
        for pair, start, width in entries:
            rows = records[start:start + width]
            rows[:, :2] = layout.pair_geom[pair]
            rows[:, 2] = pair
            rows[:, 3] = np.arange(width)
            dim = layout.pair_dim[pair]
            rows[:, 4] = np.arange(start, start + width) if dim in layout.uncapped_candidates else -dim
    keys = -layout.contact_dim.astype(np.int32)
    for dim, indices in layout.uncapped_candidates.items():
        keys[layout.contact_dim == dim] = indices
    return records, keys


def _require_equal(cx, valid, left, right):
    delta = cx.binary('sub', left, right)
    cx.issue('abs', delta, delta)
    cx.issue('lt', delta, delta, 1)
    cx.issue('mul', valid, valid, delta)
    cx.release(delta)


def _forward(cx, fields, layout, safe, valid):
    size = layout.ncon_max
    for name, values in zip(_FORWARD, (np.ones(size, np.int32), np.arange(size, dtype=np.int32)), strict=True):
        source = fields[name]
        if source.shape != (layout.ncand, 1) or cx.dtypes[source.slot] != nl.int32:
            raise ValueError(f'expected one int32 {name} per candidate record')
        if source.shape != cx.shapes[source.slot][2:]:
            whole = cx.temp(layout.ncand, 1, nl.int32)
            cx.issue('copy', whole, source)
            actual = compact._gather(cx, whole, safe)
            cx.release(whole)
        else:
            actual = compact._gather(cx, source, safe)
        expected = compact._constant(cx, values)
        _require_equal(cx, valid, actual, expected)
        cx.release(expected)
        cx.release(actual)


def _unique(cx, layout, codes, valid):
    for dim in np.unique(layout.contact_dim):
        if dim in layout.uncapped_candidates:
            continue
        slots = np.flatnonzero(layout.contact_dim == dim)
        if len(slots) < 2:
            continue
        group = codes.rows(int(slots[0]), len(slots))
        matches = cx.temp(len(slots), 1)
        count = cx.temp(1, 1)
        for slot in slots:
            compact._vector(cx, 'equal_rows', matches, group, codes.rows(int(slot), 1))
            compact._vector(cx, 'sum', count, matches)
            cx.issue('lt', count, count, 2)
            row = valid.rows(int(slot), 1)
            cx.issue('mul', row, row, count)
        cx.release(matches)
        cx.release(count)


def emit(cx, model, fields=None):
    """Borrow int32 fields. Slot s owns contact_cand[s]; ncon is not a prefix length.

    Optionally verify a forward map: each flat candidate has a 0/1 count
    and a destination (-1 if dropped). Pair-local records need not be dense.
    Lower this region with execute_ops. No caller-owned tile is released.
    """
    fields = cx.fields if fields is None else fields
    layout = make_contact_layout(model)
    size = layout.ncon_max
    count = fields['origin_count']
    if not size:
        cx.issue('fill', count, count, 0)
        return
    codes = fields['contact_cand']
    valid = fields['origin_valid']
    safe = fields['origin_cand']
    cx.issue('ge', valid, codes, 0)
    upper = cx.binary('lt', codes, layout.ncand)
    cx.issue('mul', valid, valid, upper)
    cx.release(upper)
    cx.issue('fill', safe, safe, 0)
    cx.issue('copy_if', safe, codes, valid)
    records, keys = _tables(layout)
    table = compact._constant(cx, records)
    selected = compact._gather(cx, table, safe)
    cx.release(table)
    expected = compact._constant(cx, keys)
    _require_equal(cx, valid, selected.cols(4), expected)
    cx.release(expected)
    if any(name in fields for name in _FORWARD):
        _forward(cx, fields, layout, safe, valid)
    else:
        _unique(cx, layout, codes, valid)
    total = cx.temp(1, 1)
    compact._vector(cx, 'sum', total, valid)
    allowed = cx.binary('greater', total, fields['ncon'])
    cx.issue('lt', allowed, allowed, 1)
    cx.issue('le', count, fields['ncon'], size)
    cx.issue('mul', allowed, allowed, count)
    cx.issue('mul_rows', valid, valid, allowed)
    cx.issue('mul', count, total, allowed)
    cx.release(allowed)
    cx.release(total)
    geom = fields['origin_geom']
    for dst, source in ((geom.cols(0), selected.cols(0)), (geom.cols(1), selected.cols(1)),
                        (fields['origin_pair'], selected.cols(2)), (fields['origin_local'], selected.cols(3)),
                        (safe, codes)):
        cx.issue('fill', dst, dst, -1)
        cx.issue('copy_if', dst, source, valid)
    cx.release(selected)


def execute_ops(slots, ops):
    compact._stream_ops(slots, ops, (), ())


def _build(model, group, forward):
    layout = make_contact_layout(model)
    size = layout.ncon_max
    reads = BINDING.reads + (_FORWARD if forward else ()) if size else ('ncon',)
    writes = BINDING.writes if size else ('origin_count',)
    cx = _conv.Context(group)
    for name in (*reads, *writes):
        rows = layout.ncand if name in _FORWARD else (1 if name in ('ncon', 'origin_count') else size)
        cx.fields[name] = cx.temp(rows, 2 if name == 'origin_geom' else 1, nl.int32)
    emit(cx, model)
    shapes, types, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    results = tuple(cx.fields[name].slot for name in writes)
    inputs = len(reads)
    cx.instructions['DMA'] += inputs + len(results)

    @nki.jit
    def kernel(ncon, contact_cand=None, cand_count=None, cand_target=None):
        args = (ncon, contact_cand, cand_count, cand_target)
        slots = [nl.ndarray(shapes[index], types[index], buffer=nl.sbuf) for index in range(len(shapes))]
        for index in range(inputs):
            nisa.dma_copy(dst=slots[index], src=args[index])
        execute_ops(slots, ops)
        outputs = []
        for index in results:
            output = nl.ndarray(shapes[index], types[index], buffer=nl.shared_hbm)
            nisa.dma_copy(dst=output, src=slots[index])
            outputs.append(output)
        return tuple(outputs)

    return _conv.Kernel(BINDING.segment, reads, writes, group, cx.instructions, cx.peak, kernel,
                        shapes[:inputs], (np.int32,) * inputs)


def build(m, G=1, *, forward=False):
    return m.cache((__name__, G, forward), lambda: _build(m, G, forward))
