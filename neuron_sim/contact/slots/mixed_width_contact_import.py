"""Import this frame's packed contacts into one resident uncapped condim group."""

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.runtime.layout_contact import make_contact_layout
from neuron_sim.runtime import conv as _conv
from neuron_sim.contact.slots import mixed_width_group_map as _mixed_width_group_map, scatter_contact_record as _scatter_contact_record
from neuron_sim.types import Binding
from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="mixed_width_contact_import",
    summary="Import this frame's packed contacts into one resident uncapped contact dimension group.",
    reference=(),
    kernel=("build", "FIELDS", "PACKED", "SLOTS", "BINDING", "execute_ops", "emit"),
    static=(),
    host=(),
    device_entry=None,
    status="simulator",
    internal=True,
)

FIELDS = ('cand', 'geom', 'dist', 'pos', 'frame', 'friction', 'solref', 'solimp', 'includemargin',
          'dim', 'efc_address', 'solreffriction')
PACKED = ('points', 'geom', 'dim', 'active', 'friction', 'solref', 'solimp', 'includemargin',
          'efc_address', 'solreffriction')
SLOTS = tuple('contact_' + name for name in FIELDS)
BINDING = Binding('mixed_width_contact_import', ('candidate_points', 'cand_active',
                  *('packed_' + name for name in PACKED), *SLOTS), ('ncon', *SLOTS))


def execute_ops(tiles, ops, lower=_conv.execute_ops):
    def lower_map(tiles, ops):
        _mixed_width_group_map.execute_ops(tiles, ops, lower)

    _scatter_contact_record.execute_ops(tiles, ops, lower_map)


def emit(cx, layout, dim, candidates, candidate_active, records, target):
    """Borrow candidate/packed tiles, update target field tiles in place, return owned ncon.

    points columns are pos, dist, frame. Packed dim is [R,1], addresses [1,R].
    solreffriction is only updated when present in records. Other groups retain
    their entire records, including addresses in the caller's row numbering.
    """
    points, geom = records['points'], records['geom']
    forward, inverse = _mixed_width_group_map.emit(cx, layout, dim, candidates, candidate_active, points,
                                                  geom, records['dim'], records['active'])
    group = sorted(candidate for key, entries in layout.candidates.items() if key[2] == dim
                   for _, start, width in entries for candidate in range(start, start + width))
    size = len(group)
    if size:
        first = next(slot for slot, value in enumerate(layout.contact_dim) if value == dim)
        views = {name: (tile.cols(first, size) if name in ('cand', 'dim', 'efc_address') else tile.rows(first, size))
                 for name, tile in target.items()}
        if first and points.shape[0]:
            retained = cx.temp(*forward.shape, nl.int32)
            relative = cx.temp(*forward.shape, nl.int32)
            cx.issue('ge', retained, forward, 0)
            cx.issue('offset', relative, forward, -first)
            cx.issue('copy_if', forward, relative, retained)
            cx.release(relative)
            cx.release(retained)
        ids = cx.temp(1, size, nl.int32)
        for local, candidate in enumerate(group):
            cell = ids.cols(local)
            cx.issue('fill', cell, cell, candidate)
        capacity = points.shape[0]
        dims = cx.temp(1, capacity, nl.int32)
        for row in range(capacity):
            cx.issue('copy', dims.cols(row), records['dim'].rows(row, 1))
        count, *values = _scatter_contact_record.emit(
            cx, inverse.cols(first, size), forward, ids, views['geom'], views['friction'], views['solref'],
            views['solimp'], geom, points.cols(3), points.cols(0, 3), points.cols(4, 9), records['friction'],
            records['solref'], records['solimp'], records['includemargin'], dims, records['efc_address'],
            layout.contact_dim[first:first + size])
        cx.release(ids)
        cx.release(dims)
        for name, value in zip(FIELDS[:-1], values, strict=True):
            cx.issue('copy', views[name], value)
            cx.release(value)
        if 'solreffriction' in records and capacity:
            ordinal = cx.temp(size, 1, nl.int32)
            mask = cx.temp(size, 1, nl.uint32)
            for local in range(size):
                cell = ordinal.rows(local, 1)
                cx.issue('fill', cell, cell, local)
            for row in range(capacity):
                cx.ops.append(('friction_match', mask.ref(), ordinal.ref(), forward.cols(row).ref()))
                cx.ops.append(('friction_write', views['solreffriction'].ref(),
                               records['solreffriction'].rows(row, 1).ref(), mask.ref()))
                cx.instructions['Vector'] += 2
            cx.release(mask)
            cx.release(ordinal)
    else:
        count = cx.temp(1, 1, nl.int32)
        cx.issue('fill', count, count, 0)
    cx.release(forward)
    cx.release(inverse)
    if layout.ncon_max > size:
        active = cx.temp(1, layout.ncon_max, nl.int32)
        cx.issue('ge', active, target['cand'], 0)
        cx.issue('sum_cols', count, active)
        cx.release(active)
    return count


def _build(layout, dim, groups, capacity):
    cx = _conv.Context(groups)

    def field(name, rows, width):
        dtype = nl.int32 if name in ('geom', 'active', 'dim', 'efc_address', 'cand') else nl.float32
        return cx.temp(rows, width, dtype)

    candidates = field('points', layout.ncand, 13)
    active = field('active', layout.ncand, 1)
    physical = max(1, capacity)
    packed = {name: field(name, 1, physical) if name == 'efc_address' else field(name, physical, width)
              for name, width in zip(PACKED, (13, 2, 1, 1, 5, 2, 5, 1, 1, 2), strict=True)}
    target = {name: field(name, 1, layout.ncon_max) if name in ('cand', 'dim', 'efc_address')
              else field(name, layout.ncon_max, width)
              for name, width in zip(FIELDS, (1, 2, 1, 3, 9, 5, 2, 5, 1, 1, 1, 2), strict=True)}
    inputs = (candidates, active, *packed.values(), *target.values())
    records = {name: tile.cols(0, capacity) if name == 'efc_address' else tile.rows(0, capacity)
               for name, tile in packed.items()}
    count = emit(cx, layout, dim, candidates, active, records, target)
    outputs = (count.slot, *(tile.slot for tile in target.values()))
    shapes, types, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)

    @nki.jit
    def kernel(candidate_points, candidate_active, points, geom, dim, active, friction, solref, solimp, margin,
               address, ref_friction, slot_cand, slot_geom, slot_dist, slot_pos, slot_frame, slot_friction,
               slot_ref, slot_imp, slot_margin, slot_dim, slot_address, slot_ref_friction):
        args = (candidate_points, candidate_active, points, geom, dim, active, friction, solref, solimp, margin,
                address, ref_friction, slot_cand, slot_geom, slot_dist, slot_pos, slot_frame, slot_friction,
                slot_ref, slot_imp, slot_margin, slot_dim, slot_address, slot_ref_friction)
        tiles = [nl.ndarray(shape, types[index], buffer=nl.sbuf) if all(shape) else None
                 for index, shape in enumerate(shapes)]
        for index, source in enumerate(args):
            nisa.dma_copy(dst=tiles[index], src=source)
        execute_ops(tiles, ops)
        result = []
        for index in outputs:
            dest = nl.ndarray(shapes[index], types[index], buffer=nl.shared_hbm)
            nisa.dma_copy(dst=dest, src=tiles[index])
            result.append(dest)
        return tuple(result)

    cx.instructions['DMA'] += len(inputs) + len(outputs)
    return _conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, groups, cx.instructions, cx.peak,
                        kernel, shapes[:len(inputs)], tuple(np.dtype(types[tile.slot]) for tile in inputs))


def build(m, G=1, dim=3, nrecord=None):
    """Build a private packed-input leaf; capacity includes masked padding rows."""
    layout = make_contact_layout(m)
    capacity = layout.ncand if nrecord is None else nrecord
    if capacity < 0:
        raise ValueError('packed capacity cannot be negative')
    return m.cache((__name__, G, dim, capacity), lambda: _build(layout, dim, G, capacity))
