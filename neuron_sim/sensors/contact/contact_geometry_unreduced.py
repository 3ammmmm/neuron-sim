# Copyright 2021 DeepMind Technologies Limited
# Adapted from https://github.com/google-deepmind/mujoco; upstream terms apply to the original portions.
# Upstream files: src/engine/engine_sensor.c (MuJoCo 4.1.0).
# Changes: fixed-slot geometry dispatch; resident stable slot ordering.
"""Refresh only unreduced geometry CONTACT intervals in a caller's tile context."""

from types import SimpleNamespace

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.runtime.layout_contact import make_contact_layout
from neuron_sim.contact.core import contact_gather_geometry as _contact_gather_geometry
from neuron_sim.sensors.contact.contact_sensor_flip import kernel as _contact_sensor_flip
from neuron_sim.contact.slots import contact_sensor_gather as _contact_sensor_gather
from neuron_sim.runtime import conv as _conv
from neuron_sim.contact.slots.sensor_contact_match import kernel as _sensor_contact_match
from neuron_sim.sensors.contact import unreduced_contact_geom as writer
from neuron_sim.types import Binding, DisableBit, ObjType, SensorType
from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="contact_geometry_unreduced",
    summary="Refresh only the unreduced geometry contact sensor intervals in a caller's tile context.",
    reference=(),
    kernel=("build", "BINDING", "execute_ops", "emit", "sbuf_bytes"),
    static=(),
    host=(),
    device_entry=None,
    status="simulator",
    internal=False,
)

_CHANNELS = ((8, 'contact_dist', 1), (16, 'contact_pos', 3), (32, 'contact_frame', 9))
BINDING = Binding('contact_geometry_unreduced', ('sensordata', 'contact_cand', 'contact_geom',
                  'contact_dist', 'contact_pos', 'contact_frame'), ('sensordata',))


def _targets(model):
    if model.opt.disableflags & DisableBit.SENSOR:
        return []
    kinds = (ObjType.GEOM, ObjType.UNKNOWN)
    return [index for index, (spec, reduction, _) in enumerate(model.sensor_intprm)
            if model.sensor_type[index] == SensorType.CONTACT and reduction == 0 and spec and not spec & ~56
            and model.sensor_objtype[index] in kinds and model.sensor_reftype[index] in kinds]


def _rank_table(cx, model, layout):
    def visit(pair):
        geoms = layout.pair_geom[pair]
        bodies = sorted(model.geom_bodyid[geoms])
        pair_id = layout.pair_id[pair]
        if model.opt.disableflags & DisableBit.MIDPHASE:
            geoms = sorted(geoms)
        return (*bodies, pair_id < 0, pair_id, *geoms)

    ranks = {pair: rank for rank, pair in enumerate(sorted(range(layout.npair), key=visit))}
    table = cx.temp(layout.ncand, 1)
    for entries in layout.candidates.values():
        for pair, start, width in entries:
            run = table.rows(start, width)
            cx.issue('fill', run, run, int(ranks[pair]))
    return table


def _order(cx, model, layout, valid, candidate):
    """Invert each slot's stable rank (number of earlier keys) to obtain ordered source indices."""
    count = candidate.shape[0]
    table = _rank_table(cx, model, layout)
    keys, = _contact_sensor_gather.emit(cx, valid, candidate, table)
    cx.release(table)
    row = _sensor_contact_match._slot_row(cx, keys)
    cx.release(keys)
    ordinal = cx.temp(count, 1, nl.int32)
    index = cx.temp(count, 1, nl.int32)
    cx.issue('fill', index, index, 0)
    for slot in range(count):
        part = ordinal.rows(slot, 1)
        cx.issue('fill', part, part, slot)
    mask = cx.temp(1, count)
    place = cx.temp(count, 1)
    rank = cx.temp(1, 1)
    for slot in range(count):
        pivot = row.cols(slot)
        for start, length, op in ((0, slot, 'preceding_equal'), (slot, count - slot, 'preceding')):
            if length:
                cx.ops.append((op, mask.cols(start, length).ref(), row.cols(start, length).ref(), pivot.ref()))
                cx.instructions['Vector'] += 1
        cx.issue('sum_cols', rank, mask)
        cx.ops.append(('rank_matches', place.ref(), rank.ref(), ordinal.ref()))
        cx.ops.append(('place_slot', index.ref(), ordinal.rows(slot, 1).ref(), place.ref()))
        cx.instructions['Vector'] += 2
    for tile in (rank, place, mask, ordinal, row):
        cx.release(tile)
    return index


def execute_ops(slots, ops, lower=_conv.execute_ops):
    for op, dst, left, right in ops:
        if op in ('preceding', 'preceding_equal'):
            source = _conv._view(slots, left)
            pivot = _conv._view(slots, right).broadcast(3, source.shape[3])
            nisa.tensor_tensor(dst=_conv._view(slots, dst), data1=source, data2=pivot,
                               op=nl.less if op == 'preceding' else nl.less_equal, engine=nisa.vector_engine)
        elif op == 'flip_column':
            slot, offset, pattern = left
            nisa.tensor_copy(dst=_conv._view(slots, dst), src=slots[slot].ap(pattern=pattern, offset=offset),
                             engine=nisa.vector_engine)
        elif op in ('rank_matches', 'place_slot'):
            _contact_gather_geometry.execute_ops(slots, ((op, dst, left, right),))
        elif op in ('contact_row', 'contact_xor', 'contact_eq_zero'):
            _sensor_contact_match.execute_ops(slots, ((op, dst, left, right),), lower)
        else:
            writer.execute_ops(slots, ((op, dst, left, right),), lower)


def emit(cx, model):
    """Borrow this frame's contact fields; update only supported resident sensordata intervals."""
    ids = _targets(model)
    if not ids:
        return
    layout = make_contact_layout(model)
    count = layout.ncon_max
    if not count:
        for sensor in ids:
            target = cx.fields['sensordata'].rows(int(model.sensor_adr[sensor]), int(model.sensor_dim[sensor]))
            cx.issue('fill', target, target, 0)
        return
    criteria = SimpleNamespace(**{name: getattr(model, name)[ids] for name in
                                  ('sensor_objtype', 'sensor_objid', 'sensor_reftype', 'sensor_refid')})
    candidate = cx.fields['contact_cand']
    valid = cx.binary('ge', candidate, 0)
    index = _order(cx, model, layout, valid, candidate)
    all_slots = cx.temp(count, 1)
    cx.issue('fill', all_slots, all_slots, 1)
    specs = model.sensor_intprm[ids, 0]
    channels = [name for bit, name, _ in _CHANNELS if any(specs & bit)]
    active, geom, *values = _contact_sensor_gather.emit(cx, all_slots, index, valid, cx.fields['contact_geom'],
                                                       *(cx.fields[name] for name in channels))
    for tile in (valid, index, all_slots):
        cx.release(tile)
    fields = dict(zip(channels, values, strict=True))
    source = model.arrays.get('geom_source')
    matched = _sensor_contact_match.emit(cx, criteria, geom, active, geom_source=source)
    cx.release(active)
    flip = (_contact_sensor_flip.emit(cx, criteria, geom, matched, geom_source=source)
            if 'contact_frame' in fields else None)
    cx.release(geom)
    for row, sensor in enumerate(ids):
        spec, _, capacity = map(int, model.sensor_intprm[sensor])
        column = None
        if spec & 32:
            column = cx.temp(count, 1)
            pitch = len(ids) * count
            pattern = ((cx.G * pitch, 128), (pitch, cx.G), (1, count), (1, 1))
            cx.ops.append(('flip_column', column.ref(), (flip.slot, row * count, pattern), None))
            cx.instructions['Vector'] += 1
        source, live = writer.emit(cx, int(model.sensor_adr[sensor]), capacity, matched.rows(row, 1),
                                   dist=fields.get('contact_dist') if spec & 8 else None,
                                   pos=fields.get('contact_pos') if spec & 16 else None,
                                   frame=fields.get('contact_frame') if spec & 32 else None, flip=column)
        cx.release(source)
        cx.release(live)
        if column is not None:
            cx.release(column)
    if flip is not None:
        cx.release(flip)
    for tile in (*values, matched):
        cx.release(tile)


def _build(model, group):
    cx = _conv.Context(group)
    ids = _targets(model)
    target = 'sensordata' if model.nsensordata else 'time'
    cx.fields[target] = cx.temp(max(1, model.nsensordata), 1)
    if ids and (count := make_contact_layout(model).ncon_max):
        cx.fields['contact_cand'] = cx.temp(count, 1, nl.int32)
        cx.fields['contact_geom'] = cx.temp(count, 2, nl.int32)
        for bit, name, width in _CHANNELS:
            if any(model.sensor_intprm[ids, 0] & bit):
                cx.fields[name] = cx.temp(count, width)
    names = tuple(cx.fields)
    emit(cx, model)
    shapes, dtypes, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)

    @nki.jit
    def kernel(first, second=None, third=None, fourth=None, fifth=None, sixth=None):
        inputs = (first, second, third, fourth, fifth, sixth)
        slots = [nl.ndarray(shape, dtypes[num], buffer=nl.sbuf) for num, shape in enumerate(shapes)]
        for num in range(len(names)):
            nisa.dma_copy(dst=slots[num], src=inputs[num])
        execute_ops(slots, ops)
        result = nl.ndarray(shapes[0], nl.float32, buffer=nl.shared_hbm)
        nisa.dma_copy(dst=result, src=slots[0])
        return result

    cx.instructions['DMA'] += len(names) + 1
    types = tuple(np.int32 if name in ('contact_cand', 'contact_geom') else np.float32 for name in names)
    return _conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, group, cx.instructions, cx.peak,
                        kernel, shapes[:len(names)], types, input_names=names, output_names=(target,))


def build(m, G=1):
    return m.cache((__name__, G), lambda: _build(m, G))


def sbuf_bytes(m, G=1):
    return build(m, G).sbuf_peak
