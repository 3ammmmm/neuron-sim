"""Stable solved-slot selection and signed world-force reductions in SBUF."""

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.runtime import flags
from neuron_sim.runtime.layout_constraint import make_constraint_layout
from neuron_sim.contact.core.contact_compact import kernel as compact
from neuron_sim.contact.slots import contact_sensor_gather as _contact_sensor_gather
from neuron_sim.runtime import conv as _conv
from neuron_sim.primitives.vector_math import kernel as _math
from neuron_sim.sensors.contact import first_contact_wrench as gate_first_contact_wrench
from neuron_sim.sensors.contact.sensor_contact import kernel as sensor
from neuron_sim.sensors.contact.contact_report.static import BINDING, query


def execute_ops(tiles, ops):
    for instruction in ops:
        if instruction[0] in ('constant', 'contact_gather', 'contact_offset', 'compact_add_int32'):
            compact._stream_ops(tiles, (instruction,), (), ())
        else:
            sensor.execute_ops(tiles, (instruction,))


def _world_force(cx, model, fields):
    starts = make_constraint_layout(model).contact_efc_address
    if 'efc_force' not in fields:
        return sensor._filled(cx, len(starts), 3)
    offset = compact._constant(cx, starts)
    active = compact._gather(cx, fields['efc_active'], offset)
    address = cx.temp(len(starts), 1, nl.int32)
    cx.issue('fill', address, address, -1)
    cx.issue('copy_if', address, offset, active)
    cx.release(offset)
    local = gate_first_contact_wrench.emit(
        cx, model.opt.cone, fields['contact_cand'], fields['contact_geom'], fields['contact_dim'], address,
        fields['contact_friction'], fields['efc_force'])
    pull = cx.select(active, fields['contact_adhesion'], 0.)
    cx.issue('sub', local.cols(0), local.cols(0), pull)
    _math._release(cx, active, address, pull)
    world = _math.emit_mat_t_vec(cx, fields['contact_frame'], local.cols(0, 3))
    cx.release(local)
    return world


def _totals(cx, ids, geom, force, dest):
    for column, target in enumerate(ids):
        first = sensor._equal(cx, geom.cols(0), target)
        sign = sensor._equal(cx, geom.cols(1), target)
        cx.issue('sub', sign, sign, first)
        cx.release(first)
        for axis in range(3):
            term = cx.binary('mul', sign, force.cols(axis))
            sensor._op(cx, 'slot_sum', dest.rows(column, 1).cols(axis), term)
            cx.release(term)
        cx.release(sign)


def emit(cx, model, fields, ids, limit):
    """Borrow a single frame; return owned, nonempty query ports in binding order."""
    total, count, dropped, upstream = (cx.temp(1, 1, nl.int32) for _ in range(4))
    result = [total, count, dropped, upstream]
    cx.issue('copy', upstream, fields['overflow_count'].cols(flags.counter_index('contact_overflow')))
    if 'contact_cand' in fields:
        mask = cx.binary('ge', fields['contact_cand'], 0)
        for side in range(2):
            valid = cx.binary('ge', fields['contact_geom'].cols(side), 0)
            cx.issue('mul', mask, mask, valid)
            cx.release(valid)
        sensor._op(cx, 'slot_sum', total, mask)
    else:
        cx.issue('fill', total, total, 0)
    cx.issue('fill', count, count, limit)
    fits = cx.binary('le', total, limit)
    cx.issue('copy_if', count, total, fits)
    cx.release(fits)
    cx.issue('sub', dropped, total, count)
    if limit:
        ordinal = compact._constant(cx, np.arange(1, mask.shape[0] + 1, dtype=np.float32))
        slot = cx.temp(limit, 1, nl.int32)
        key = cx.select(mask, fields['contact_dist'], 0.) if limit < mask.shape[0] else None
        for rank, selected in enumerate(sensor._choices(cx, mask, key, limit)):
            cx.issue('mul', selected, selected, ordinal)
            sensor._op(cx, 'slot_sum', slot.rows(rank, 1), selected)
        if key is not None:
            cx.release(key)
        cx.issue('offset', slot, slot, -1)
        _math._release(cx, ordinal, mask)
        world = _world_force(cx, model, fields)
        valid = cx.binary('ge', slot, 0)
        geom, pos, normal, force = _contact_sensor_gather.emit(
            cx, valid, slot, fields['contact_geom'], fields['contact_pos'], fields['contact_frame'].cols(0, 3), world)
        _math._release(cx, valid, world)
        absent = cx.binary('lt', slot, 0)
        for side in range(2):
            cx.issue('copy_if', geom.cols(side), slot, absent)
        cx.release(absent)
        result.extend((slot, geom, pos, normal, force))
    elif 'contact_cand' in fields:
        cx.release(mask)
    if ids:
        net = cx.temp(len(ids), 3)
        if limit:
            _totals(cx, ids, geom, force, net)
        else:
            cx.issue('fill', net, net, 0.)
        result.append(net)
    return result


def _build(model, group, ids, limit):
    layout = make_constraint_layout(model)
    slots, rows = len(layout.contact_efc_address), layout.nefc_max
    cx = _conv.Context(group)
    inputs = [cx.temp(1, getattr(model, 'noverflow', max(1, flags.counter_count())), nl.int32)]
    if slots:
        inputs.extend((cx.temp(slots, 1, nl.int32), cx.temp(slots, 2, nl.int32)))
    if limit:
        inputs.extend((cx.temp(slots, 3), cx.temp(slots, 9), cx.temp(slots, 1)))
        if any(layout.contact_efc_address >= 0):
            inputs.extend((cx.temp(slots, 1, nl.int32), cx.temp(slots, 5), cx.temp(slots, 1),
                           cx.temp(rows, 1, nl.int32), cx.temp(rows, 1)))
    reads = BINDING.reads[:len(inputs)]
    writes = BINDING.writes[:9 if limit else 4] + (BINDING.writes[9:] if ids else ())
    ports = emit(cx, model, dict(zip(reads, inputs, strict=True)), ids, limit)
    targets = tuple(port.slot for port in ports)
    shapes, types, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    cx.instructions['DMA'] += len(inputs) + len(targets)

    @nki.jit
    def kernel(counters, candidate=None, geom=None, pos=None, frame=None, dist=None, dim=None, friction=None,
               adhesion=None, active=None, force=None):
        sources = (counters, candidate, geom, pos, frame, dist, dim, friction, adhesion, active, force)
        tiles = [nl.ndarray(shape, types[index], buffer=nl.sbuf) for index, shape in enumerate(shapes)]
        for index in range(len(reads)):
            nisa.dma_copy(dst=tiles[index], src=sources[index])
        execute_ops(tiles, ops)
        outputs = []
        for target in targets:
            output = nl.ndarray(shapes[target], types[target], buffer=nl.shared_hbm)
            nisa.dma_copy(dst=output, src=tiles[target])
            outputs.append(output)
        return tuple(outputs)

    return _conv.Kernel(BINDING.segment, reads, writes, group, cx.instructions, cx.peak, kernel,
                        shapes[:len(inputs)], tuple(np.dtype(types[tile.slot]) for tile in inputs))


def build(m, G=1, *, geom_ids=None, capacity=None):
    ids, limit = query(m, geom_ids, capacity)
    return m.cache((__name__, G, ids, limit), lambda: _build(m, G, ids, limit))
