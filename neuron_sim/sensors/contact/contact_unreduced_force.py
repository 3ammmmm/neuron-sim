# Copyright 2021 DeepMind Technologies Limited
# Adapted from https://github.com/google-deepmind/mujoco; upstream terms apply to the original portions.
# Upstream files: src/engine/engine_sensor.c (MuJoCo 4.1.0).
# Changes: fixed-slot force writeback; resident row-range selection.
"""Unreduced force-only CONTACT sensors with geom or wildcard endpoints."""

from types import SimpleNamespace

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.runtime.layout_constraint import make_constraint_layout
from neuron_sim.runtime.layout_contact import make_contact_layout
from neuron_sim.sensors.contact.contact_sensor_flip import kernel as _contact_sensor_flip
from neuron_sim.contact.slots import contact_sensor_gather as _contact_sensor_gather
from neuron_sim.sensors.contact import contact_sensor_sparse_force as _contact_sensor_sparse_force, contact_geometry_unreduced
from neuron_sim.runtime import conv as _conv
from neuron_sim.contact.slots.sensor_contact_match import kernel as _sensor_contact_match
from neuron_sim.sensors.contact.contact_geometry_unreduced import execute_ops as execute_ops
from neuron_sim.types import Binding, ConeType, DisableBit, ObjType, SensorType
from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="contact_unreduced_force",
    summary="Write the unreduced contact forces of force-only contact sensors with geom or wildcard endpoints.",
    reference=(),
    kernel=("build", "BINDING", "emit", "sbuf_bytes"),
    static=(),
    host=(),
    device_entry=None,
    status="simulator",
    internal=False,
)

BINDING = Binding('contact_unreduced_force', ('sensordata', 'contact_cand', 'contact_geom', 'contact_friction',
                  'efc_active', 'efc_force'), ('sensordata',))


def _targets(model):
    kinds = (ObjType.GEOM, ObjType.UNKNOWN)
    if model.opt.disableflags & DisableBit.SENSOR:
        return []
    return [index for index, (spec, reduction, _) in enumerate(model.sensor_intprm)
            if model.sensor_type[index] == SensorType.CONTACT and spec == 2 and reduction == 0
            and model.sensor_objtype[index] in kinds and model.sensor_reftype[index] in kinds]


def emit(cx, model):
    """Write only target intervals, borrowing this frame's contact slots and solved row vector."""
    ids = _targets(model)
    if not ids:
        return
    starts = make_constraint_layout(model).contact_efc_address
    if not any(start >= 0 for start in starts):
        for sensor in ids:
            dest = cx.fields['sensordata'].rows(int(model.sensor_adr[sensor]), int(model.sensor_dim[sensor]))
            cx.issue('fill', dest, dest, 0)
        return

    layout = make_contact_layout(model)
    count = len(starts)
    pyramidal = model.opt.cone == ConeType.PYRAMIDAL
    widths = tuple(2 * (int(dim) - 1) if pyramidal and dim > 1 else int(dim) for dim in layout.contact_dim)
    ranges = cx.temp(count, 2, nl.int32)
    for slot, (start, width) in enumerate(zip(starts, widths, strict=True)):
        pair = ranges.rows(slot, 1)
        cx.issue('fill', pair.cols(0), pair.cols(0), int(start))
        if start >= 0:
            cx.issue('scale', pair.cols(1), cx.fields['efc_active'].rows(int(start), 1), int(start + width))
        else:
            cx.issue('fill', pair.cols(1), pair.cols(1), 0)

    candidate = cx.fields['contact_cand']
    occupied = cx.binary('ge', candidate, 0)
    order = contact_geometry_unreduced._order(cx, model, layout, occupied, candidate)
    all_slots = cx.temp(count, 1)
    cx.issue('fill', all_slots, all_slots, 1)
    active, geom, intervals, friction = _contact_sensor_gather.emit(
        cx, all_slots, order, occupied, cx.fields['contact_geom'], ranges, cx.fields['contact_friction'].cols(0, 2))
    for tile in (order, occupied, ranges, all_slots):
        cx.release(tile)

    criteria = SimpleNamespace(**{name: getattr(model, name)[ids] for name in
                                  ('sensor_objtype', 'sensor_objid', 'sensor_reftype', 'sensor_refid')})
    source = model.arrays.get('geom_source')
    matched = _sensor_contact_match.emit(cx, criteria, geom, active, geom_source=source)
    reverse = _contact_sensor_flip.emit(cx, criteria, geom, matched, geom_source=source)
    cx.release(geom)
    cx.release(active)
    properties = cx.temp(count, 3)
    cx.issue('copy', properties.cols(0, 2), friction)
    cx.release(friction)
    pitch = len(ids) * count
    pattern = ((cx.G * pitch, 128), (pitch, cx.G), (1, count), (1, 1))
    for row, sensor in enumerate(ids):
        cx.ops.append(('flip_column', properties.cols(2).ref(), (reverse.slot, row * count, pattern), None))
        cx.instructions['Vector'] += 1
        _contact_sensor_sparse_force.emit(cx, matched.rows(row, 1), intervals, properties, cx.fields['efc_force'],
                                         width=int(max(widths)), pyramidal=pyramidal,
                                         capacity=int(model.sensor_intprm[sensor, 2]),
                                         address=int(model.sensor_adr[sensor]))
    for tile in (matched, reverse, intervals, properties):
        cx.release(tile)


def _build(model, group):
    cx = _conv.Context(group)
    target = 'sensordata' if model.nsensordata else 'time'
    cx.fields[target] = cx.temp(max(1, model.nsensordata), 1)
    layout = make_constraint_layout(model) if _targets(model) else None
    if layout is not None and any(start >= 0 for start in layout.contact_efc_address):
        count = len(layout.contact_efc_address)
        cx.fields['contact_cand'] = cx.temp(count, 1, nl.int32)
        cx.fields['contact_geom'] = cx.temp(count, 2, nl.int32)
        cx.fields['contact_friction'] = cx.temp(count, 5)
        cx.fields['efc_active'] = cx.temp(layout.nefc_max, 1, nl.int32)
        cx.fields['efc_force'] = cx.temp(layout.nefc_max, 1)
    names = tuple(cx.fields)
    emit(cx, model)
    shapes, dtypes, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)

    @nki.jit
    def kernel(data, candidate=None, geom=None, friction=None, active=None, force=None):
        inputs = (data, candidate, geom, friction, active, force)
        slots = [nl.ndarray(shape, dtypes[num], buffer=nl.sbuf) for num, shape in enumerate(shapes)]
        for num in range(len(names)):
            nisa.dma_copy(dst=slots[num], src=inputs[num])
        execute_ops(slots, ops)
        result = nl.ndarray(shapes[0], nl.float32, buffer=nl.shared_hbm)
        nisa.dma_copy(dst=result, src=slots[0])
        return result

    cx.instructions['DMA'] += len(names) + 1
    types = tuple(np.int32 if dt == nl.int32 else np.float32 for dt in dtypes[:len(names)])
    return _conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, group, cx.instructions, cx.peak,
                        kernel, shapes[:len(names)], types, input_names=names, output_names=(target,))


def build(m, G=1):
    return m.cache((__name__, G), lambda: _build(m, G))


def sbuf_bytes(m, G=1):
    return build(m, G).sbuf_peak
