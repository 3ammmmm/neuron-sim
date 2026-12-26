# Copyright 2021 DeepMind Technologies Limited
# Copyright 2023 DeepMind Technologies Limited
# Adapted from https://github.com/google-deepmind/mujoco; upstream terms apply to the original portions.
# Upstream files: src/engine/engine_sensor.c, mjx/mujoco/mjx/_src/support.py (MuJoCo 4.1.0).
# Changes: fixed-slot net force writeback; batched NumPy, static condim groups; shared resident row decoding.
"""Write force-only net CONTACT declarations from this frame's constraint rows."""

from types import SimpleNamespace

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.runtime.layout_constraint import make_constraint_layout
from neuron_sim.constraint.forces import contact_force_row_ranges as ranges
from neuron_sim.sensors.contact import contact_sensor_oriented_net as oriented
from neuron_sim.runtime import conv as _conv
from neuron_sim.contact.slots.sensor_contact_match import kernel as _sensor_contact_match
from neuron_sim.sensors.contact.sensor_net_from_rows import execute_ops
from neuron_sim.types import Binding, ConeType, DisableBit, ObjType, SensorType

BINDING = Binding('contact_netforce_writeback', ('sensordata', 'contact_cand', 'efc_active', 'contact_dim',
                  'contact_geom', 'contact_frame', 'contact_friction', 'efc_force'), ('sensordata',))


def _targets(model):
    kinds = (ObjType.GEOM, ObjType.UNKNOWN)
    if model.opt.disableflags & DisableBit.SENSOR:
        return []
    return [sensor for sensor, (spec, reduction, _) in enumerate(model.sensor_intprm)
            if model.sensor_type[sensor] == SensorType.CONTACT and (spec, reduction) == (2, 3)
            and model.sensor_objtype[sensor] in kinds and model.sensor_reftype[sensor] in kinds]


def _fixed_addresses(cx, starts):
    address = cx.temp(len(starts), 1, nl.int32)
    cx.issue('fill', address, address, -1)
    for slot, start in enumerate(starts):
        if start >= 0:
            live = cx.fields['efc_active'].rows(int(start), 1)
            dest = address.rows(slot, 1)
            cx.issue('scale', dest, live, int(start) + 1)
            cx.issue('offset', dest, dest, -1)
    return address


def _decode(cx, cone, address):
    fields = cx.fields
    index, valid = ranges.emit(cx, fields['contact_cand'], address, fields['contact_dim'], cone)
    safe = cx.temp(*index.shape, nl.uint32)
    cx.issue('offset', safe, index, 1)
    cx.release(index)
    force = fields['efc_force']
    table = cx.temp(force.shape[0] + 1, 1)
    zero = table.rows(0, 1)
    cx.issue('fill', zero, zero, 0.)
    cx.issue('copy', table.rows(1, force.shape[0]), force)
    raw = cx.temp(*safe.shape)
    cx.ops.append(('contact_gather', raw.ref(), table.ref(), safe.ref()))
    cx.instructions['GpSimd'] += cx.G
    cx.release(table)
    cx.release(safe)
    if cone != ConeType.PYRAMIDAL:
        return raw, valid
    local = cx.temp(raw.shape[0], 6)
    cx.issue('sum_cols', local.cols(0), raw)
    for axis in (1, 2):
        second = 2 * axis - 1
        delta = cx.binary('sub', raw.cols(second - 1), raw.cols(second))
        cx.issue('mul', delta, delta, fields['contact_friction'].cols(axis - 1))
        component = local.cols(axis)
        cx.issue('fill', component, component, 0.)
        cx.issue('copy_if', component, delta, valid.cols(second))
        cx.release(delta)
    cx.release(raw)
    return local, valid


def emit(cx, model):
    """Borrow resident fields; a fused producer may supply its own slot-aligned efc_address."""
    ids = _targets(model)
    if not ids:
        return
    starts = make_constraint_layout(model).contact_efc_address
    result = None
    if any(start >= 0 for start in starts):
        supplied = 'efc_address' in cx.fields
        address = cx.fields['efc_address'] if supplied else _fixed_addresses(cx, starts)
        local, valid = _decode(cx, model.opt.cone, address)
        if not supplied:
            cx.release(address)
        criteria = SimpleNamespace(**{name: getattr(model, name)[ids] for name in
                                      ('sensor_objtype', 'sensor_objid', 'sensor_reftype', 'sensor_refid')})
        geom, source = cx.fields['contact_geom'], model.arrays.get('geom_source')
        matched = _sensor_contact_match.emit(cx, criteria, geom, valid.cols(0), geom_source=source)
        cx.release(valid)
        result = oriented.emit(cx, criteria, geom, matched, cx.fields['contact_frame'], local, geom_source=source)
        cx.release(matched)
        cx.release(local)
    for index, sensor in enumerate(ids):
        dest = cx.fields['sensordata'].rows(int(model.sensor_adr[sensor]), int(model.sensor_dim[sensor]))
        used = 0
        if result is not None:
            for axis in range(3):
                cx.issue('copy', dest.rows(axis, 1), result.rows(index, 1).cols(axis))
            used = 3
        if dest.shape[0] > used:
            tail = dest.rows(used, dest.shape[0] - used)
            cx.issue('fill', tail, tail, 0.)
    if result is not None:
        cx.release(result)


def _build(model, group, runtime_addresses):
    cx = _conv.Context(group)
    target = 'sensordata' if model.nsensordata else 'time'
    cx.fields[target] = cx.temp(max(1, model.nsensordata), 1)
    layout = make_constraint_layout(model)
    count = len(layout.contact_efc_address)
    if _targets(model) and any(start >= 0 for start in layout.contact_efc_address):
        for name, rows, width, dtype in (
            ('contact_cand', count, 1, nl.int32),
            ('efc_address', count, 1, nl.int32) if runtime_addresses else ('efc_active', layout.nefc_max, 1, nl.int32),
            ('contact_dim', count, 1, nl.int32), ('contact_geom', count, 2, nl.int32),
            ('contact_frame', count, 9, nl.float32), ('contact_friction', count, 5, nl.float32),
            ('efc_force', layout.nefc_max, 1, nl.float32),
        ):
            if name != 'contact_friction' or model.opt.cone == ConeType.PYRAMIDAL:
                cx.fields[name] = cx.temp(rows, width, dtype)
    names = tuple(cx.fields)
    emit(cx, model)
    shapes, dtypes, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)

    @nki.jit
    def kernel(first, second=None, third=None, fourth=None, fifth=None, sixth=None, seventh=None, eighth=None):
        inputs = (first, second, third, fourth, fifth, sixth, seventh, eighth)
        tiles = [nl.ndarray(shape, dtypes[index], buffer=nl.sbuf) for index, shape in enumerate(shapes)]
        for index in range(len(names)):
            nisa.dma_copy(dst=tiles[index], src=inputs[index])
        execute_ops(tiles, ops)
        output = nl.ndarray(shapes[0], nl.float32, buffer=nl.shared_hbm)
        nisa.dma_copy(dst=output, src=tiles[0])
        return output

    cx.instructions['DMA'] += len(names) + 1
    types = tuple(np.int32 if dtype == nl.int32 else np.float32 for dtype in dtypes[:len(names)])
    reads = names if runtime_addresses else BINDING.reads
    return _conv.Kernel(BINDING.segment, reads, BINDING.writes, group, cx.instructions, cx.peak,
                        kernel, shapes[:len(names)], types, input_names=names, output_names=(target,))


def build(m, G=1, *, runtime_addresses=False):
    """Bind fixed-layout Data, or physical batch tiles with explicit per-environment row starts."""
    return m.cache((__name__, G, runtime_addresses), lambda: _build(m, G, runtime_addresses))


def sbuf_bytes(m, G=1):
    return build(m, G).sbuf_peak
