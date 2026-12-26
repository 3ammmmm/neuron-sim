# Copyright 2023 DeepMind Technologies Limited
# Adapted from https://github.com/google-deepmind/mujoco; upstream terms apply to the original portions.
# Upstream files: mjx/mujoco/mjx/_src/support.py (MuJoCo 4.1.0).
# Changes: batched NumPy, static condim groups.
"""Force-only contact net reading from resident fixed-slot and solver-row tiles."""

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.runtime.layout_constraint import make_constraint_layout
from neuron_sim.constraint.forces import contact_force_row_ranges as ranges
from neuron_sim.contact.slots import contact_sensor_gather as gather
from neuron_sim.sensors.contact import contact_sensor_oriented_net as oriented
from neuron_sim.runtime import conv as _conv
from neuron_sim.contact.slots.sensor_contact_match import kernel as _sensor_contact_match
from neuron_sim.sensors.core.sensor.static import table
from neuron_sim.types import Binding, ConeType, SensorType
from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="sensor_net_from_rows",
    summary="Read one force-only net contact sensor from resident fixed-slot and solver-row tiles.",
    reference=(),
    kernel=("build", "BINDING", "emit", "execute_ops"),
    static=(),
    host=(),
    device_entry=None,
    status="chip",
    internal=True,
)

BINDING = Binding('sensor_net_from_rows', ('sensordata', 'contact_cand', 'efc_address', 'contact_dim',
                                           'contact_geom', 'contact_frame', 'contact_friction', 'efc_force'),
                  ('sensordata',))


def emit(cx, sensors, cone, candidate, address, dim, geom, frame, friction, force, geom_source=None):
    """Write one net force triple, leaving the rest of the caller's sensordata resident."""
    target, = sensors.sensor_adr
    dest = cx.fields['sensordata'].rows(int(target), 3)
    slots = candidate.shape[0]
    if not slots or not force.shape[0]:
        cx.issue('fill', dest, dest, 0.)
        return
    index, valid = ranges.emit(cx, candidate, address, dim, cone)
    safe = cx.temp(*index.shape, nl.uint32)
    cx.issue('offset', safe, index, 1)
    cx.release(index)
    padded = cx.temp(force.shape[0] + 1, 1)
    cx.issue('copy', padded.rows(1, force.shape[0]), force)
    sentinel = padded.rows(0, 1)
    cx.issue('fill', sentinel, sentinel, 0.)
    raw = cx.temp(*safe.shape)
    cx.ops.append(('contact_gather', raw.ref(), padded.ref(), safe.ref()))
    cx.instructions['GpSimd'] += cx.G
    cx.release(padded)
    cx.release(safe)

    local = cx.temp(slots, 6)
    if cone == ConeType.PYRAMIDAL:
        cx.issue('sum_cols', local.cols(0), raw)
        for axis in (1, 2):
            second = 2 * axis - 1
            delta = cx.binary('sub', raw.cols(second - 1), raw.cols(second))
            cx.issue('mul', delta, delta, friction.cols(axis - 1))
            component = local.cols(axis)
            cx.issue('fill', component, component, 0.)
            cx.issue('copy_if', component, delta, valid.cols(second))
            cx.release(delta)
    else:
        cx.issue('copy', local.cols(0, 3), raw.cols(0, 3))
    cx.release(raw)
    selected = _sensor_contact_match.emit(cx, sensors, geom, valid.cols(0), geom_source=geom_source)
    cx.release(valid)
    result = oriented.emit(cx, sensors, geom, selected, frame, local, geom_source=geom_source)
    for axis in range(3):
        cx.issue('copy', dest.rows(axis, 1), result.cols(axis))
    for tile in (result, selected, local):
        cx.release(tile)


def execute_ops(tiles, ops):
    def lower(tiles, ops):
        gather.execute_ops(tiles, ops, oriented.execute_ops)

    ranges.execute_ops(tiles, ops, lower)


def _build(model, group):
    sensors = table(model, (SensorType.CONTACT,))
    sensor, = sensors.sensor_id
    if tuple(model.sensor_intprm[sensor, :2]) != (2, 3) or model.sensor_dim[sensor] != 3:
        raise ValueError('expected a force-only net contact sensor')
    layout = make_constraint_layout(model)
    count = len(layout.contact_efc_address)
    cx = _conv.Context(group)
    specs = ((model.nsensordata, 1), (count, 1), (count, 1), (count, 1), (count, 2),
             (count, 9), (count, 5), (layout.nefc_max, 1))
    kinds = (np.float32, np.int32, np.int32, np.int32, np.int32, np.float32, np.float32, np.float32)
    inputs = [cx.temp(*shape, nl.int32 if dtype == np.int32 else nl.float32)
              for shape, dtype in zip(specs, kinds, strict=True)]
    cx.fields['sensordata'] = inputs[0]
    emit(cx, sensors, model.opt.cone, *inputs[1:], geom_source=model.arrays.get('geom_source'))
    shapes, dtypes, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)

    @nki.jit
    def kernel(initial, candidate, address, dim, geom, frame, friction, force):
        tiles = [nl.ndarray(shape, dtypes[idx], buffer=nl.sbuf) for idx, shape in enumerate(shapes)]
        for idx, source in enumerate((initial, candidate, address, dim, geom, frame, friction, force)):
            nisa.dma_copy(dst=tiles[idx], src=source)
        execute_ops(tiles, ops)
        result = nl.ndarray(shapes[0], nl.float32, buffer=nl.shared_hbm)
        nisa.dma_copy(dst=result, src=tiles[0])
        return result

    cx.instructions['DMA'] += len(inputs) + 1
    return _conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, group, cx.instructions, cx.peak,
                        kernel, shapes[:len(inputs)], kinds)


def build(m, G=1):
    """Private tile probe for a model with one force-only net contact sensor."""
    return m.cache((__name__, G), lambda: _build(m, G))
