# Copyright 2021 DeepMind Technologies Limited
# Adapted from https://github.com/google-deepmind/mujoco; upstream terms apply to the original portions.
# Upstream files: src/engine/engine_sensor.c (MuJoCo 4.1.0).
# Changes: per-frame geometry refresh.
"""Refresh one unreduced contact sensor from the current frame's matched records."""

from neuron_sim.sensors.contact.contact_unreduced_geometry import write_geometry
from neuron_sim.types import Data, DisableBit, Model, SensorType
from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="contact_sensor_none_refresh",
    summary="Refresh one unreduced contact sensor from the matched records of the current frame.",
    reference=("refresh",),
    kernel=(),
    static=(),
    host=(),
    device_entry=None,
    status="reference",
    internal=True,
)

_DIST, _POS, _NORMAL = 1 << 3, 1 << 4, 1 << 5


def refresh(m: Model, d: Data, sensor_id: int, matched, *, flip=None) -> Data:
    """Replace only this sensor's interval. Masks address [env, contact] source slots."""
    if m.opt.disableflags & DisableBit.SENSOR:
        return d
    spec, reduce, capacity = m.sensor_intprm[sensor_id]
    if m.sensor_type[sensor_id] != SensorType.CONTACT or reduce != 0 or not spec or spec & ~(_DIST | _POS | _NORMAL):
        raise ValueError('expected an unreduced dist/pos/normal contact sensor')
    values = write_geometry(d.sensordata, m.sensor_adr[sensor_id], capacity, matched,
                            dist=d.contact_dist if spec & _DIST else None,
                            pos=d.contact_pos if spec & _POS else None,
                            frame=d.contact_frame if spec & _NORMAL else None, flip=flip)
    return d.replace(sensordata=values)
