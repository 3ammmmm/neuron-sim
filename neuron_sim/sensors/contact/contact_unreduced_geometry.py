# Copyright 2021 DeepMind Technologies Limited
# Adapted from https://github.com/google-deepmind/mujoco; upstream terms apply to the original portions.
# Upstream files: src/engine/engine_sensor.c (MuJoCo 4.1.0).
# Changes: batched unreduced geometry writeback.
"""Write the geometric channels of one REDUCE_NONE contact sensor."""

import numpy as np

from neuron_sim.sensors.contact.contact_sensor_record_slots.reference import record_slots
from neuron_sim.sensors.contact.sensor_contact_gather import gather
from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="contact_unreduced_geometry",
    summary="Write the dist, pos and normal channels of one unreduced contact sensor per output slot.",
    reference=("write_geometry",),
    kernel=(),
    static=(),
    host=(),
    device_entry=None,
    status="reference",
    internal=True,
)


def write_geometry(sensordata, sensor_adr, capacity, matched, *, dist=None, pos=None, frame=None, flip=None):
    """Return a copy with dist, pos, normal (as requested) interleaved per output slot.

    All source fields start with matched's [env, source] axes. frame has
    trailing shape [3, 3]; flip, if given, reverses the corresponding normal.
    """
    nenv, nsource = matched.shape
    if sensordata.ndim != 2 or sensordata.shape[0] != nenv:
        raise ValueError('expected sensordata[env, channel]')
    for field, tail in ((dist, ()), (pos, (3,)), (frame, (3, 3)), (flip, ())):
        if field is not None and field.shape != (*matched.shape, *tail):
            raise ValueError('geometry shape does not match source records')
    ids = np.broadcast_to(np.arange(nsource), matched.shape)
    source, valid = record_slots(ids, matched, capacity)
    fields = []
    if dist is not None:
        fields.append(dist[..., None])
    if pos is not None:
        fields.append(pos)
    if frame is not None:
        fields.append(frame[..., 0, :])
    if not fields:
        raise ValueError('expected at least one geometry field')
    readings = list(gather(valid, source, *fields))
    if frame is not None and flip is not None:
        reverse, = gather(valid, source, flip)
        readings[-1] = np.where(reverse[..., None], -readings[-1], readings[-1])
    packed = np.concatenate(readings, axis=-1)
    width = capacity * packed.shape[-1]
    if sensor_adr < 0 or sensor_adr + width > sensordata.shape[1]:
        raise ValueError('sensor interval outside sensordata')
    result = sensordata.copy()
    result[:, sensor_adr:sensor_adr + width] = packed.reshape(nenv, width)
    return result
