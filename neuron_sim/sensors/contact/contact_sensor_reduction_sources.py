# Copyright 2021 DeepMind Technologies Limited
# Adapted from https://github.com/google-deepmind/mujoco; upstream terms apply to the original portions.
# Upstream files: src/engine/engine_sensor.c (MuJoCo 4.1.0).
# Changes: batched single-record dispatch.
"""Single-slot mindist and maxforce contact sensors with force and geometry fields."""

import numpy as np

from neuron_sim.sensors.core.sensor.static import table
from neuron_sim.contact.core.contact_force import contact_force
from neuron_sim.sensors.contact.contact_sensor_flip.reference import flip
from neuron_sim.sensors.core.sensor.reference import put
from neuron_sim.sensors.contact.sensor_contact_gather import gather
from neuron_sim.contact.slots.sensor_contact_match.reference import match
from neuron_sim.sensors.contact.sensor_contact_maxforce.reference import select
from neuron_sim.sensors.contact.sensor_contact_mindist.reference import mindist
from neuron_sim.types import Data, DisableBit, Model, SensorType
from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="contact_sensor_reduction_sources",
    summary="Single-slot mindist and maxforce contact sensor readings with force and geometry fields.",
    reference=("run",),
    kernel=(),
    static=(),
    host=(),
    device_entry=None,
    status="reference",
    internal=True,
)

_MINDIST, _MAXFORCE = 1, 2
_FORCE, _DIST, _POS, _NORMAL, _TANGENT = 2, 8, 16, 32, 64


def run(m: Model, d: Data) -> Data:
    """Write the requested fields of each selected contact to its sensor interval."""
    sensors = table(m, (SensorType.CONTACT,))
    if not len(sensors.sensor_id) or m.opt.disableflags & DisableBit.SENSOR:
        return d
    source = m.arrays.get('geom_source')
    matched = match(sensors, d.contact_geom, d.contact_cand >= 0, geom_source=source)
    reversed_pair = flip(sensors, d.contact_geom, matched, geom_source=source)
    wrench = contact_force(m, d)
    values = []
    for row, sensor_id in enumerate(sensors.sensor_id):
        spec, reduce, num = m.sensor_intprm[sensor_id]
        if num != 1 or not spec or spec & ~(_FORCE | _DIST | _POS | _NORMAL | _TANGENT):
            raise ValueError('expected single-slot force or geometry fields')
        mask = matched[:, row:row + 1]
        if reduce == _MINDIST:
            valid, index = mindist(mask, d.contact_dist)
        elif reduce == _MAXFORCE:
            index, valid = select(mask, wrench)
        else:
            raise ValueError('expected mindist or maxforce reduction')
        force, dist, pos, frame, reverse = gather(valid, index, wrench[..., :3], d.contact_dist,
                                                  d.contact_pos, d.contact_frame, reversed_pair[:, row])
        sign = np.where(reverse, -1, 1).astype(d.dtype)
        force[..., 2] *= sign
        fields = ((_FORCE, force), (_DIST, dist[..., None]), (_POS, pos),
                  (_NORMAL, frame[..., 0, :] * sign[..., None]), (_TANGENT, frame[..., 1, :] * sign[..., None]))
        values.extend(field[:, 0] for bit, field in fields if spec & bit)
    return put(d, sensors, np.concatenate(values, axis=-1))
