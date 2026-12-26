# Copyright 2021 DeepMind Technologies Limited
# Adapted from https://github.com/google-deepmind/mujoco; upstream terms apply to the original portions.
# Upstream files: src/engine/engine_sensor.c (MuJoCo 4.1.0).
# Changes: fixed-slot force writeback.
"""Unreduced force-only CONTACT sensors with geom or wildcard endpoints."""

from types import SimpleNamespace

import numpy as np

from neuron_sim.contact.core.contact_force import contact_force
from neuron_sim.sensors.contact.contact_sensor_flip.reference import flip
from neuron_sim.sensors.contact.contact_sensor_record_slots.reference import record_slots
from neuron_sim.sensors.contact.sensor_contact_gather import gather
from neuron_sim.contact.slots.sensor_contact_match.reference import match
from tests.support.sensors.contact_sensor_unreduced_geometry import _pair_rank
from neuron_sim.types import Data, DisableBit, Model, ObjType, SensorType


def _targets(m):
    spec, reduction, _ = m.sensor_intprm.T
    kinds = (ObjType.GEOM, ObjType.UNKNOWN)
    targets = np.flatnonzero((m.sensor_type == SensorType.CONTACT) & (spec == 2) & (reduction == 0)
                             & np.isin(m.sensor_objtype, kinds) & np.isin(m.sensor_reftype, kinds))
    criteria = SimpleNamespace(**{name: getattr(m, name)[targets] for name in
                                  ('sensor_objtype', 'sensor_objid', 'sensor_reftype', 'sensor_refid')})
    return targets, criteria


def run(m: Model, d: Data) -> Data:
    """Replace target intervals using the current retained slots and solved force rows."""
    if m.opt.disableflags & DisableBit.SENSOR:
        return d
    targets, criteria = m.cache(('contact_unreduced_force_writeback', 'targets'), lambda: _targets(m))
    if not targets.size:
        return d

    rank = m.cache(('contact_sensor_unreduced_geometry', 'pair_rank'), lambda: _pair_rank(m))
    order = np.argsort(rank[d.contact_cand], axis=1, kind='stable')
    matched = match(criteria, d.contact_geom, d.contact_cand >= 0)
    reverse = flip(criteria, d.contact_geom, matched)
    force = contact_force(m, d)[..., :3]
    result = d.sensordata.copy()
    for row, sensor in enumerate(targets):
        capacity = m.sensor_intprm[sensor, 2]
        source, valid = record_slots(order, np.take_along_axis(matched[:, row], order, axis=1), capacity)
        reading, reversed_slot = gather(valid, source, force, reverse[:, row])
        reading[..., 2] = np.where(reversed_slot, -reading[..., 2], reading[..., 2])
        start, width = m.sensor_adr[sensor], m.sensor_dim[sensor]
        result[:, start:start + width] = reading.reshape(d.nenv, width)
    return d.replace(sensordata=result)
