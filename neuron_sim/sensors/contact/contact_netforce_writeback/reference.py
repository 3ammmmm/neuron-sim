# Copyright 2021 DeepMind Technologies Limited
# Adapted from https://github.com/google-deepmind/mujoco; upstream terms apply to the original portions.
# Upstream files: src/engine/engine_sensor.c (MuJoCo 4.1.0).
# Changes: fixed-slot net force writeback.
"""World-frame force-only CONTACT readings for geom and wildcard endpoints."""

from types import SimpleNamespace

import numpy as np

from neuron_sim.contact.core.contact_force import contact_force
from neuron_sim.sensors.contact.contact_netforce_oriented import oriented_netforce
from neuron_sim.contact.slots.sensor_contact_match.reference import match
from neuron_sim.types import Data, DisableBit, Model, ObjType, SensorType

_FORCE, _NETFORCE = 2, 3


def _targets(m):
    spec, reduction, _ = m.sensor_intprm.T
    kinds = (ObjType.GEOM, ObjType.UNKNOWN)
    selected = ((m.sensor_type == SensorType.CONTACT) & (spec == _FORCE) & (reduction == _NETFORCE)
                & np.isin(m.sensor_objtype, kinds) & np.isin(m.sensor_reftype, kinds))
    criteria = SimpleNamespace(**{name: getattr(m, name)[selected] for name in
                                  ('sensor_objtype', 'sensor_objid', 'sensor_reftype', 'sensor_refid')})
    return np.flatnonzero(selected), criteria


def run(m: Model, d: Data) -> Data:
    """Refresh only force-only netforce declarations, leaving other sensor intervals intact."""
    if m.opt.disableflags & DisableBit.SENSOR:
        return d
    ids, criteria = m.cache(('contact_netforce_writeback', 'targets'), lambda: _targets(m))
    if not len(ids):
        return d
    source = m.arrays.get('geom_source')
    selected = match(criteria, d.contact_geom, d.contact_cand >= 0, geom_source=source)
    force = oriented_netforce(criteria, d.contact_geom, selected, d.contact_frame, contact_force(m, d),
                              geom_source=source)
    sensordata = d.sensordata.copy()
    for row, sensor in enumerate(ids):
        start = m.sensor_adr[sensor]
        sensordata[:, start:start + 3] = force[:, row]
        sensordata[:, start + 3:start + m.sensor_dim[sensor]] = 0
    return d.replace(sensordata=sensordata)
