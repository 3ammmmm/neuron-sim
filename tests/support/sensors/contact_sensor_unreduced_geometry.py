# Copyright 2021 DeepMind Technologies Limited
# Adapted from https://github.com/google-deepmind/mujoco; upstream terms apply to the original portions.
# Upstream files: src/engine/engine_sensor.c (MuJoCo 4.1.0).
# Changes: fixed-slot geometry dispatch.
"""Unreduced dist/pos/normal CONTACT declarations with geom or wildcard criteria."""

from types import SimpleNamespace

import numpy as np

from neuron_sim.runtime.layout_contact import make_contact_layout
from neuron_sim.sensors.contact.contact_sensor_flip.reference import flip
from neuron_sim.sensors.contact.contact_sensor_none_refresh import refresh
from neuron_sim.contact.slots.sensor_contact_match.reference import match
from neuron_sim.types import Data, DisableBit, Model, ObjType, SensorType


def _targets(m):
    spec, reduction, _ = m.sensor_intprm.T
    kinds = (ObjType.GEOM, ObjType.UNKNOWN)
    selected = ((m.sensor_type == SensorType.CONTACT) & (reduction == 0) & (spec != 0)
                & ((spec & ~(8 | 16 | 32)) == 0) & np.isin(m.sensor_objtype, kinds) & np.isin(m.sensor_reftype, kinds))
    criteria = SimpleNamespace(**{name: getattr(m, name)[selected] for name in
                                  ('sensor_objtype', 'sensor_objid', 'sensor_reftype', 'sensor_refid')})
    return np.flatnonzero(selected), criteria


def _pair_rank(m):
    """C visits body pairs in order, explicit pairs before dynamic pairs at each body pair."""
    layout = make_contact_layout(m)
    geoms = layout.pair_geom
    bodies = np.sort(m.geom_bodyid[geoms], axis=1)
    if m.opt.disableflags & DisableBit.MIDPHASE:
        geoms = np.sort(geoms, axis=1)
    order = np.lexsort((geoms[:, 1], geoms[:, 0], layout.pair_id, layout.pair_id < 0, bodies[:, 1], bodies[:, 0]))
    rank = np.argsort(order)
    candidates = np.empty(layout.ncand, dtype=np.int32)
    for entries in layout.candidates.values():
        for pair, start, width in entries:
            candidates[start:start + width] = rank[pair]
    return candidates


def run(m: Model, d: Data) -> Data:
    """Refresh only supported sensor intervals from this frame's retained contacts."""
    if m.opt.disableflags & DisableBit.SENSOR:
        return d
    ids, criteria = m.cache(('contact_sensor_unreduced_geometry', 'targets'), lambda: _targets(m))
    if not len(ids):
        return d
    rank = m.cache(('contact_sensor_unreduced_geometry', 'pair_rank'), lambda: _pair_rank(m))
    valid = d.contact_cand >= 0
    slots = np.argsort(rank[d.contact_cand], axis=1, kind='stable')
    batch = np.arange(d.nenv)[:, None]
    geom = d.contact_geom[batch, slots]
    matched = match(criteria, geom, valid[batch, slots])
    reverse = flip(criteria, geom, matched)
    ordered = d.replace(contact_dist=d.contact_dist[batch, slots], contact_pos=d.contact_pos[batch, slots],
                        contact_frame=d.contact_frame[batch, slots])
    for row, sensor in enumerate(ids):
        ordered = refresh(m, ordered, sensor, matched[:, row], flip=reverse[:, row])
    return d.replace(sensordata=ordered.sensordata)
