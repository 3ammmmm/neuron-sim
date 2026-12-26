# Copyright 2021 DeepMind Technologies Limited
# Adapted from https://github.com/google-deepmind/mujoco; upstream terms apply to the original portions.
# Upstream files: src/engine/engine_sensor.c (MuJoCo 4.1.0).
# Changes: C -> NumPy, batched geometry masks.
"""Geometry-only membership predicate from MuJoCo's matchContact."""

import numpy as np

from neuron_sim.types import ObjType


def match(sensors, contact_geom, valid, geom_source=None):
    """Match GEOM/UNKNOWN sensor table rows to valid slots, returning bool[env, sensor, slot].

    contact_geom has shape (nenv, nslot, 2); valid is a bool mask of shape (nenv, nslot).
    geom_source is the geom_source table of a model with decomposed meshes: the slot and
    sensor ids are then compared by source geom, so a GEOM sensor on a mesh matches a slot
    on any of its pieces. None (the default) compares the ids as they are.
    """
    if valid.ndim != 2 or valid.dtype != np.bool_ or contact_geom.shape != (*valid.shape, 2):
        raise ValueError("expected contact_geom[env, slot, 2] and boolean valid[env, slot]")

    def criterion(objtype, objid, geom):
        return (objtype[:, None] == ObjType.UNKNOWN) | (objid[:, None] == geom[:, None, :])

    obj, ref = sensors.sensor_objtype, sensors.sensor_reftype
    if not all(np.all((kind == ObjType.UNKNOWN) | (kind == ObjType.GEOM)) for kind in (obj, ref)):
        raise ValueError("contact geometry matching supports only GEOM and UNKNOWN")
    first, second = contact_geom[..., 0], contact_geom[..., 1]
    objid, refid = sensors.sensor_objid, sensors.sensor_refid
    if geom_source is not None:
        source = np.asarray(geom_source)

        def to_source(geom, outside):
            geom = np.asarray(geom)
            inside = (geom >= 0) & (geom < source.size)
            return np.where(inside, source[np.clip(geom, 0, source.size - 1)], outside)

        # ids outside the table match nothing: slots get -1, sensors -2
        first, second = to_source(first, -1), to_source(second, -1)
        objid = np.where(obj == ObjType.GEOM, to_source(objid, -2), objid)
        refid = np.where(ref == ObjType.GEOM, to_source(refid, -2), refid)
    regular = criterion(obj, objid, first) & criterion(ref, refid, second)
    reverse = criterion(obj, objid, second) & criterion(ref, refid, first)
    return valid[:, None, :] & (regular | reverse)
