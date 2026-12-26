# Copyright 2021 DeepMind Technologies Limited
# Adapted from https://github.com/google-deepmind/mujoco; upstream terms apply to the original portions.
# Upstream files: src/engine/engine_sensor.c (MuJoCo 4.1.0).
# Changes: batched selected GEOM directions; optional comparison by source geom.
"""Contact normal direction for already matched geometry pairs."""

import numpy as np

from neuron_sim.types import ObjType


def flip(sensors, contact_geom, selected, geom_source=None):
    """Return reverse-order bits [env, sensor, slot]; unselected slots are false.

    geom_source is the geom_source table of a model with decomposed meshes: the sensor and slot ids are then
    compared by source geom, so a contact on any piece of a mesh that a GEOM sensor names keeps its order.
    None (the default) compares the ids as they are.
    """
    obj, ref = sensors.sensor_objtype, sensors.sensor_reftype
    if not all(np.all((kind == ObjType.UNKNOWN) | (kind == ObjType.GEOM)) for kind in (obj, ref)):
        raise ValueError("contact geometry direction supports only GEOM and UNKNOWN")
    if (contact_geom.ndim != 3 or contact_geom.shape[-1] != 2 or selected.dtype != np.bool_
            or selected.shape != (contact_geom.shape[0], len(obj), contact_geom.shape[1])):
        raise ValueError("expected contact_geom[env, slot, 2] and boolean selected[env, sensor, slot]")

    first, second = contact_geom[..., 0], contact_geom[..., 1]
    objid, refid = np.asarray(sensors.sensor_objid), np.asarray(sensors.sensor_refid)
    if geom_source is not None:
        source = np.asarray(geom_source).reshape(-1)

        def to_source(geom, outside):
            geom = np.asarray(geom)
            inside = (geom >= 0) & (geom < source.size)
            return np.where(inside, source[np.clip(geom, 0, source.size - 1)], outside)

        # the same mapping as sensor_contact_match: slots outside the table get -1, sensors -2
        first, second = to_source(first, -1), to_source(second, -1)
        objid = np.where(obj == ObjType.GEOM, to_source(objid, -2), objid)
        refid = np.where(ref == ObjType.GEOM, to_source(refid, -2), refid)
    obj_reversed = (obj == ObjType.GEOM)[:, None] & (objid[:, None] != first[:, None, :])
    ref_reversed = (ref == ObjType.GEOM)[:, None] & (refid[:, None] != second[:, None, :])
    return selected & (obj_reversed | ref_reversed)
