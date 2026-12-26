# Copyright 2021 DeepMind Technologies Limited
# Adapted from https://github.com/google-deepmind/mujoco; upstream terms apply to the original portions.
# Upstream files: src/engine/engine_sensor.c (MuJoCo 4.1.0).
# Changes: inline tile emission; optional comparison by source geom.
"""Direction bits for already selected geometry pairs, in source slot order."""

import nki.language as nl

from neuron_sim.contact.slots.sensor_contact_match.kernel import _any_row, _pieces, execute_ops
from neuron_sim.types import ObjType

__all__ = ('emit', 'execute_ops')


def emit(cx, sensors, contact_geom, selected, geom_source=None):
    """Borrow int32 [K,2] pairs and float32 [S,K] bits; return an owned float32 [S,K].

    ``geom_source`` is the ``geom_source`` table of a model with decomposed meshes: a GEOM sensor id then
    stands for every piece of its source geom. ``None`` (the default) compares the ids as they are.
    """
    count, width = contact_geom.shape
    rows = len(sensors.sensor_objtype)
    if (width != 2 or cx.dtypes[contact_geom.slot] != nl.int32 or selected.shape != (rows, count)
            or cx.dtypes[selected.slot] != nl.float32):
        raise ValueError('expected int32 contact_geom[K,2] and float32 selected[S,K]')

    result = cx.temp(rows, count)
    for index, (obj, objid, ref, refid) in enumerate(zip(sensors.sensor_objtype, sensors.sensor_objid,
                                                         sensors.sensor_reftype, sensors.sensor_refid, strict=True)):
        if obj not in (ObjType.UNKNOWN, ObjType.GEOM) or ref not in (ObjType.UNKNOWN, ObjType.GEOM):
            raise ValueError('contact geometry direction supports only GEOM and UNKNOWN')
        if not count:
            continue
        dest = result.rows(index, 1)
        forward = None
        for column, (kind, geom_id) in enumerate(((obj, objid), (ref, refid))):
            if kind == ObjType.GEOM:
                equal = _any_row(cx, contact_geom.cols(column), _pieces(geom_source, geom_id))
                if forward is None:
                    forward = equal
                else:
                    cx.issue('mul', forward, forward, equal)
                    cx.release(equal)
        if forward is None:
            cx.issue('fill', dest, dest, 0)
        else:
            cx.issue('greater', dest, selected.rows(index, 1), forward)
            cx.release(forward)
    return result
