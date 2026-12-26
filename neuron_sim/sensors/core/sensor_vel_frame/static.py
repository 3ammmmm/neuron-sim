"""Cached frame/velocity gather plans, shared with kernel builders."""

import numpy as np

from neuron_sim.sensors.core.sensor.static import frame_groups
from neuron_sim.types import Binding, ObjType, SensorType

BINDING = Binding(
    segment="sensor_vel_frame",
    reads=("sensordata", "cvel", "subtree_com", "xpos", "xmat", "xipos", "ximat",
           "geom_xpos", "geom_xmat", "site_xpos", "site_xmat", "cam_xpos", "cam_xmat"),
    writes=("sensordata",),
    sensor_types=(SensorType.VELOCIMETER, SensorType.GYRO, SensorType.FRAMELINVEL, SensorType.FRAMEANGVEL),
)


def _readonly(values):
    result = np.array(values, copy=True)
    result.flags.writeable = False
    return result


def _groups(m, objtype, objid):
    _, groups = frame_groups(m, objtype, objid)
    result = []
    fields = {
        ObjType.BODY: ("xipos", "ximat", None),
        ObjType.XBODY: ("xpos", "xmat", None),
        ObjType.GEOM: ("geom_xpos", "geom_xmat", "geom_bodyid"),
        ObjType.SITE: ("site_xpos", "site_xmat", "site_bodyid"),
        ObjType.CAMERA: ("cam_xpos", "cam_xmat", "cam_bodyid"),
    }
    for kind, indices, ids in groups:
        if kind not in fields:
            raise NotImplementedError(f"sensor_vel_frame: object type {kind}")
        pos, mat, bodyfield = fields[kind]
        bodyid = ids if bodyfield is None else getattr(m, bodyfield)[ids]
        rootid = m.body_rootid[bodyid]
        moving = m.body_dofnum[m.body_weldid[bodyid]] != 0
        result.append((indices, ids, _readonly(bodyid), _readonly(rootid),
                       _readonly(moving), pos, mat))
    return tuple(result)


def plan(m, layout):
    """Return object groups, reference rows, and reference groups for one type."""
    def build():
        if np.any(layout.sensor_dim != 3):
            raise NotImplementedError("sensor_vel_frame: sensor_dim must be 3")
        for name in ("sensor_history", "sensor_delay", "sensor_interval"):
            if np.any(getattr(m, name)[layout.sensor_id] != 0):
                raise NotImplementedError(f"sensor_vel_frame: {name}")
        kind = SensorType(layout.sensor_type[0])
        if kind in (SensorType.VELOCIMETER, SensorType.GYRO):
            if np.any(layout.sensor_objtype != ObjType.SITE) or np.any(layout.sensor_refid != -1):
                raise NotImplementedError(f"sensor_vel_frame: {kind.name} requires a site without reference")
        objects = _groups(m, layout.sensor_objtype, layout.sensor_objid)
        indices = _readonly(np.flatnonzero(layout.sensor_refid >= 0))
        references = _groups(m, layout.sensor_reftype[indices], layout.sensor_refid[indices])
        return objects, indices, references

    return m.cache(("sensor_vel_frame", tuple(layout.sensor_id)), build)
