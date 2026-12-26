"""Cached acceleration-frame gathers shared by the NumPy reference and kernel builders."""

import numpy as np

from neuron_sim.sensors.core.sensor.static import frame_groups
from neuron_sim.types import Binding, ObjType, SensorType


SENSOR_TYPES = (
    SensorType.ACCELEROMETER, SensorType.FORCE, SensorType.TORQUE,
    SensorType.FRAMELINACC, SensorType.FRAMEANGACC,
)
BINDING = Binding(
    segment="sensor_acc_frame",
    reads=("sensordata", "cacc", "cfrc_int", "cvel", "subtree_com", "xpos", "xipos",
           "geom_xpos", "site_xpos", "site_xmat", "cam_xpos"),
    writes=("sensordata",),
    sensor_types=SENSOR_TYPES,
)


def _readonly(values):
    result = np.array(values, copy=True)
    result.flags.writeable = False
    return result


def plan(m, layout):
    """Return immutable object/body/root gathers for one sensor type."""
    def build():
        if np.any(layout.sensor_dim != 3) or np.any(layout.sensor_datatype != 0):
            raise NotImplementedError("sensor_acc_frame: requires dimension 3 and REAL datatype")
        for name in ("sensor_history", "sensor_delay", "sensor_interval"):
            if np.any(getattr(m, name)[layout.sensor_id] != 0):
                raise NotImplementedError(f"sensor_acc_frame: {name}")
        if np.any(layout.sensor_refid != -1):
            raise NotImplementedError("sensor_acc_frame: reference frames are not supported")
        kind = SensorType(layout.sensor_type[0])
        if kind in (SensorType.ACCELEROMETER, SensorType.FORCE, SensorType.TORQUE):
            if np.any(layout.sensor_objtype != ObjType.SITE) or np.any(layout.sensor_refid != -1):
                raise NotImplementedError(f"sensor_acc_frame: {kind.name} requires a site without reference")
        fields = {
            ObjType.BODY: ("xipos", None),
            ObjType.XBODY: ("xpos", None),
            ObjType.GEOM: ("geom_xpos", "geom_bodyid"),
            ObjType.SITE: ("site_xpos", "site_bodyid"),
            ObjType.CAMERA: ("cam_xpos", "cam_bodyid"),
        }
        _, groups = frame_groups(m, layout.sensor_objtype, layout.sensor_objid)
        result = []
        for objtype, indices, ids in groups:
            if objtype not in fields:
                raise NotImplementedError(f"sensor_acc_frame: object type {objtype}")
            posfield, bodyfield = fields[objtype]
            bodyid = ids if bodyfield is None else getattr(m, bodyfield)[ids]
            rootid = m.body_rootid[bodyid]
            moving = m.body_dofnum[m.body_weldid[bodyid]] != 0
            result.append((indices, ids, _readonly(bodyid), _readonly(rootid),
                           _readonly(moving), posfield))
        return tuple(result)

    return m.cache(("sensor_acc_frame", tuple(layout.sensor_id)), build)
