"""Cached position-frame sensor groups and camera calibration for the reference and build."""

from dataclasses import dataclass

import numpy as np

from neuron_sim.sensors.core.sensor.static import SensorTable, table
from neuron_sim.types import Binding, SensorType

SENSOR_TYPES = (
    SensorType.MAGNETOMETER, SensorType.CAMPROJECTION, SensorType.FRAMEPOS,
    SensorType.FRAMEXAXIS, SensorType.FRAMEYAXIS, SensorType.FRAMEZAXIS,
    SensorType.FRAMEQUAT,
)

BINDING = Binding(
    segment="sensor_pos_frame",
    reads=("xpos", "xquat", "xmat", "xipos", "ximat", "geom_xpos", "geom_xmat",
           "site_xpos", "site_xmat", "cam_xpos", "cam_xmat", "sensordata"),
    writes=("sensordata",),
    sensor_types=SENSOR_TYPES,
)


def _readonly(values):
    values.flags.writeable = False
    return values


@dataclass(frozen=True)
class Group:
    kind: SensorType
    layout: SensorTable
    references: tuple
    focal: np.ndarray | None = None
    center: np.ndarray | None = None


def groups(m):
    """Group by sensor type and reference presence, preserving packed adr order.

    Camera focal products use C's float arithmetic for float-valued calibration
    fields, then convert to the model precision. Principal point is res / 2,
    matching cam_project rather than the rendering calibration convention.
    """
    def build():
        result = []
        for kind in SENSOR_TYPES:
            layout = table(m, (kind,), 1)
            if not len(layout.sensor_id):
                continue
            references = tuple(
                (_readonly(np.flatnonzero((layout.sensor_refid != -1) == present).astype(np.int32)), present)
                for present in (False, True)
                if np.any((layout.sensor_refid != -1) == present)
            )
            focal = center = None
            if kind == SensorType.CAMPROJECTION:
                ids = layout.sensor_refid
                resolution = m.cam_resolution[ids].astype(m.dtype)
                size = m.cam_sensorsize[ids]
                calibrated = np.all(size != 0, axis=-1)
                focal = np.empty((len(ids), 2), dtype=m.dtype)
                fovy = m.cam_fovy[ids[~calibrated]]
                focal[~calibrated] = (
                    .5 / np.tan(fovy * np.asarray(np.pi / 360, dtype=m.dtype))
                    * resolution[~calibrated, 1]
                )[:, None]
                focal[calibrated] = (
                    m.cam_intrinsic[ids[calibrated], :2].astype(np.float32)
                    / size[calibrated].astype(np.float32)
                    * resolution[calibrated].astype(np.float32)
                )
                focal = _readonly(focal)
                center = _readonly(resolution * .5)
            result.append(Group(kind, layout, references, focal, center))
        return tuple(result)

    return m.cache(("sensor_pos_frame", "groups"), build)
