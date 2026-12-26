"""Position sensor addresses and immutable local scan patterns (metres, radians)."""

from dataclasses import dataclass

import numpy as np

from neuron_sim.sensors.core.sensor.static import table
from neuron_sim.types import Binding, DisableBit, ObjType, SensorType

STAGES = ('mj_kinematics',)
POSE = ('geom_xpos', 'geom_xmat', 'site_xpos', 'site_xmat')
BINDING = Binding('range_scan', (*POSE, 'sensordata'), ('sensordata',), sensor_types=(SensorType.RANGEFINDER,))
SCAN = Binding('scan', POSE, ('ray_dist', 'ray_geomid'))


def channels(model):
    if model.opt.disableflags & DisableBit.SENSOR:
        return ()
    layout = table(model, BINDING.sensor_types, 1)
    specs = model.sensor_intprm[layout.sensor_id, 0]
    if np.any(layout.sensor_objtype != ObjType.SITE) or not np.all(np.isin(specs, (1, 32, 33))):
        raise NotImplementedError('RANGEFINDER requires site dist and/or depth; use depth_camera for raster depth')
    return tuple((int(layout.sensor_objid[row]), int(address), float(layout.component_cutoff[index]),
                  bool(layout.cutoff_real[index])) for index, (row, address) in
                 enumerate(zip(layout.component, layout.address, strict=True)))


@dataclass(frozen=True)
class Pattern:
    site: int
    shape: tuple
    beams: tuple
    minimum: float
    maximum: float

    def validate(self, model):
        if not isinstance(self.site, (int, np.integer)) or not 0 <= self.site < model.nsite:
            raise ValueError('invalid scan site')
        if not 0 <= self.minimum <= self.maximum or not np.isfinite(self.minimum):
            raise ValueError('expected 0 <= minimum <= maximum')


def _axes(first, second):
    axes = [np.asarray(values, dtype=np.float64) for values in (first, second)]
    if any(axis.ndim != 1 or not axis.size or not np.isfinite(axis).all() for axis in axes):
        raise ValueError('expected finite, nonempty 1-D scan axes')
    return np.meshgrid(*axes)


def grid(site, x, y, *, minimum=0., maximum=np.inf):
    """Local XY offsets in row-major (y,x) order, looking down local -Z."""
    horizontal, vertical = _axes(x, y)
    beams = tuple((left, up, 0., 0., 0., -1.) for left, up in zip(horizontal.flat, vertical.flat, strict=True))
    return Pattern(site, horizontal.shape, beams, minimum, maximum)


def angles(site, azimuth, elevation=(0.,), *, minimum=0., maximum=np.inf):
    """Rows are elevations above XY, columns azimuths from +X towards +Y."""
    yaw, pitch = _axes(azimuth, elevation)
    direction = np.stack((np.cos(pitch)*np.cos(yaw), np.cos(pitch)*np.sin(yaw), np.sin(pitch)), axis=-1)
    beams = tuple((0., 0., 0., *vector) for vector in direction.reshape(-1, 3))
    return Pattern(site, yaw.shape, beams, minimum, maximum)
