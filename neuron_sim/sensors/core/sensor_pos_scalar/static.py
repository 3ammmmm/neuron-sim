"""Cached source-component indices for position scalar sensors."""

import numpy as np

from neuron_sim.types import Binding, SensorType

BINDING = Binding(
    segment="sensor_pos_scalar",
    reads=("qpos", "ten_length", "actuator_length", "time", "subtree_com", "sensordata"),
    writes=("sensordata",),
    sensor_types=(SensorType.JOINTPOS, SensorType.TENDONPOS, SensorType.ACTUATORPOS,
                  SensorType.BALLQUAT, SensorType.CLOCK, SensorType.SUBTREECOM),
)


def indices(m, layout):
    """Return packed source indices in the shared sensor table's order."""
    def build():
        kind = SensorType(int(layout.sensor_type[0]))
        objid = layout.sensor_objid
        if kind in (SensorType.JOINTPOS, SensorType.BALLQUAT):
            base = m.jnt_qposadr[objid]
        elif kind == SensorType.ACTUATORPOS:
            base = m.actuator_outadr[objid]
        else:
            raise NotImplementedError(f"source indices for sensor type {kind.name}")
        offsets = np.arange(len(layout.address)) - np.repeat(
            np.cumsum(layout.sensor_dim) - layout.sensor_dim, layout.sensor_dim
        )
        result = np.asarray(base[layout.component] + offsets, dtype=np.int32)
        result.flags.writeable = False
        return result

    return m.cache(("sensor_pos_scalar", "indices", tuple(layout.sensor_id)), build)
