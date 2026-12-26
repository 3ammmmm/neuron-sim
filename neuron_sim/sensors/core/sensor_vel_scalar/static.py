# Copyright 2023 DeepMind Technologies Limited
# Adapted from https://github.com/google-deepmind/mujoco; upstream terms apply to the original portions.
# Upstream files: mjx/mujoco/mjx/_src/sensor.py (MuJoCo 4.1.0).
# Changes: cached component gathers, C actuator output addresses.
"""Model-only velocity sensor gathers, shared with kernel builds."""

import numpy as np

from neuron_sim.sensors.core.sensor.static import table
from neuron_sim.types import Binding, SensorType


BINDING = Binding(
    segment="sensor_vel_scalar",
    reads=("qvel", "ten_velocity", "actuator_velocity", "subtree_linvel",
           "subtree_angmom", "sensordata"),
    writes=("sensordata",),
    sensor_types=(SensorType.JOINTVEL, SensorType.TENDONVEL, SensorType.ACTUATORVEL,
                  SensorType.BALLANGVEL, SensorType.SUBTREELINVEL, SensorType.SUBTREEANGMOM),
)


def gather(m, kind):
    """Return (source field, component index tuple) in packed sensor order."""
    if kind not in BINDING.sensor_types:
        raise NotImplementedError(f"sensor_vel_scalar sensor type {kind}")

    def build():
        layout = table(m, (kind,), 2)
        objid = layout.sensor_objid[layout.component]
        offset = layout.address - layout.sensor_adr[layout.component]
        if kind in (SensorType.JOINTVEL, SensorType.BALLANGVEL):
            field, indices = "qvel", (m.jnt_dofadr[objid] + offset,)
        elif kind == SensorType.TENDONVEL:
            field, indices = "ten_velocity", (objid,)
        elif kind == SensorType.ACTUATORVEL:
            field, indices = "actuator_velocity", (m.actuator_outadr[objid] + offset,)
        else:
            field = "subtree_linvel" if kind == SensorType.SUBTREELINVEL else "subtree_angmom"
            indices = (objid, offset)
        indices = tuple(np.array(index, dtype=np.int32, copy=True) for index in indices)
        for index in indices:
            index.flags.writeable = False
        return field, indices

    return m.cache(("sensor_vel_scalar", int(kind)), build)
