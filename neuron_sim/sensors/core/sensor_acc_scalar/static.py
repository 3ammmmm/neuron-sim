# Copyright 2023 DeepMind Technologies Limited
# Adapted from https://github.com/google-deepmind/mujoco; upstream terms apply to the original portions.
# Upstream files: mjx/mujoco/mjx/_src/sensor.py (MuJoCo 4.1.0).
# Changes: cached gathers, C actuator output addresses.
"""Model-only acceleration scalar sensor tables, shared with kernel builds."""

import numpy as np

from neuron_sim.sensors.core.sensor.static import table
from neuron_sim.types import Binding, SensorType, TrnType


BINDING = Binding(
    segment="sensor_acc_scalar",
    reads=("actuator_force", "qfrc_actuator", "sensordata"),
    writes=("sensordata",),
    sensor_types=(SensorType.ACTUATORFRC, SensorType.JOINTACTFRC, SensorType.TENDONACTFRC),
)


def indices(m, kind):
    """Return source indices and, for tendon sums, packed destination indices."""
    if kind not in BINDING.sensor_types:
        raise NotImplementedError(f"sensor_acc_scalar sensor type {kind}")

    def build():
        layout = table(m, (kind,), 3)
        objid = layout.sensor_objid[layout.component]
        offset = layout.address - layout.sensor_adr[layout.component]
        destination = np.empty(0, dtype=np.int32)
        if kind == SensorType.ACTUATORFRC:
            source = m.actuator_outadr[objid] + offset
        elif kind == SensorType.JOINTACTFRC:
            source = m.jnt_dofadr[objid]
        else:
            destination, actuator = np.nonzero(
                (objid[:, None] == m.actuator_trnid[None, :, 0])
                & (m.actuator_trntype[None, :] == TrnType.TENDON)
            )
            source = m.actuator_outadr[actuator]
        result = tuple(np.array(index, dtype=np.int32, copy=True) for index in (source, destination))
        for index in result:
            index.flags.writeable = False
        return result

    return m.cache(("sensor_acc_scalar", int(kind)), build)
