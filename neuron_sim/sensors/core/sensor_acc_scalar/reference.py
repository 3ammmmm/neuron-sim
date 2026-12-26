# Copyright 2023 DeepMind Technologies Limited
# Adapted from https://github.com/google-deepmind/mujoco; upstream terms apply to the original portions.
# Upstream files: mjx/mujoco/mjx/_src/sensor.py (MuJoCo 4.1.0).
# Changes: JAX -> NumPy, explicit environment axis, C output addresses.
"""Acceleration-stage actuator, joint actuator and tendon actuator forces."""

import numpy as np

from neuron_sim.sensors.core.sensor_acc_scalar.static import BINDING, indices
from neuron_sim.sensors.core.sensor.reference import run_family
from neuron_sim.types import Data, Model, SensorType


def _read(m, d, layout):
    kind = int(layout.sensor_type[0])
    source, destination = indices(m, kind)
    if kind == SensorType.JOINTACTFRC:
        return d.qfrc_actuator[:, source]
    if kind == SensorType.ACTUATORFRC:
        return d.actuator_force[:, source]
    values = np.zeros((d.nenv, len(layout.address)), dtype=d.dtype)
    np.add.at(values.T, destination, d.actuator_force[:, source].T)
    return values


_HANDLERS = dict.fromkeys(BINDING.sensor_types, _read)


def run(m: Model, d: Data) -> Data:
    """Write only this family's slots, using precomputed actuation forces."""
    return run_family(m, d, 3, _HANDLERS)
