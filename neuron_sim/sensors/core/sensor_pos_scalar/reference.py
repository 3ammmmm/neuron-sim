# Copyright 2023 DeepMind Technologies Limited
# Adapted from https://github.com/google-deepmind/mujoco; upstream terms apply to the original portions.
# Upstream files: mjx/mujoco/mjx/_src/sensor.py (MuJoCo 4.1.0).
# Changes: JAX -> NumPy, explicit environment axis, static loops.
"""Position-stage scalar, joint and subtree center-of-mass sensors."""

import numpy as np

from neuron_sim.sensors.core.sensor_pos_scalar.static import BINDING as BINDING
from neuron_sim.sensors.core.sensor_pos_scalar.static import indices
from neuron_sim.sensors.core.sensor import reference as _sensor
from neuron_sim.primitives.vector_math.reference import normalize
from neuron_sim.types import Data, Model, SensorType


def _jointpos(m, d, layout):
    return d.qpos[:, indices(m, layout)]


def _tendonpos(m, d, layout):
    return d.ten_length[:, layout.sensor_objid]


def _actuatorpos(m, d, layout):
    return d.actuator_length[:, indices(m, layout)]


def _ballquat(m, d, layout):
    quat = d.qpos[:, indices(m, layout)].reshape(d.nenv, len(layout.sensor_id), 4)
    return normalize(quat).reshape(d.nenv, len(layout.address))


def _clock(m, d, layout):
    return np.broadcast_to(d.time[:, None], (d.nenv, len(layout.address)))


def _subtreecom(m, d, layout):
    return d.subtree_com[:, layout.sensor_objid].reshape(d.nenv, len(layout.address))


_HANDLERS = {
    SensorType.JOINTPOS: _jointpos,
    SensorType.TENDONPOS: _tendonpos,
    SensorType.ACTUATORPOS: _actuatorpos,
    SensorType.BALLQUAT: _ballquat,
    SensorType.CLOCK: _clock,
    SensorType.SUBTREECOM: _subtreecom,
}

def run(m: Model, d: Data) -> Data:
    return _sensor.run_family(m, d, 1, _HANDLERS)
