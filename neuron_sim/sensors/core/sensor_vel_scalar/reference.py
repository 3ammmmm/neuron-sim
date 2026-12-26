# Copyright 2023 DeepMind Technologies Limited
# Adapted from https://github.com/google-deepmind/mujoco; upstream terms apply to the original portions.
# Upstream files: mjx/mujoco/mjx/_src/sensor.py (MuJoCo 4.1.0).
# Changes: batched gathers, shared cutoff, C actuator output addresses.
"""Velocity-stage scalar, ball-joint and precomputed subtree sensors."""

from neuron_sim.sensors.core.sensor_vel_scalar.static import BINDING, gather
from neuron_sim.sensors.core.sensor.reference import run_family
from neuron_sim.types import Data, Model


def _read(m, d, layout):
    field, indices = gather(m, int(layout.sensor_type[0]))
    return getattr(d, field)[(slice(None), *indices)]


_HANDLERS = dict.fromkeys(BINDING.sensor_types, _read)


def run(m: Model, d: Data) -> Data:
    """Write only this family's slots; subtree_vel must already have run."""
    return run_family(m, d, 2, _HANDLERS)
