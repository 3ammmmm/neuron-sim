# Copyright 2023 DeepMind Technologies Limited
# Adapted from https://github.com/google-deepmind/mujoco; upstream terms apply to the original portions.
# Upstream files: mjx/mujoco/mjx/_src/sensor.py (MuJoCo 4.1.0).
# Changes: JAX -> NumPy, explicit environment axis, static loops.
"""Velocity-stage site and frame sensors, following C mj_objectVelocity."""

import numpy as np

from neuron_sim.sensors.core.sensor_vel_frame.static import BINDING, plan
from neuron_sim.sensors.core.sensor.reference import run_family
from neuron_sim.types import Data, DisableBit, EnableBit, Model, SensorType

_TYPES = BINDING.sensor_types


def _velocity(d, groups, count):
    pos = np.empty((d.nenv, count, 3), dtype=d.dtype)
    mat = np.empty((d.nenv, count, 3, 3), dtype=d.dtype)
    angular = np.empty_like(pos)
    linear = np.empty_like(pos)
    for indices, ids, bodyid, rootid, moving, posfield, matfield in groups:
        position = getattr(d, posfield)[:, ids]
        cvel = d.cvel[:, bodyid]
        offset = position - d.subtree_com[:, rootid]
        pos[:, indices] = position
        mat[:, indices] = getattr(d, matfield)[:, ids]
        angular[:, indices] = np.where(moving[None, :, None], cvel[..., :3], 0)
        linear[:, indices] = np.where(
            moving[None, :, None], cvel[..., 3:] + np.cross(cvel[..., :3], offset), 0
        )
    return pos, mat, angular, linear


def _sensor(m, d, layout):
    objects, indices, references = plan(m, layout)
    pos, mat, angular, linear = _velocity(d, objects, len(layout.sensor_id))
    kind = SensorType(layout.sensor_type[0])
    if kind in (SensorType.VELOCIMETER, SensorType.GYRO):
        value = linear if kind == SensorType.VELOCIMETER else angular
        value = np.einsum("esji,esj->esi", mat, value)
    else:
        value = linear if kind == SensorType.FRAMELINVEL else angular
        if len(indices):
            refpos, refmat, refangular, reflinear = _velocity(d, references, len(indices))
            if kind == SensorType.FRAMELINVEL:
                relative = linear[:, indices] - reflinear + np.cross(pos[:, indices] - refpos, refangular)
            else:
                relative = angular[:, indices] - refangular
            value[:, indices] = np.einsum("esji,esj->esi", refmat, relative)
    return value.reshape(d.nenv, len(layout.address))


def run(m: Model, d: Data) -> Data:
    """Replace only this family's sensor slots, preserving all input arrays."""
    if m.opt.disableflags & DisableBit.SENSOR:
        return d
    if m.opt.enableflags & EnableBit.SLEEP:
        raise NotImplementedError("sensor_vel_frame: enableflags SLEEP")
    return run_family(m, d, 2, {kind: _sensor for kind in _TYPES})
