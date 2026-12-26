# Copyright 2023 DeepMind Technologies Limited
# Adapted from https://github.com/google-deepmind/mujoco; upstream terms apply to the original portions.
# Upstream files: mjx/mujoco/mjx/_src/sensor.py (MuJoCo 4.1.0).
# Changes: JAX -> NumPy, explicit environment axis, static loops.
"""Acceleration and interaction-force sensors using precomputed RNE fields."""

import numpy as np

from neuron_sim.sensors.core.sensor_acc_frame.static import BINDING as BINDING
from neuron_sim.sensors.core.sensor_acc_frame.static import SENSOR_TYPES, plan
from neuron_sim.sensors.core.sensor.reference import run_family
from neuron_sim.types import Data, DisableBit, EnableBit, Model, SensorType


def _sensor(m, d, layout):
    kind = SensorType(layout.sensor_type[0])
    values = np.empty((d.nenv, len(layout.sensor_id), 3), dtype=d.dtype)
    for indices, ids, bodyid, rootid, moving, posfield in plan(m, layout):
        offset = getattr(d, posfield)[:, ids] - d.subtree_com[:, rootid]
        if kind in (SensorType.FORCE, SensorType.TORQUE):
            force = d.cfrc_int[:, bodyid]
            value = (force[..., 3:] if kind == SensorType.FORCE else
                     force[..., :3] - np.cross(offset, force[..., 3:]))
        else:
            cacc = d.cacc[:, bodyid]
            if kind == SensorType.FRAMEANGACC:
                value = cacc[..., :3]
            else:
                cvel = d.cvel[:, bodyid]
                linear = cvel[..., 3:] + np.cross(cvel[..., :3], offset)
                correction = np.cross(cvel[..., :3], linear)
                value = (cacc[..., 3:] + np.cross(cacc[..., :3], offset)
                         + np.where(moving[None, :, None], correction, 0))
        if kind in (SensorType.ACCELEROMETER, SensorType.FORCE, SensorType.TORQUE):
            value = np.einsum("esji,esj->esi", d.site_xmat[:, ids], value)
        values[:, indices] = value
    return values.reshape(d.nenv, len(layout.address))


def run(m: Model, d: Data) -> Data:
    """Replace only this family's slots; never recompute cacc or cfrc_int."""
    if m.opt.disableflags & DisableBit.SENSOR:
        return d
    if m.opt.enableflags & EnableBit.SLEEP:
        raise NotImplementedError("sensor_acc_frame: enableflags SLEEP")
    return run_family(m, d, 3, {kind: _sensor for kind in SENSOR_TYPES})
