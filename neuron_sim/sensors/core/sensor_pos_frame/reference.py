# Copyright 2023 DeepMind Technologies Limited
# Adapted from https://github.com/google-deepmind/mujoco; upstream terms apply to the original portions.
# Upstream files: mjx/mujoco/mjx/_src/sensor.py (MuJoCo 4.1.0).
# Changes: JAX -> NumPy, explicit environment axis, static loops.
"""Position-stage magnetometer, camera projection and frame sensors."""

import numpy as np

from neuron_sim.sensors.core.sensor_pos_frame.static import BINDING as BINDING
from neuron_sim.sensors.core.sensor_pos_frame.static import SENSOR_TYPES as SENSOR_TYPES
from neuron_sim.sensors.core.sensor_pos_frame.static import groups
from neuron_sim.sensors.core.sensor import reference as _sensor
from neuron_sim.primitives.vector_math.reference import quat_inv, quat_mul
from neuron_sim.types import Data, DisableBit, Model, SensorType


def _frame_values(m, d, group):
    layout, kind = group.layout, group.kind
    values = np.empty((d.nenv, len(layout.sensor_id), int(layout.sensor_dim[0])), dtype=d.dtype)
    for indices, referenced in group.references:
        pos, mat, quat = _sensor.frame(m, d, layout.sensor_objtype[indices], layout.sensor_objid[indices])
        if kind == SensorType.FRAMEPOS:
            value = pos
        elif kind == SensorType.FRAMEQUAT:
            value = quat
        else:
            value = mat[..., int(kind) - int(SensorType.FRAMEXAXIS)]
        if referenced:
            refpos, refmat, refquat = _sensor.frame(
                m, d, layout.sensor_reftype[indices], layout.sensor_refid[indices]
            )
            if kind == SensorType.FRAMEQUAT:
                value = quat_mul(quat_inv(refquat), value)
            else:
                if kind == SensorType.FRAMEPOS:
                    value = value - refpos
                value = np.einsum("...ji,...j->...i", refmat, value)
        values[:, indices] = value
    return values.reshape(d.nenv, len(layout.address))


def run(m: Model, d: Data) -> Data:
    """Replace only this family's sensordata slots; all environments vectorize."""
    if m.opt.disableflags & DisableBit.SENSOR:
        return d
    for group in groups(m):
        layout, kind = group.layout, group.kind
        if kind == SensorType.MAGNETOMETER:
            values = np.einsum("...ji,j->...i", d.site_xmat[:, layout.sensor_objid], m.opt.magnetic)
        elif kind == SensorType.CAMPROJECTION:
            ids = layout.sensor_refid
            relative = d.site_xpos[:, layout.sensor_objid] - d.cam_xpos[:, ids]
            pos = np.einsum("...ji,...j->...i", d.cam_xmat[:, ids], relative)
            minimum = np.asarray(1e-15, dtype=d.dtype)
            denom = np.where(np.abs(pos[..., 2]) < minimum,
                             np.where(pos[..., 2] < 0, -minimum, minimum), pos[..., 2])
            values = pos[..., :2] / denom[..., None] * group.focal
            values[..., 0] *= -1
            values += group.center
        else:
            values = _frame_values(m, d, group)
        values = values.reshape(d.nenv, len(layout.address))
        d = _sensor.put(d, layout, _sensor.apply_cutoff(layout, values))
    return d
