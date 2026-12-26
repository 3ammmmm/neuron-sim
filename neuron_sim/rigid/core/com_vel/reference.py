# Copyright 2023 DeepMind Technologies Limited
# Adapted from https://github.com/google-deepmind/mujoco; upstream terms apply to the original portions.
# Upstream files: mjx/mujoco/mjx/_src/smooth.py (MuJoCo 4.1.0).
# Changes: JAX -> NumPy, environment axis, static loops.
"""Body spatial velocities and time derivatives of motion DoFs."""

import numpy as np

from neuron_sim.rigid.core.com_vel.static import BINDING as BINDING
from neuron_sim.rigid.core.com_vel.static import velocity_groups
from neuron_sim.primitives.vector_math import reference as _math
from neuron_sim.primitives import scan as _scan
from neuron_sim.types import Data, EnableBit, JointType, Model


def run(m: Model, d: Data) -> Data:
    if m.opt.enableflags & EnableBit.SLEEP:
        raise NotImplementedError("com_vel enableflags SLEEP")
    groups = velocity_groups(m)
    cdof_dot = np.zeros_like(d.cdof)

    def forward(body_ids, carry):
        velocity = (
            np.zeros((d.nenv, len(body_ids), 6), dtype=d.dtype) if carry is None else np.moveaxis(carry, 0, 1).copy()
        )
        for local_ids, joints in groups[int(body_ids[0])]:
            cvel = velocity[:, local_ids].copy()
            for joint_type, dofs in joints:
                if joint_type == JointType.FREE:
                    translations = dofs[:, :3]
                    cvel += np.sum(d.cdof[:, translations] * d.qvel[:, translations, None], axis=2)
                    dofs = dofs[:, 3:]
                cdof_dot[:, dofs] = _math.motion_cross(cvel[:, :, None, :], d.cdof[:, dofs])
                cvel += np.sum(d.cdof[:, dofs] * d.qvel[:, dofs, None], axis=2)
            velocity[:, local_ids] = cvel
        return np.moveaxis(velocity, 0, 1)

    cvel = np.moveaxis(_scan.sweep_down(m, forward), 0, 1)
    return d.replace(cvel=cvel, cdof_dot=cdof_dot)
