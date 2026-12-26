# Copyright 2023 DeepMind Technologies Limited
# Adapted from https://github.com/google-deepmind/mujoco; upstream terms apply to the original portions.
# Upstream files: mjx/mujoco/mjx/_src/smooth.py, src/engine/engine_core_smooth.c (MuJoCo 4.1.0).
# Changes: JAX -> NumPy, explicit environment axis, static loops. C -> NumPy, light modes and degenerate normalization.
"""Camera and light world frames, grouped by their static model modes."""

import numpy as np

from neuron_sim.rigid.core.camlight.static import BINDING as BINDING
from neuron_sim.rigid.core.camlight.static import mode_groups
from neuron_sim.primitives.vector_math import reference as _math
from neuron_sim.types import CamLightType, Data, EnableBit, Model


def run(m: Model, d: Data) -> Data:
    """Compute mj_camlight without changing the input Data or its arrays."""
    if m.opt.enableflags & EnableBit.SLEEP:
        raise NotImplementedError("camlight: enableflags SLEEP (awake-body filtering)")

    outputs = {}
    for kind, count in (("cam", m.ncam), ("light", m.nlight)):
        positions = np.empty((d.nenv, count, 3), dtype=d.dtype)
        orientations = np.empty((d.nenv, count, 3, 3) if kind == "cam" else (d.nenv, count, 3), dtype=d.dtype)
        for mode, ids, bodies, targets in mode_groups(m, kind):
            if mode in (CamLightType.TRACK, CamLightType.TRACKCOM):
                if mode == CamLightType.TRACK:
                    positions[:, ids] = d.xpos[:, bodies] + getattr(m, f"{kind}_pos0")[ids]
                else:
                    positions[:, ids] = d.subtree_com[:, bodies] + getattr(m, f"{kind}_poscom0")[ids]
                if kind == "cam":
                    orientations[:, ids] = m.cam_mat0[ids].reshape(-1, 3, 3)
                else:
                    orientations[:, ids] = _math.normalize(m.light_dir0[ids])
                continue

            position = d.xpos[:, bodies] + np.einsum(
                "egij,gj->egi", d.xmat[:, bodies], getattr(m, f"{kind}_pos")[ids]
            )
            positions[:, ids] = position
            if mode == CamLightType.FIXED:
                if kind == "cam":
                    orientations[:, ids] = _math.quat_to_mat(_math.quat_mul(d.xquat[:, bodies], m.cam_quat[ids]))
                else:
                    orientations[:, ids] = _math.normalize(_math.rotate(m.light_dir[ids], d.xquat[:, bodies]))
                continue

            target = d.xpos[:, targets] if mode == CamLightType.TARGETBODY else d.subtree_com[:, targets]
            if kind == "light":
                orientations[:, ids] = _math.normalize(target - position)
            else:
                zaxis = _math.normalize(position - target)
                up = np.asarray([0, 0, 1], dtype=d.dtype)
                xaxis = _math.normalize(np.cross(up, zaxis))
                yaxis = _math.normalize(np.cross(zaxis, xaxis))
                orientations[:, ids] = np.stack((xaxis, yaxis, zaxis), axis=-1)
        outputs[f"{kind}_xpos"] = positions
        outputs["cam_xmat" if kind == "cam" else "light_xdir"] = orientations
    return d.replace(**outputs)
