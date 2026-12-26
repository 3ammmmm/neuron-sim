"""USD inputs and continuous MuJoCo references from hand-authored MJCF."""

from dataclasses import dataclass

import mujoco
import numpy as np

from tests.io.usd.test_usd_step_extension_behaviour import BASE, GUIDE, LIMITED, SLIDER, XML

SCENES = {
    'guide': (BASE + LIMITED, XML.format(GUIDE)),
    'slider': (BASE + SLIDER[:-1] + ' float physics:lowerLimit = 1 float physics:upperLimit = 40 }',
               XML.format('<joint type="slide" axis="0 0 1" range=".01 .4"/>')),
}


@dataclass
class LadderFrames:
    """Environment first. Input, force and acceleration at k advance state k to k+1."""

    qfrc_applied: np.ndarray
    qfrc_constraint: np.ndarray
    qacc: np.ndarray
    qpos: np.ndarray
    qvel: np.ndarray
    time: np.ndarray


def compare_frames(scene, nenv, seed=1208):
    """Start at rest, then drive Z and Y in opposite directions across both stops."""
    model = mujoco.MjModel.from_xml_string(SCENES[scene][1])
    data = mujoco.MjData(model)
    direction = np.repeat([1, -1, 1], 24)
    scale = np.random.default_rng(seed).uniform(.95, 1.05, (nenv, len(direction), model.nv))
    applied = np.zeros((nenv, len(direction) + 2, model.nv), dtype=np.float32)
    applied[:, 2:] = scale * direction[:, None] * [120., -8.][:model.nv]
    applied[:, 2:, 0] += 16.
    nstep = applied.shape[1]
    force = np.empty(applied.shape)
    acc = np.empty_like(force)
    pos = np.empty((nenv, nstep + 1, model.nq))
    vel = np.empty((nenv, nstep + 1, model.nv))
    time = np.empty((nenv, nstep + 1))
    for env, inputs in enumerate(applied):
        mujoco.mj_resetData(model, data)
        pos[env, 0], vel[env, 0], time[env, 0] = data.qpos, data.qvel, data.time
        for step, command in enumerate(inputs):
            data.qfrc_applied[:] = command
            mujoco.mj_step(model, data)
            force[env, step] = data.qfrc_constraint
            acc[env, step] = data.qacc
            pos[env, step + 1] = data.qpos
            vel[env, step + 1] = data.qvel
            time[env, step + 1] = data.time
    return LadderFrames(applied, force, acc, pos, vel, time)
