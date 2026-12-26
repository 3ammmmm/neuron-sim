"""Replayable Euler batches with explicit resets after the terminal observation."""

from dataclasses import dataclass

import mujoco
import numpy as np

XML = '''<mujoco>
  <option timestep="0.0078125" gravity="0 0 0" integrator="Euler"/>
  <worldbody><body>
    <joint name="slide" type="slide"/>
    <inertial mass="1" pos="0 0 0" diaginertia="1 1 1"/>
  </body></worldbody>
  <actuator>
    <position joint="slide" kp="4"/>
    <general joint="slide" dyntype="filter" dynprm="0.03125" ctrlrange="-1 1"/>
    <velocity joint="slide" kv="2"/>
  </actuator>
</mujoco>'''
STATE = ('qpos', 'qvel', 'act', 'qacc_warmstart', 'time')
DRIVE = ('act_dot', 'actuator_force', 'qfrc_actuator')
FIELDS = (*STATE, 'ctrl', *DRIVE)


@dataclass(frozen=True)
class Frame:
    action: np.ndarray
    entry: dict
    terminal: dict
    elapsed: np.ndarray
    reset: dict
    after: dict
    generation: np.ndarray


def _snapshot(rows):
    return {name: np.stack([getattr(row, name) for row in rows]) for name in FIELDS}


def action_reset_joint_reference(nenv, selections, dtype, forward=False):
    """Columns are position target, raw filter command and velocity target.

    Each selection requests a pulse on that frame, between a warmup and two
    continuation steps. Terminate on a positive activation slope above 20.
    With ``forward`` the reset rows also run ``mj_forward`` after their new
    qpos and qvel are set, as GymBatch recomputes the rows it resets: their
    drive fields (``actuator_force``, ``qfrc_actuator``, ``act_dot``) then
    describe the new state instead of the zeros of ``mj_resetData``.
    """
    model = mujoco.MjModel.from_xml_string(XML)
    rows = [mujoco.MjData(model) for _ in range(nenv)]
    offset = np.arange(nenv, dtype=dtype) / 4096
    elapsed = np.zeros(nenv, np.int64)
    generation = np.zeros_like(elapsed)
    frames = []
    for index, selection in enumerate(([], *selections, [], [])):
        ids = np.array(selection, dtype=np.intp)
        level = (-1)**index * (index + 1) / 16
        drive = (-1)**index * (.125 - offset)
        action = np.stack((level + offset, drive, offset - level / 2), axis=1)
        action[ids, 1] = 2 + offset[ids]
        if index == len(selections) + 2:
            action.fill(0)
        for row, command in zip(rows, action, strict=True):
            row.ctrl[:] = command
        entry = _snapshot(rows)
        for row in rows:
            mujoco.mj_step(model, row)
        elapsed += 1
        terminal = _snapshot(rows)
        steps = elapsed.copy()
        reset = dict(env_ids=ids, qpos=(offset[ids, None] - level), qvel=(offset[ids, None] + level))
        for slot, env in enumerate(ids):
            mujoco.mj_resetData(model, rows[env])
            rows[env].qpos[:] = reset['qpos'][slot]
            rows[env].qvel[:] = reset['qvel'][slot]
            if forward:
                mujoco.mj_forward(model, rows[env])
        elapsed[ids] = 0
        generation[ids] += 1
        frames.append(Frame(action, entry, terminal, steps, reset, _snapshot(rows), generation.copy()))
    return tuple(frames)
