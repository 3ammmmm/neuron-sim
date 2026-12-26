"""Deterministic inputs and independent per-row MuJoCo snapshots.

These scenarios exercise only the unconstrained Euler reference plan on cpu.
"""

from dataclasses import dataclass

import mujoco
import numpy as np

FIELDS = ("qpos", "qvel", "ctrl", "time")


def slide_model():
    return mujoco.MjModel.from_xml_string("""
    <mujoco>
      <option timestep="0.125" gravity="0 0 0" integrator="Euler"><flag constraint="disable"/></option>
      <worldbody><body>
        <joint name="x" type="slide" axis="1 0 0"/>
        <joint name="y" type="slide" axis="0 1 0"/>
        <geom type="sphere" size="0.1" mass="1"/>
      </body></worldbody>
      <actuator><motor joint="x"/><motor joint="y"/></actuator>
      <keyframe><key time="2" qpos="-2 3" qvel="0 -0.5" ctrl="-1 0.5"/></keyframe>
    </mujoco>""")


@dataclass(frozen=True)
class Reset:
    ids: np.ndarray | None
    overrides: dict


def episode_events(nenv, seed):
    """Replayable eight-step script; reset requests never depend on reported flags."""
    rng = np.random.default_rng(seed)
    rows = np.arange(nenv)
    groups = rng.permutation(rows) % 4

    def restart(ids, tick):
        selected = rows if ids is None else ids
        offset = selected + 1
        return Reset(ids, {
            "qpos": np.column_stack((offset / 16, tick - offset / 32)).astype(np.float32),
            "qvel": np.column_stack((np.zeros_like(offset), -offset / 64)).astype(np.float32),
        })

    yield restart(None, 0)
    for tick in range(1, 9):
        action = rng.integers(-8, 9, (nenv, 2)).astype(np.float32) / 8
        action[:, 0] = (groups == (tick - 1) % 4) if tick != 4 else 0
        yield action
        if tick in (1, 2, 3):
            ids = rows[groups == tick - 1][::-1]
            if ids.size:
                yield restart(ids, tick)
        elif tick == 4:
            yield Reset(rows[groups % 3 == 0][::-1], {"keyframe": 0})
        elif tick == 5:
            yield Reset(rows[:0], {})
        elif tick == 6:
            yield Reset(rows[groups != 0][::-1], {})


def reference_frames(model, nenv, events):
    """One persistent C trajectory per identity, with a separate episode clock."""
    data = [mujoco.MjData(model) for _ in range(nenv)]
    start = np.zeros(nenv, np.int64)
    tick = 0
    for event in events:
        if isinstance(event, Reset):
            ids = range(nenv) if event.ids is None else event.ids
            for index, env_id in enumerate(ids):
                row = data[env_id]
                if "keyframe" in event.overrides:
                    mujoco.mj_resetDataKeyframe(model, row, event.overrides["keyframe"])
                else:
                    mujoco.mj_resetData(model, row)
                for name in ("qpos", "qvel"):
                    if name in event.overrides:
                        getattr(row, name)[:] = event.overrides[name][index]
                start[env_id] = tick
        else:
            tick += 1
            for row, ctrl in zip(data, event, strict=True):
                row.ctrl[:] = ctrl
                mujoco.mj_step(model, row)
        state = {name: np.array([getattr(row, name) for row in data], np.float32) for name in FIELDS}
        yield event, state, tick - start
