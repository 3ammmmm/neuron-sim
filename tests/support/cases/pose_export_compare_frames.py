"""Deterministic motion inputs and independent MuJoCo endpoint records."""

from dataclasses import dataclass
from typing import NamedTuple

import mujoco
import numpy as np

from tests.support.cases.pose_export_step_reference import KINDS, RESET_STEP, initial_state, scene


class Object(NamedTuple):
    index: int
    kind: str
    model_id: int
    name: str
    body_id: int
    visible: bool


@dataclass(frozen=True)
class Publication:
    objects: tuple[Object, ...]
    generation: np.ndarray
    frame: np.ndarray
    updated: np.ndarray
    time: np.ndarray
    xpos: np.ndarray
    xmat: np.ndarray


@dataclass(frozen=True)
class Event:
    """Inputs in physical row order (reset: reset_ids only); output in env_ids order."""

    action: str
    qpos: np.ndarray
    qvel: np.ndarray
    reset_ids: np.ndarray
    env_ids: np.ndarray
    expected: Publication


@dataclass(frozen=True)
class Case:
    model: mujoco.MjModel
    keys: tuple[tuple[str, int], ...]
    events: tuple[Event, ...]


def _objects(model, reorder):
    objects = []
    for kind in KINDS:
        for model_id in range(getattr(model, 'n' + kind)):
            obj = getattr(model, kind)(model_id)
            body_id = model_id if kind == 'body' else int(obj.bodyid[0])
            objects.append(Object(len(objects), kind, model_id, obj.name, body_id, True))
    if reorder:
        objects = objects[::-2] + objects[-2::-2]
    return tuple(objects)


def make_case(nenv=7, *, reverse=False, reorder=True):
    """Enable after initial reset, step without reloading, and reset only listed rows.

    Step inputs describe the entering state, not a second reset. All geoms in
    this scene are visible. Matrices map object-local axes into world space.
    """
    model = mujoco.MjModel.from_xml_string(scene(reverse))
    objects = _objects(model, reorder)
    order = np.argsort([model.joint(name).id for name in ('travel', 'turn', 'roll')])
    rows = np.arange(nenv)
    generation = np.zeros(nenv, np.int64)
    frame = np.zeros_like(generation)
    time = np.zeros(nenv)
    xpos = np.empty((nenv, len(objects), 3))
    xmat = np.empty((*xpos.shape, 3))
    data = mujoco.MjData(model)
    events = []

    def motion(ids, episode):
        pos, vel = initial_state(ids, episode)
        vel *= np.where(ids[:, None] % 2, -1, 1)
        return pos[:, order].astype(np.float32), vel[:, order].astype(np.float32)

    qpos, qvel = motion(rows, 0)

    def publish(action, ids):
        inputs = qpos[ids], qvel[ids]
        updated = np.zeros(nenv, bool)
        updated[ids] = True
        for row in ids:
            mujoco.mj_resetData(model, data)
            data.time = time[row]
            data.qpos[:] = qpos[row]
            data.qvel[:] = qvel[row]
            if action == 'step':
                mujoco.mj_step(model, data)
                frame[row] += 1
                time[row] = data.time
                qpos[row], qvel[row] = data.qpos, data.qvel
            mujoco.mj_forward(model, data)
            for slot, obj in enumerate(objects):
                prefix = KINDS[obj.kind]
                xpos[row, slot] = getattr(data, prefix + 'xpos')[obj.model_id]
                xmat[row, slot] = getattr(data, prefix + 'xmat')[obj.model_id].reshape(3, 3)
        env_ids = np.roll(rows, len(events))
        expected = Publication(objects, *(values[env_ids] for values in
                                          (generation, frame, updated, time, xpos, xmat)))
        events.append(Event(action, *inputs, ids.copy() if action == 'reset' else rows[:0], env_ids, expected))

    publish('enable', rows)
    for step in range(1, RESET_STEP + 3):
        publish('step', rows)
        if step == RESET_STEP:
            selected = rows[::-3]
            generation[selected] += 1
            frame[selected] = 0
            time[selected] = 0
            qpos[selected], qvel[selected] = motion(selected, 1)
            publish('reset', selected)
    return Case(model, tuple((obj.kind, obj.model_id) for obj in objects), tuple(events))
