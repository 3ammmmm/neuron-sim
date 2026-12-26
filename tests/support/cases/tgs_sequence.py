"""Rebuildable TGS frames. The integrated solve owns both pose and time."""

from dataclasses import dataclass
from functools import partial

import mujoco
import numpy as np

from neuron_sim.runtime import loader
from neuron_sim.solver.core.iterative_step_state import TGSExit
from neuron_sim.rigid.core.com_pos import reference as com_pos
from neuron_sim.rigid.core.com_vel import reference as com_vel
from neuron_sim.constraint.core.constraint_assemble import reference as constraint_assemble
from neuron_sim.contact.core.contact_assemble import reference as contact_assemble
from neuron_sim.rigid.core.kinematics import reference as kinematics
from neuron_sim.solver.tgs.tgs_integrated_solve import reference as tgs_integrated_solve
from neuron_sim.types import Data

SOURCE = '''<mujoco><option timestep=".125" gravity="0 0 0" cone="elliptic"/>
  <custom><numeric name="max_contact_points" data="1"/></custom>
  <worldbody><geom type="plane" size="2 2 .1"/>
    <body><freejoint/><geom size=".25" mass="1"/></body>
    <body pos="1 0 1"><joint name="rail" type="slide" axis="1 0 0" range="-.5 .5"/>
      <geom size=".125" mass="1" contype="0" conaffinity="0"/></body>
  </worldbody><actuator><motor joint="rail"/></actuator></mujoco>'''
OUTPUTS = ('qpos', 'qvel', 'time')
ITERATIONS = 2


@dataclass(frozen=True)
class Frame:
    inputs: dict[str, np.ndarray]
    entry: Data
    result: Data
    exit: TGSExit
    clock: np.ndarray
    contact_sum: np.ndarray
    joint_sum: np.ndarray
    response: np.ndarray
    next_inputs: dict[str, np.ndarray]


def scene(nenv, dtype):
    source = mujoco.MjModel.from_xml_string(SOURCE)
    model = loader.put_model(source).cast(np.dtype(dtype))
    snapshot = mujoco.MjData(source)
    mujoco.mj_forward(source, snapshot)
    return model, loader.put_data(source, [snapshot] * nenv, model, dtype)


def sequence(inputs, substeps, *, frames=4):
    """Frame 0 applies the supplied loads; reverse the motor, then coast twice."""
    model, data = scene(len(inputs['time']), inputs['qpos'].dtype)
    current = {name: value.copy() for name, value in inputs.items()}
    for index in range(frames):
        data = data.replace(**current)
        speed = data.qvel + model.opt.timestep * data.qfrc_applied
        speed[:, 6:] += model.opt.timestep * data.ctrl
        entry = data.replace(qvel=speed)
        for stage in (kinematics, com_pos, com_vel, contact_assemble, constraint_assemble):
            entry = stage.run(model, entry)
        data, end = tgs_integrated_solve.solve(model, entry, substeps, ITERATIONS)
        trace = end.trace
        clock = entry.time[:, None] + np.column_stack((end.entry[:, 0], end.end))
        velocity = np.concatenate((trace.angular, trace.linear), axis=-1)
        response = velocity - entry.cvel[:, :, None]
        following = {name: getattr(data, name).copy() for name in OUTPUTS}
        following['ctrl'] = -10 * inputs['ctrl'] if index == 0 else np.zeros_like(data.ctrl)
        following['qfrc_applied'] = 2.5 * inputs['qfrc_applied'] if index == 0 else np.zeros_like(data.qfrc_applied)
        yield Frame(current, entry, data, end, clock, trace.contact_impulse.cumsum(axis=2),
                    trace.joint_impulse.cumsum(axis=2), response, following)
        current = following


def _reference(inputs, substeps):
    first = next(sequence(inputs, substeps, frames=1))
    values = {name: getattr(first.result, name) for name in OUTPUTS}
    return values, {name: dict(kind='exact' if name == 'time' else 'float') for name in OUTPUTS}


def cases(capability, seed):
    """The reference is one step; sequence(inputs) supplies the full chain."""
    rng = np.random.default_rng(seed)
    for nenv in (128, 129):
        rows = np.arange(nenv)
        moving = rows % 4 != 1
        side = np.where(rows % 4 < 2, -1, 1) * moving
        qpos = np.zeros((nenv, 8), np.float32)
        qpos[:, 0] = rng.integers(-64, 65, nenv) / 256
        qpos[:, 2] = np.where(moving, .234375, .75)
        qpos[:, 3] = 1
        qpos[:, 7] = side * .515625
        qvel = np.zeros((nenv, 7), np.float32)
        qvel[:, 0] = moving * rng.integers(2, 9, nenv) / 32
        qvel[:, 2] = -.5 * moving
        qvel[:, 4] = moving * rng.integers(4, 13, nenv) / 8
        qvel[:, 6] = .375 * side
        force = np.zeros_like(qvel)
        force[:, 2] = -4 * moving
        inputs = dict(qpos=qpos, qvel=qvel, time=rows.astype(np.float32) / 8,
                      ctrl=-side[:, None].astype(np.float32), qfrc_applied=force)
        order = rng.permutation(nenv)
        if not moving[order[-1]]:
            first = np.flatnonzero(moving[order])[0]
            order[first], order[-1] = order[-1], order[first]
        batches = tuple(order[start:start + 128] for start in range(0, nenv, 128))
        for substeps in (2, 4):
            yield dict(name=f'tgs_{nenv}x{substeps}', capability=capability, source=SOURCE, nenv=nenv,
                       inputs={name: value.copy() for name, value in inputs.items()}, outputs=OUTPUTS,
                       segments=('tgs_step_entry',), models={}, substeps=substeps, iterations=ITERATIONS,
                       batches=tuple(batch.copy() for batch in batches), inverse=np.argsort(order),
                       sequence=partial(sequence, substeps=substeps), reference=partial(_reference, substeps=substeps))
