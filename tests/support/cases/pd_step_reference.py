"""Continuous implicit PD fixtures. Targets are in actuator coordinates, not motor ctrl."""

from dataclasses import dataclass

import mujoco
import numpy as np

from neuron_sim.runtime import loader
from neuron_sim.rigid.integrators.integrate_euler import reference as integrate_euler
from neuron_sim.actuation.core.transmission import reference as transmission
from neuron_sim.actuation.pd.transmission_pd import reference as transmission_pd
from neuron_sim.rigid.core.velocity import reference as velocity


@dataclass(frozen=True)
class Action:
    target_length: np.ndarray
    target_velocity: np.ndarray
    qfrc_applied: np.ndarray


@dataclass(frozen=True)
class PDCase:
    model: mujoco.MjModel
    qpos: np.ndarray
    qvel: np.ndarray
    kp: np.ndarray
    kd: np.ndarray
    actions: tuple[Action, ...]


def pd_case(sequence='varying', nenv=129, dtype=np.float64):
    """Two motors share a frictionless slider with constant inertia."""
    model = mujoco.MjModel.from_xml_string('''<mujoco>
      <option timestep="0.0625" gravity="0 0 0" integrator="Euler"/>
      <worldbody><body>
        <joint name="slide" type="slide" axis="1 0 0"/>
        <inertial pos="0 0 0" mass="2" diaginertia="1 1 1"/>
      </body></worldbody>
      <actuator><motor joint="slide" gear="2"/><motor joint="slide" gear="-1.5"/></actuator>
    </mujoco>''')
    offset = np.arange(nenv, dtype=dtype)[:, None] / 1024
    qpos = offset - 0.0625
    qvel = 0.25 + offset
    kp = np.array([8, 4], dtype=dtype)
    kd = np.array([2, 1], dtype=dtype)
    if sequence == 'zero':
        kp.fill(0)
        kd.fill(0)
    levels = {
        'fixed': [1] * 6,
        'switch': [1, 1, 2, 2, 2, 2],
        'reverse': [1, 1, -1, -1, -1, 1],
        'varying': [1, 0.5, -1, -0.25, 1.5, -0.5],
    }['varying' if sequence == 'zero' else sequence]
    actions = []
    for level in levels:
        length = 0 if sequence == 'reverse' else level
        speed = 0 if sequence in ('fixed', 'switch') else level
        actions.append(Action(
            offset + length * np.array([0.5, -0.25], dtype=dtype),
            speed * (np.array([1.5, -1], dtype=dtype) + offset),
            offset - 0.375,
        ))
    return PDCase(model, qpos, qvel, kp, kd, tuple(actions))


def pd_step_reference(case):
    """Return step-start transmission, submitted forces and step-end state per action."""
    dtype = case.qpos.dtype
    model = loader.put_model(case.model).cast(dtype)
    data = loader.make_data(model, len(case.qpos), dtype).replace(qpos=case.qpos.copy(), qvel=case.qvel.copy())
    inertia = np.full((data.nenv, 1, 1), model.body_mass[1], dtype=dtype)
    timestep = dtype.type(model.opt.timestep)
    frames = []
    for action in case.actions:
        data = velocity.run(model, transmission.run(model, data))
        _, force, load, delta = transmission_pd.step(
            inertia, data.actuator_moment, data.actuator_length, data.actuator_velocity,
            action.target_length, action.target_velocity, case.kp, case.kd, timestep,
            qfrc_applied=action.qfrc_applied,
        )
        data = integrate_euler.run(model, data.replace(qacc=delta / timestep))
        frames.append(dict(actuator_force=force, qfrc_actuator=load, actuator_length=data.actuator_length,
                           actuator_velocity=data.actuator_velocity, qpos=data.qpos, qvel=data.qvel, time=data.time))
    return tuple(frames)
