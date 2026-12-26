# Copyright 2023 DeepMind Technologies Limited
# Adapted from https://github.com/google-deepmind/mujoco; upstream terms apply to the original portions.
# Upstream files: mjx/mujoco/mjx/_src/forward.py (MuJoCo 4.1.0).
# Changes: batched NumPy and cached static groups.
"""Semi-implicit Euler integration with implicit diagonal DoF damping."""

import numpy as np

from neuron_sim.rigid.core.factor_m.static import diagonal_addresses
from neuron_sim.rigid.integrators.integrate_euler.static import BINDING as BINDING
from neuron_sim.rigid.integrators.integrate_euler.static import integration_tables
from neuron_sim.primitives.vector_math import reference as _math
from neuron_sim.rigid.core.factor_m import reference as factor_m
from neuron_sim.rigid.core.solve_m import reference as solve_m
from neuron_sim.types import Data, DynType, Model


def advance(m: Model, d: Data, qacc: np.ndarray, act_dot: np.ndarray, qvel=None) -> Data:
    """Advance state; optional qvel overrides position integration only."""
    joints, activations, _ = integration_tables(m)
    timestep = d.dtype.type(m.opt.timestep)
    act = d.act.copy()
    for kind, limited, disabled, addresses, owners in activations:
        derivative = np.zeros_like(act_dot[:, addresses]) if disabled else act_dot[:, addresses]
        if kind == DynType.FILTEREXACT:
            tau = np.maximum(m.actuator_dynprm[owners, 0], d.dtype.type(1e-15))
            act[:, addresses] += derivative * tau * (1 - np.exp(-timestep / tau))
        else:
            act[:, addresses] += derivative * timestep
        if limited:
            act[:, addresses] = np.clip(act[:, addresses], m.actuator_actrange[owners, 0],
                                        m.actuator_actrange[owners, 1])
    velocity = d.qvel + timestep * qacc
    position_velocity = velocity if qvel is None else qvel
    qpos = d.qpos.copy()
    for position, velocity_indices, quaternion, angular in joints:
        qpos[:, position] += timestep * position_velocity[:, velocity_indices]
        qpos[:, quaternion] = _math.quat_integrate(qpos[:, quaternion], position_velocity[:, angular], timestep)
    return d.replace(qpos=qpos, qvel=velocity, act=act, time=d.time + timestep, qacc_warmstart=d.qacc.copy())


def run(m: Model, d: Data) -> Data:
    """Integrate one step without modifying input state or inertia factors."""
    _, _, damping = integration_tables(m)
    qacc = d.qacc
    if damping:
        inertia = d.M.copy()
        inertia[:, diagonal_addresses(m)] += d.dtype.type(m.opt.timestep) * m.dof_damping
        qLD, qLDiagInv = factor_m.factor(m, inertia)
        qacc = solve_m.solve(m, qLD, qLDiagInv, d.qfrc_smooth + d.qfrc_constraint)
    return advance(m, d, qacc, d.act_dot)
