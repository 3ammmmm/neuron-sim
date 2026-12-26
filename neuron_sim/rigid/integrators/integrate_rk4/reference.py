# Copyright 2023 DeepMind Technologies Limited
# Adapted from https://github.com/google-deepmind/mujoco; upstream terms apply to the original portions.
# Upstream files: mjx/mujoco/mjx/_src/forward.py (MuJoCo 4.1.0).
# Changes: batched stages and injected forward.
"""Fourth-order Runge-Kutta integration on the joint configuration manifold."""

from neuron_sim.rigid.integrators.integrate_euler.static import integration_tables
from neuron_sim.rigid.integrators.integrate_rk4.static import BINDING as BINDING
from neuron_sim.rigid.integrators.integrate_rk4.static import advance_tables, stage_model
from neuron_sim.primitives.vector_math import reference as _math
from neuron_sim.actuation.core.actuation.reference import _wrap_setpoint
from neuron_sim.rigid.integrators.integrate_euler.reference import advance
from neuron_sim.types import Data, Model


def run(m: Model, d: Data, *, forward) -> Data:
    """Start from an evaluated state and solve the remaining three stages."""
    scalar, projection = advance_tables(m)
    dynamics = stage_model(m)
    joints, _, _ = integration_tables(scalar)
    timestep = d.dtype.type(m.opt.timestep)
    stage = d
    rate = d.qvel
    sixth = d.dtype.type(1 / 6)
    qvel, qacc, act_dot = sixth * rate, sixth * d.qacc, sixth * d.act_dot
    for fraction, weight in ((0.5, 1 / 3), (0.5, 1 / 3), (1.0, 1 / 6)):
        delta = fraction * rate
        position = d.qpos.copy()
        velocity = d.qvel + timestep * (fraction * stage.qacc)
        rate = velocity.copy()
        for linear, dofs, quaternion, angular in joints:
            position[:, linear] += timestep * delta[:, dofs]
            if angular.size:
                position[:, quaternion] = _math.quat_integrate(d.qpos[:, quaternion], delta[:, angular], timestep)
                rate[:, angular] = _math.deriv_expmap(timestep * delta[:, angular], velocity[:, angular])
        state = stage.replace(qpos=position, qvel=velocity, time=d.time + fraction * timestep,
                              act=d.act + timestep * (fraction * stage.act_dot))
        try:
            stage = forward(dynamics, state)
        except AttributeError as error:
            module = getattr(error.obj, "__name__", "")
            parts = module.split(".")
            unit = parts[-2] if parts[-1] == "reference" and len(parts) > 1 else parts[-1]
            if error.name != "candidates" or not unit.startswith("narrowphase_"):
                raise
            raise NotImplementedError(f"integrate_rk4: forward requires {module}.candidates") from error
        qvel += weight * rate
        qacc += weight * stage.qacc
        act_dot += weight * stage.act_dot

    base = stage.replace(qpos=d.qpos, qvel=d.qvel, act=d.act, time=d.time, sensordata=d.sensordata,
                         cacc=d.cacc, cfrc_int=d.cfrc_int, cfrc_ext=d.cfrc_ext,
                         subtree_linvel=d.subtree_linvel, subtree_angmom=d.subtree_angmom)
    result = advance(scalar, base, qacc, act_dot, qvel)
    if projection is not None:
        addresses, outputs, period = projection
        act = result.act.copy()
        act[:, addresses] = _wrap_setpoint(act[:, addresses], d.actuator_length[:, outputs], period)
        result = result.replace(act=act, actuator_length=d.actuator_length)
    return result.replace(qacc=qacc)
