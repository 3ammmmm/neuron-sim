# Copyright 2025 DeepMind Technologies Limited
# Adapted from https://github.com/google-deepmind/mujoco; upstream terms apply to the original portions.
# Upstream files: mjx/mujoco/mjx/_src/derivative.py (MuJoCo 4.1.0).
# Changes: C sparsity and clamping.
"""Velocity derivatives retained by C's implicitfast, in D CSR storage."""

import numpy as np

from neuron_sim.ops.operator import Operator
from neuron_sim.rigid.integrators.integrate_implicit.static import implicit_tables
from neuron_sim.types import BiasType, Data, DisableBit, DynType, GainType, Model

OPERATOR = Operator(
    name="deriv",
    summary="Actuator and damping velocity derivatives kept by implicitfast, in D CSR storage.",
    reference=("deriv_smooth_vel",),
    kernel=(),
    static=(),
    host=(),
    device_entry=None,
    status="chip",
    internal=True,
)


def deriv_smooth_vel(m: Model, d: Data) -> np.ndarray:
    """Return (nenv, nD), omitting the global RNE velocity derivative."""
    rows, diagonal, actuators, _ = implicit_tables(m)
    cols = m.D_colind
    qDeriv = np.zeros((d.nenv, m.nD), dtype=d.dtype)
    timestep = d.dtype.type(m.opt.timestep)
    for actuator, outputs, joint, tendon in actuators:
        bias = m.actuator_biasprm[actuator, 2] if m.actuator_biastype[actuator] == BiasType.AFFINE else 0
        gain = m.actuator_gainprm[actuator, 2] if m.actuator_gaintype[actuator] == GainType.AFFINE else 0
        velocity = np.full(d.nenv, bias, dtype=d.dtype)
        if gain != 0:
            if m.actuator_dyntype[actuator] == DynType.NONE:
                ctrladr = m.actuator_ctrladr[actuator]
                value = d.ctrl[:, ctrladr]
                if not m.opt.disableflags & DisableBit.CLAMPCTRL and m.actuator_ctrllimited[ctrladr]:
                    value = np.clip(value, *m.actuator_ctrlrange[ctrladr])
            else:
                actadr = m.actuator_actadr[actuator] + m.actuator_actnum[actuator] - 1
                value = d.act[:, actadr]
                if m.actuator_actearly[actuator]:
                    step = timestep
                    if m.actuator_dyntype[actuator] == DynType.FILTEREXACT:
                        tau = np.maximum(m.actuator_dynprm[actuator, 0], d.dtype.type(1e-15))
                        step = tau * (1 - np.exp(-timestep / tau))
                    value = value + step * d.act_dot[:, actadr]
                    if m.actuator_actlimited[actuator]:
                        value = np.clip(value, *m.actuator_actrange[actuator])
            velocity += gain * value
        enabled = np.ones(d.nenv, dtype=bool)
        if m.actuator_forcelimited[actuator]:
            force = d.actuator_force[:, outputs[0]]
            lower, upper = m.actuator_forcerange[actuator]
            enabled &= (force > lower) & (force < upper)
        if joint >= 0:
            force = d.qfrc_actuator[:, m.jnt_dofadr[joint]]
            lower, upper = m.jnt_actfrcrange[joint]
            enabled &= (force > lower) & (force < upper)
        if tendon is not None:
            target, force_outputs = tendon
            force = np.sum(d.actuator_force[:, force_outputs], axis=-1)
            lower, upper = m.tendon_actfrcrange[target]
            # Relative rounding tolerance of the proportional force scaling; float32 needs a wider one.
            tolerance = d.dtype.type(1e-5 if d.dtype == np.float32 else 1e-10)
            enabled &= (force > lower + tolerance * abs(lower)) & (force < upper - tolerance * abs(upper))
        moment = d.actuator_moment[:, outputs]
        qDeriv += np.einsum("eui,e,eui->ei", moment[:, :, rows], velocity * enabled, moment[:, :, cols])
    if not m.opt.disableflags & DisableBit.DAMPER:
        qDeriv[:, diagonal] -= m.dof_damping
        qDeriv -= np.einsum("eti,t,eti->ei", d.ten_J[:, :, rows], m.tendon_damping, d.ten_J[:, :, cols])
    return qDeriv
