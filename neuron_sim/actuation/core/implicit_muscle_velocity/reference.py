# Copyright 2022 DeepMind Technologies Limited
# Adapted from https://github.com/google-deepmind/mujoco; upstream terms apply to the original portions.
# Upstream files: src/engine/engine_derivative.c (MuJoCo 4.1.0).
# Changes: batched dense muscle contribution.
"""Muscle gain contribution only, independent of the implicitfast entry point."""

import numpy as np

from neuron_sim.actuation.core.implicit_muscle_velocity.static import muscle_tables
from neuron_sim.actuation.core.actuation_muscle import muscle_gain
from neuron_sim.types import BiasType, Data, DisableBit, DynType, Model


def muscle_gain_vel(length, vel, lengthrange, acc0, prm):
    """Velocity derivative before activation, with the same layout as muscle_gain."""
    peak = muscle_gain(length, np.zeros_like(vel), lengthrange, acc0, prm)
    optimum = (lengthrange[..., 1] - lengthrange[..., 0]) / np.maximum(1e-15, prm[..., 1] - prm[..., 0])
    scale = np.maximum(1e-15, optimum * prm[..., 6])
    velocity = vel / scale
    threshold = prm[..., 8] - 1
    slope = np.where(velocity <= threshold, (2 * threshold - 2 * velocity) / np.maximum(1e-15, threshold), 0)
    slope = np.where(velocity <= 0, 2 * velocity + 2, slope)
    return peak * np.where(velocity <= -1, 0, slope) / scale


def _input(m, d, index):
    if m.actuator_dyntype[index] == DynType.NONE:
        adr = m.actuator_ctrladr[index]
        value = d.ctrl[:, adr]
        if not m.opt.disableflags & DisableBit.CLAMPCTRL and m.actuator_ctrllimited[adr]:
            value = np.clip(value, *m.actuator_ctrlrange[adr])
        return value
    adr = m.actuator_actadr[index]
    value = d.act[:, adr]
    if m.actuator_actearly[index]:
        step = d.dtype.type(m.opt.timestep)
        if m.actuator_dyntype[index] == DynType.FILTEREXACT:
            tau = np.maximum(m.actuator_dynprm[index, 0], 1e-15)
            step = tau * (1 - np.exp(-step / tau))
        value = value + step * d.act_dot[:, adr]
        if m.actuator_actlimited[index]:
            value = np.clip(value, *m.actuator_actrange[index])
    return value


def run(m: Model, d: Data) -> tuple[np.ndarray, np.ndarray]:
    """Return post-actuation force slopes (env, output) and dense dQ/dv (env, nv, nv)."""
    m = m.cast(d.dtype)
    slopes = np.zeros_like(d.actuator_force)
    matrix = np.zeros((d.nenv, m.nv, m.nv), dtype=d.dtype)
    for index, out, joint, tendon in muscle_tables(m):
        gain = muscle_gain_vel(d.actuator_length[:, out], d.actuator_velocity[:, out],
                               m.actuator_lengthrange[out], m.actuator_acc0[out], m.actuator_gainprm[index])
        slope = gain * _input(m, d, index)
        if m.actuator_biastype[index] == BiasType.AFFINE:
            slope += m.actuator_biasprm[index, 2]
        if m.actuator_forcelimited[index]:
            force = d.actuator_force[:, out]
            lower, upper = m.actuator_forcerange[index]
            slope[(force <= lower) | (force >= upper)] = 0
        if joint is not None:
            force = d.qfrc_actuator[:, m.jnt_dofadr[joint]]
            lower, upper = m.jnt_actfrcrange[joint]
            slope[(force <= lower) | (force >= upper)] = 0
        if tendon is not None:
            target, outputs = tendon
            force = d.actuator_force[:, outputs].sum(axis=1)
            lower, upper = m.tendon_actfrcrange[target]
            tol = 1e-5 if d.dtype == np.float32 else 1e-10
            slope[(force <= lower + tol * abs(lower)) | (force >= upper - tol * abs(upper))] = 0
        slopes[:, out] = slope
        moment = d.actuator_moment[:, out]
        matrix += np.einsum("ei,e,ej->eij", moment, slope, moment)
    return slopes, matrix
