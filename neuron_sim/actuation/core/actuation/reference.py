# Copyright 2023 DeepMind Technologies Limited
# Adapted from https://github.com/google-deepmind/mujoco; upstream terms apply to the original portions.
# Upstream files: mjx/mujoco/mjx/_src/forward.py (MuJoCo 4.1.0).
# Changes: JAX -> NumPy, batched arrays, static loops.
"""Batched scalar actuator dynamics, forces and joint projection."""

import numpy as np

from neuron_sim.actuation.core.actuation.static import BINDING as BINDING
from neuron_sim.actuation.core.actuation.static import tables
from neuron_sim.actuation.core.actuation_muscle import muscle_bias, muscle_dynamics, muscle_gain
from neuron_sim.types import BiasType, Data, DisableBit, DynType, GainType, Model


def _wrap_setpoint(u, length, period):
    error = u - length
    ratio = error / np.where(period > 0, period, 1)
    rounded = np.sign(ratio) * np.floor(np.abs(ratio) + 0.5)
    return np.where(period > 0, u - period * rounded, u)


def run(m: Model, d: Data) -> Data:
    m = m.cast(d.dtype)
    groups = tables(m)
    force = np.zeros_like(d.actuator_force)
    qfrc = np.zeros_like(d.qfrc_actuator)
    if not m.nactuator or m.opt.disableflags & DisableBit.ACTUATION:
        return d.replace(act_dot=d.act_dot.copy(), actuator_force=force, qfrc_actuator=qfrc)

    ctrl = d.ctrl.copy()
    if not m.opt.disableflags & DisableBit.CLAMPCTRL:
        indices = groups["ctrl_limit"]
        adr = m.actuator_ctrladr[indices]
        ctrl[:, adr] = np.clip(ctrl[:, adr], *m.actuator_ctrlrange[indices].T)
    bad = np.any(~np.isfinite(ctrl) | (np.abs(ctrl) > 1e10), axis=1)
    ctrl[bad] = 0
    act_dot = np.zeros_like(d.act_dot)
    for typ, indices in groups["dyn"]:
        if typ == DynType.NONE:
            continue
        adr = m.actuator_actadr[indices]
        value = ctrl[:, m.actuator_ctrladr[indices]]
        if typ in (DynType.FILTER, DynType.FILTEREXACT):
            value = (_wrap_setpoint(value, d.act[:, adr], groups["period"][indices]) - d.act[:, adr])
            value /= np.maximum(m.actuator_dynprm[indices, 0], 1e-15)
        elif typ == DynType.MUSCLE:
            value = muscle_dynamics(value, d.act[:, adr], m.actuator_dynprm[indices])
        act_dot[:, adr] = value

    input_value = ctrl[:, m.actuator_ctrladr].copy()
    indices = groups["state"]
    input_value[:, indices] = d.act[:, m.actuator_actadr[indices]]
    for typ, indices in groups["early_dyn"]:
        if not len(indices):
            continue
        adr = m.actuator_actadr[indices]
        step = m.opt.timestep
        if typ == DynType.FILTEREXACT:
            tau = np.maximum(m.actuator_dynprm[indices, 0], 1e-15)
            step = tau * (1 - np.exp(-m.opt.timestep / tau))
        value = d.act[:, adr] + act_dot[:, adr] * step
        value = np.where(m.actuator_actlimited[indices],
                         np.clip(value, *m.actuator_actrange[indices].T), value)
        input_value[:, indices] = value
    input_value = _wrap_setpoint(input_value, d.actuator_length[:, m.actuator_outadr], groups["period"])
    for typ, indices in groups["gain"]:
        out = m.actuator_outadr[indices]
        prm = m.actuator_gainprm[indices]
        gain = prm[:, 0]
        if typ == GainType.AFFINE:
            gain = gain + prm[:, 1] * d.actuator_length[:, out] + prm[:, 2] * d.actuator_velocity[:, out]
        elif typ == GainType.MUSCLE:
            gain = muscle_gain(d.actuator_length[:, out], d.actuator_velocity[:, out],
                               m.actuator_lengthrange[out], m.actuator_acc0[out], prm)
        force[:, out] = gain * input_value[:, indices]
    for typ, indices in groups["bias"]:
        out = m.actuator_outadr[indices]
        prm = m.actuator_biasprm[indices]
        if typ == BiasType.AFFINE:
            force[:, out] += prm[:, 0] + prm[:, 1] * d.actuator_length[:, out] + prm[:, 2] * d.actuator_velocity[:, out]
        elif typ == BiasType.MUSCLE:
            force[:, out] += muscle_bias(d.actuator_length[:, out], m.actuator_lengthrange[out],
                                         m.actuator_acc0[out], prm)
    force[:, m.actuator_outadr[groups["disabled"]]] = 0

    _tendon_limits(m, groups, d, force)
    _force_limits(m, groups, force)
    qfrc = _joint_load(m, groups, d, force, d.actuator_moment)
    return d.replace(act_dot=act_dot, actuator_force=force, qfrc_actuator=qfrc)


def _tendon_limits(m, groups, d, force):
    """Scale, in place, the forces of actuators on a force-limited tendon so the tendon total is in range."""
    indices, tendon_id = groups["tendon"], groups["tendon_id"]
    total = np.zeros((m.ntendon, d.nenv), dtype=d.dtype)
    np.add.at(total, tendon_id, force[:, m.actuator_outadr[indices]].T)
    total = total[tendon_id].T
    clipped = np.clip(total, *m.tendon_actfrcrange[tendon_id].T)
    scale = np.ones_like(total)
    np.divide(clipped, total, out=scale, where=total != 0)
    force[:, m.actuator_outadr[indices]] *= scale


def _force_limits(m, groups, force):
    """Clip, in place, the forces of force-limited actuators to their ``forcerange``."""
    indices = groups["force_limit"]
    out = m.actuator_outadr[indices]
    force[:, out] = np.clip(force[:, out], *m.actuator_forcerange[indices].T)


def _joint_load(m, groups, d, force, moment):
    """Joint loads of ``force`` through ``moment``, with gravity compensation and joint force limits."""
    qfrc = np.einsum("euv,eu->ev", moment, force)
    if groups["has_gravcomp"] and not m.opt.disableflags & DisableBit.GRAVITY and np.any(m.opt.gravity):
        qfrc += d.qfrc_gravcomp * groups["gravcomp"]
    indices = groups["joint_limit"]
    adr = m.jnt_dofadr[indices]
    qfrc[:, adr] = np.clip(qfrc[:, adr], *m.jnt_actfrcrange[indices].T)
    return qfrc


def transmit(m: Model, d: Data, force, moment=None, *, forcerange=False):
    """Send actuator forces through the transmission as ``run`` does after its force law.

    ``force`` is (nenv, nu) and is not written. With ``forcerange=True`` the forces of actuators in a
    group turned off by ``opt.disableactuator`` are first set to zero, as in ``run``. Forces of actuators
    on a force-limited tendon are scaled so the tendon total stays in ``actfrcrange``. With
    ``forcerange=True`` the forces of force-limited actuators are then clipped to their ``forcerange``,
    exactly as in ``run``; the default leaves them as given. Joint loads are
    ``moment^T force`` (``moment`` defaults to ``d.actuator_moment``) plus gravity compensation, clipped
    to the joints' ``actfrcrange``. Returns ``(actuator_force, qfrc_actuator)``; both are zero when the
    model has no actuators or actuation is disabled.
    """
    m = m.cast(d.dtype)
    force = np.array(force, dtype=d.actuator_force.dtype)
    if not m.nactuator or m.opt.disableflags & DisableBit.ACTUATION:
        return np.zeros_like(force), np.zeros_like(d.qfrc_actuator)
    groups = tables(m)
    if forcerange:
        force[:, m.actuator_outadr[groups["disabled"]]] = 0
    _tendon_limits(m, groups, d, force)
    if forcerange:
        _force_limits(m, groups, force)
    return force, _joint_load(m, groups, d, force, d.actuator_moment if moment is None else moment)
