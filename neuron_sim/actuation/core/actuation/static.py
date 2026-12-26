# Copyright 2023 DeepMind Technologies Limited
# Adapted from https://github.com/google-deepmind/mujoco; upstream terms apply to the original portions.
# Upstream files: mjx/mujoco/mjx/_src/forward.py (MuJoCo 4.1.0).
# Changes: JAX -> NumPy, batched arrays, static loops.
"""Cached scalar actuator groups, limits, and rotational periods."""

import numpy as np

from neuron_sim.types import BiasType, Binding, DynType, GainType, JointType, TrnType

STAGES = ("mj_fwdPosition", "mj_fwdVelocity")

BINDING = Binding(
    "actuation",
    reads=("ctrl", "act", "actuator_length", "actuator_velocity", "actuator_moment", "qfrc_gravcomp", "act_dot"),
    writes=("act_dot", "actuator_force", "qfrc_actuator"),
)


def _wrap_period(m):
    servo = ((m.actuator_gaintype == GainType.FIXED)
             & (m.actuator_biastype == BiasType.AFFINE)
             & np.isin(m.actuator_dyntype, (DynType.NONE, DynType.INTEGRATOR,
                                            DynType.FILTER, DynType.FILTEREXACT))
             & (m.actuator_gainprm[:, 0] == -m.actuator_biasprm[:, 1]))
    site = ((m.actuator_trntype == TrnType.SITE) & (m.actuator_trnid[:, 1] >= 0)
            & np.all(m.actuator_gear[:, :3] == 0, axis=1))
    ball = np.zeros(m.nactuator, dtype=bool)
    joint = np.flatnonzero(np.isin(m.actuator_trntype, (TrnType.JOINT, TrnType.JOINTINPARENT)))
    ball[joint] = m.jnt_type[m.actuator_trnid[joint, 0]] == JointType.BALL
    period = np.where(site, 2 * np.pi * np.linalg.norm(m.actuator_gear[:, 3:], axis=1),
                      np.where(ball, 2 * np.pi * np.linalg.norm(m.actuator_gear[:, :3], axis=1), 0))
    return np.where(servo, period, 0).astype(m.dtype)


def _build(m):
    for field, enum, allowed in (
        ("actuator_dyntype", DynType, (DynType.NONE, DynType.INTEGRATOR, DynType.FILTER,
                                      DynType.FILTEREXACT, DynType.MUSCLE)),
        ("actuator_gaintype", GainType, (GainType.FIXED, GainType.AFFINE, GainType.MUSCLE)),
        ("actuator_biastype", BiasType, (BiasType.NONE, BiasType.AFFINE, BiasType.MUSCLE)),
    ):
        for value in np.unique(getattr(m, field)):
            if value not in allowed:
                raise NotImplementedError(f"{field} {enum(value).name}")
    if np.any(m.actuator_delay):
        raise NotImplementedError("actuator_delay")
    if (np.any(m.actuator_ctrlnum != 1) or np.any(m.actuator_outnum != 1)
            or np.any(m.actuator_actnum > 1)):
        raise NotImplementedError("non-scalar actuator blocks")
    tables = {}
    for name, values in (("dyn", m.actuator_dyntype), ("gain", m.actuator_gaintype),
                         ("bias", m.actuator_biastype)):
        tables[name] = tuple((int(value), np.flatnonzero(values == value)) for value in np.unique(values))
    tables["early_dyn"] = tuple((typ, indices[m.actuator_actearly[indices].astype(bool)])
                                for typ, indices in tables["dyn"] if typ != DynType.NONE)
    for name, mask in (("state", m.actuator_actadr >= 0),
                       ("ctrl_limit", m.actuator_ctrllimited), ("force_limit", m.actuator_forcelimited),
                       ("joint_limit", m.jnt_actfrclimited)):
        tables[name] = np.flatnonzero(mask)
    tables["period"] = _wrap_period(m)
    tables["gravcomp"] = m.jnt_actgravcomp[m.dof_jntid]
    tables["has_gravcomp"] = m.ngravcomp > 0
    tables["disabled"] = np.array([
        0 <= group <= 30 and bool(m.opt.disableactuator & (1 << int(group)))
        for group in m.actuator_group
    ], dtype=bool)
    tendon = np.flatnonzero(m.actuator_trntype == TrnType.TENDON)
    tendon = tendon[m.tendon_actfrclimited[m.actuator_trnid[tendon, 0]].astype(bool)]
    tables["tendon"] = tendon
    tables["tendon_id"] = m.actuator_trnid[tendon, 0]
    for value in tables.values():
        if isinstance(value, np.ndarray):
            value.flags.writeable = False
        elif isinstance(value, tuple):
            for _, indices in value:
                indices.flags.writeable = False
    return tables


def tables(m):
    return m.cache(("actuation", "tables"), lambda: _build(m))
