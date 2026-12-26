# Copyright 2023 DeepMind Technologies Limited
# Adapted from https://github.com/google-deepmind/mujoco; upstream terms apply to the original portions.
# Upstream files: mjx/mujoco/mjx/_src/forward.py (MuJoCo 4.1.0).
# Changes: cached joint and activation groups.
"""Immutable integration tables shared with kernel builds."""

import numpy as np

from neuron_sim.types import BiasType, Binding, DisableBit, DynType, EnableBit, GainType, JointType, TrnType

BINDING = Binding(
    segment="integrate_euler",
    reads=("qpos", "qvel", "qacc", "act", "act_dot", "time", "M", "qfrc_smooth", "qfrc_constraint"),
    writes=("qpos", "qvel", "act", "time", "qacc_warmstart"),
    calls=("factor_m", "solve_m"),
)


def integration_tables(m):
    """Return joint groups, activation groups and the implicit-damping switch."""
    def freeze(values):
        array = np.asarray(values, dtype=np.int32)
        array.flags.writeable = False
        return array

    def build():
        if m.opt.enableflags & EnableBit.SLEEP:
            raise NotImplementedError("integrate_euler: enableflags SLEEP")
        for name in ("nplugin", "nflex", "nhistory"):
            if getattr(m, name):
                raise NotImplementedError(f"integrate_euler: {name}")
        joints = []
        for kind in np.unique(m.jnt_type):
            if kind not in (JointType.FREE, JointType.BALL, JointType.SLIDE, JointType.HINGE):
                raise NotImplementedError(f"integrate_euler: joint type {kind}")
            indices = np.flatnonzero(m.jnt_type == kind)
            qposadr, dofadr = m.jnt_qposadr[indices], m.jnt_dofadr[indices]
            if kind in (JointType.HINGE, JointType.SLIDE):
                position, velocity = qposadr, dofadr
                quaternion, angular = np.empty((0, 4)), np.empty((0, 3))
            else:
                if kind == JointType.FREE:
                    position = (qposadr[:, None] + np.arange(3)).ravel()
                    velocity = (dofadr[:, None] + np.arange(3)).ravel()
                    qposadr, dofadr = qposadr + 3, dofadr + 3
                else:
                    position, velocity = [], []
                quaternion = qposadr[:, None] + np.arange(4)
                angular = dofadr[:, None] + np.arange(3)
            joints.append(tuple(freeze(values) for values in (position, velocity, quaternion, angular)))
        activations = {}
        if not m.opt.disableflags & DisableBit.ACTUATION:
            for actuator in range(m.nactuator):
                start, count = m.actuator_actadr[actuator], m.actuator_actnum[actuator]
                if start < 0 or not count:
                    continue
                kind = int(m.actuator_dyntype[actuator])
                if kind not in (DynType.NONE, DynType.INTEGRATOR, DynType.FILTER, DynType.FILTEREXACT,
                                DynType.MUSCLE, DynType.PID, DynType.USER):
                    raise NotImplementedError(f"integrate_euler: actuator dyntype {kind} (DCMOTOR unsupported)")
                if kind in (DynType.INTEGRATOR, DynType.FILTER, DynType.FILTEREXACT):
                    if m.actuator_gaintype[actuator] == GainType.SO3:
                        raise NotImplementedError("integrate_euler: SO3 activation re-anchoring")
                    servo = (m.actuator_gaintype[actuator] == GainType.FIXED
                             and m.actuator_biastype[actuator] == BiasType.AFFINE
                             and m.actuator_gainprm[actuator, 0] == -m.actuator_biasprm[actuator, 1])
                    if servo or m.actuator_gaintype[actuator] == GainType.PID:
                        transmission = m.actuator_trntype[actuator]
                        target, refsite = m.actuator_trnid[actuator]
                        gear = m.actuator_gear[m.actuator_outadr[actuator]]
                        ball = (transmission in (TrnType.JOINT, TrnType.JOINTINPARENT)
                                and m.jnt_type[target] == JointType.BALL and np.any(gear))
                        site = (transmission == TrnType.SITE and refsite >= 0
                                and not np.any(gear[:3]) and np.any(gear[3:]))
                        if ball or site:
                            raise NotImplementedError("integrate_euler: rotational activation wrapping")
                group = int(m.actuator_group[actuator])
                disabled = 0 <= group < 31 and bool(m.opt.disableactuator & (1 << group))
                key = kind, bool(m.actuator_actlimited[actuator]), disabled
                addresses, owners = activations.setdefault(key, ([], []))
                addresses.extend(range(int(start), int(start + count)))
                owners.extend([actuator] * int(count))
        groups = tuple((*key, freeze(addresses), freeze(owners))
                       for key, (addresses, owners) in activations.items())
        damping = not m.opt.disableflags & (DisableBit.EULERDAMP | DisableBit.DAMPER)
        if damping and (np.any(m.dof_dampingpoly) or np.any(m.jnt_actuatorid >= 0)):
            raise NotImplementedError("integrate_euler: polynomial or actuator joint damping")
        return tuple(joints), groups, bool(damping and np.any(m.dof_damping > 0))

    return m.cache(("integrate_euler", "tables"), build)
