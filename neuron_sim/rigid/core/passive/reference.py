# Copyright 2023 DeepMind Technologies Limited
# Adapted from https://github.com/google-deepmind/mujoco; upstream terms apply to the original portions.
# Upstream files: mjx/mujoco/mjx/_src/passive.py (MuJoCo 4.1.0).
# Changes: JAX -> NumPy, explicit environment axis, static loops, C spring/damper split, body records.
"""Joint and tendon springs/dampers, and full passive-force aggregation."""

import numpy as np

from neuron_sim.rigid.core.passive.static import BINDING, tables
from neuron_sim.rigid.core.body_override_com_pos.static import records
from neuron_sim.primitives.vector_math import reference as _math
from neuron_sim.rigid.core.passive_fluid import reference as passive_fluid
from neuron_sim.rigid.core.passive_gravcomp import reference as passive_gravcomp
from neuron_sim.types import Data, DisableBit, EnableBit, JointType, Model


def _cable_terms(stretch, spring, damper):
    active = (stretch > 0) & (spring > 0)
    positive = damper > 0
    gain = np.where(positive, spring.dtype.type(2), spring.dtype.type(1))
    safe_spring = np.where(active, spring, 1)
    both_inf = np.isinf(damper) & np.isinf(safe_spring)
    ratio = np.full(np.broadcast_shapes(spring.shape, damper.shape), np.inf, dtype=spring.dtype)
    with np.errstate(over="ignore"):
        np.divide(damper, safe_spring, out=ratio, where=~both_inf)
    zmax = 4096.0 if spring.dtype == np.float32 else 1e8
    in_band = active & (np.abs(ratio) < zmax * gain)
    scaled = np.where(in_band, ratio, 0) / gain
    inverse_square = 1 / (1 + scaled * scaled)
    inverse = np.sqrt(inverse_square)
    unit = scaled * inverse
    factor = np.where(positive, 1 + 2 * unit, inverse_square / (1 - np.minimum(unit, 0)))
    tension = np.where(in_band, np.where(active, spring, 0) * factor,
                       np.where(active & positive, spring, 0) * 3)
    derivative = np.where(in_band, inverse_square * inverse, 0)
    damped = np.zeros_like(ratio)
    np.multiply(-damper, inverse, out=damped, where=in_band)
    damper_force = np.where(in_band,
                            np.where(positive, np.maximum(damped, -2 * spring),
                                     np.minimum(damped, spring)),
                            np.where(positive, -2 * spring, spring))
    return tension, derivative, np.where(active, damper_force, 0)


def cable_tension(stretch, spring, damper):
    """Pull-only cable tension and derivative with respect to damper force."""
    spring = np.asarray(spring)
    tension, derivative, _ = _cable_terms(np.asarray(stretch), spring, np.asarray(damper))
    return tension, derivative


def cable(m: Model, d: Data):
    """Return direct negative tension, dT/dv and the cached cable mask."""
    _, iscable, _ = tables(m)
    stretch = d.ten_length - m.tendon_lengthspring[:, 1]
    spring = np.zeros_like(stretch)
    damping = np.zeros_like(m.tendon_damping)
    if not m.opt.disableflags & DisableBit.SPRING:
        spring = m.tendon_stiffness * stretch
    if not m.opt.disableflags & DisableBit.DAMPER:
        damping = m.tendon_damping
    damper = np.zeros_like(stretch)
    np.multiply(damping, d.ten_velocity, out=damper, where=damping != 0)
    tension, derivative, _ = _cable_terms(stretch, spring, damper)
    dtdv = np.zeros_like(derivative)
    np.multiply(derivative, damping, out=dtdv, where=derivative > 0)
    return -tension, dtdv, iscable


def _spring_damper(m: Model, d: Data):
    groups, iscable, _ = tables(m)
    spring = np.zeros_like(d.qvel)
    damper = np.zeros_like(d.qvel)
    spring_enabled = not m.opt.disableflags & DisableBit.SPRING
    damper_enabled = not m.opt.disableflags & DisableBit.DAMPER
    if spring_enabled:
        for kind, joints, qpos, dofs in groups:
            position = d.qpos[:, qpos]
            reference = m.qpos_spring[qpos]
            stiffness = m.jnt_stiffness[joints, None]
            if kind == JointType.FREE:
                spring[:, dofs[:, :3]] = -stiffness * (position[..., :3] - reference[..., :3])
                rotation = _math.quat_sub(_math.normalize(position[..., 3:]), reference[..., 3:])
                spring[:, dofs[:, 3:]] = -stiffness * rotation
            elif kind == JointType.BALL:
                spring[:, dofs] = -stiffness * _math.quat_sub(_math.normalize(position), reference)
            else:
                spring[:, dofs] = -stiffness * (position - reference)
    if damper_enabled:
        np.multiply(-m.dof_damping, d.qvel, out=damper, where=m.dof_damping != 0)
    if m.ntendon:
        tendon_spring = np.zeros_like(d.ten_length)
        tendon_damper = np.zeros_like(d.ten_velocity)
        if spring_enabled:
            lower, upper = m.tendon_lengthspring.T
            displacement = np.where(d.ten_length > upper, d.ten_length - upper,
                                    np.where(d.ten_length < lower, d.ten_length - lower, 0))
            np.multiply(-m.tendon_stiffness, displacement, out=tendon_spring,
                        where=m.tendon_stiffness != 0)
        if damper_enabled:
            np.multiply(-m.tendon_damping, d.ten_velocity, out=tendon_damper,
                        where=(m.tendon_damping != 0) & ~iscable)
        if np.any(iscable):
            stretch = d.ten_length[:, iscable] - m.tendon_lengthspring[iscable, 1]
            magnitude = np.zeros_like(stretch)
            damping_force = np.zeros_like(stretch)
            if spring_enabled:
                magnitude = m.tendon_stiffness[iscable] * stretch
            if damper_enabled:
                np.multiply(m.tendon_damping[iscable], d.ten_velocity[:, iscable],
                            out=damping_force, where=m.tendon_damping[iscable] != 0)
            _, _, correction = _cable_terms(stretch, magnitude, damping_force)
            active = (stretch > 0) & (magnitude > 0)
            tendon_spring[:, iscable] = np.where(active, -magnitude, 0)
            tendon_damper[:, iscable] = correction
        spring += np.einsum("etv,et->ev", d.ten_J, tendon_spring)
        damper += np.einsum("etv,et->ev", d.ten_J, tendon_damper)
    return spring, damper


def run(m: Model, d: Data) -> Data:
    if m.opt.enableflags & EnableBit.SLEEP:
        raise NotImplementedError("passive: enableflags SLEEP")
    if m.opt.disableflags & DisableBit.SPRING and m.opt.disableflags & DisableBit.DAMPER:
        return d.replace(**{name: np.zeros_like(d.qvel) for name in BINDING.writes})
    _, _, gravcomp = tables(m)
    spring, damper = _spring_damper(m, d)
    # Per-environment body records of a declared centre-of-mass pass (body_override, randomize), if any.
    found = records(m, d)
    result = passive_fluid.run(m, passive_gravcomp.run(m, d, None if found is None else found[0]), found)
    total = spring + damper + result.qfrc_fluid + result.qfrc_gravcomp * gravcomp
    return result.replace(qfrc_spring=spring, qfrc_damper=damper, qfrc_passive=total)
