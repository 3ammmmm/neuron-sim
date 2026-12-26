# Copyright 2023 DeepMind Technologies Limited
# Adapted from https://github.com/google-deepmind/mujoco; upstream terms apply to the original portions.
# Upstream files: mjx/mujoco/mjx/_src/smooth.py (MuJoCo 4.1.0).
# Changes: JAX -> NumPy, explicit environment axis, static loops.
"""Batched actuator lengths and dense transmission moments."""

import numpy as np

from neuron_sim.actuation.core.transmission.static import BINDING, tables
from neuron_sim.primitives.vector_math import reference as math
from neuron_sim.primitives.support.reference import jac
from neuron_sim.types import JointType, TrnType

__all__ = ["BINDING", "run"]


def run(m, d):
    m = m.cast(d.dtype)
    groups, mask = tables(m)
    length = np.zeros((d.nenv, m.nu), dtype=d.dtype)
    moment = np.zeros((d.nenv, m.nu, m.nv), dtype=d.dtype)
    for transmission, joint_type, no_refsite, ids, targets, qids, dofs in groups:
        gear = m.actuator_gear[ids]
        if transmission in (TrnType.JOINT, TrnType.JOINTINPARENT):
            qpos = d.qpos[:, qids]
            if joint_type in (JointType.SLIDE, JointType.HINGE):
                length[:, ids] = qpos[..., 0] * gear[:, 0]
                values = np.broadcast_to(gear[None, :, :1], (d.nenv, len(ids), 1))
            elif joint_type == JointType.BALL:
                quat = math.normalize(qpos)
                axis, angle = math.quat_to_axis_angle(quat)
                values = np.broadcast_to(gear[None, :, :3], (d.nenv, len(ids), 3))
                if transmission == TrnType.JOINTINPARENT:
                    values = math.rotate(values, math.quat_inv(quat))
                length[:, ids] = np.sum(axis * angle[..., None] * values, axis=-1)
            else:
                values = np.broadcast_to(gear[None], (d.nenv, len(ids), 6)).copy()
                if transmission == TrnType.JOINTINPARENT:
                    quat = math.normalize(qpos[..., 3:])
                    values[..., 3:] = math.rotate(values[..., 3:], math.quat_inv(quat))
            moment[:, ids[:, None], dofs] = values
        elif transmission == TrnType.TENDON:
            length[:, ids] = d.ten_length[:, targets] * gear[:, 0]
            moment[:, ids] = d.ten_J[:, targets] * gear[None, :, :1]
        else:
            jacp, jacr = jac(m, d, d.site_xpos[:, targets], m.site_bodyid[targets])
            frame = d.site_xmat[:, targets]
            if not no_refsite:
                refs = m.actuator_trnid[ids, 1]
                frame = d.site_xmat[:, refs]
                delta = d.site_xpos[:, targets] - d.site_xpos[:, refs]
                position = np.einsum("ekji,ekj->eki", frame, delta)
                quat = math.quat_mul(d.xquat[:, m.site_bodyid[targets]], m.site_quat[targets])
                refquat = math.quat_mul(d.xquat[:, m.site_bodyid[refs]], m.site_quat[refs])
                rotation = math.quat_sub(quat, refquat)
                length[:, ids] = (np.sum(position * gear[:, :3], axis=-1)
                                  + np.sum(rotation * gear[:, 3:], axis=-1))
                refp, refr = jac(m, d, d.site_xpos[:, refs], m.site_bodyid[refs])
                jacp = (jacp - refp) * mask[None, ids, :, None]
                jacr = (jacr - refr) * mask[None, ids, :, None]
            force = np.einsum("ekij,kj->eki", frame, gear[:, :3])
            torque = np.einsum("ekij,kj->eki", frame, gear[:, 3:])
            moment[:, ids] = (np.einsum("ekvc,ekc->ekv", jacp, force)
                              + np.einsum("ekvc,ekc->ekv", jacr, torque))
    return d.replace(actuator_length=length, actuator_moment=moment)
