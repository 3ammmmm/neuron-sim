# Copyright 2023 DeepMind Technologies Limited
# Adapted from https://github.com/google-deepmind/mujoco; upstream terms apply to the original portions.
# Upstream files: mjx/mujoco/mjx/_src/smooth.py (MuJoCo 4.1.0).
# Changes: JAX -> NumPy, explicit environment axis, static loops.
"""Forward kinematics with C 4.1.0 normalization and same-frame semantics."""

import numpy as np

from neuron_sim.rigid.core.kinematics.static import BINDING as BINDING
from neuron_sim.rigid.core.kinematics.static import tables
from neuron_sim.primitives.vector_math import reference as _math
from neuron_sim.types import Data, EnableBit, JointType, Model


def _local(pos, quat, bodyid, groups, xpos, xquat, xmat, xipos, ximat):
    result_pos = np.zeros((xpos.shape[0], len(bodyid), 3), dtype=xpos.dtype)
    result_mat = np.broadcast_to(np.eye(3, dtype=xpos.dtype), (*result_pos.shape[:2], 3, 3)).copy()
    for kind, ids in enumerate(groups):
        bodies = bodyid[ids]
        if kind == 1:
            result_pos[:, ids] = xpos[:, bodies]
        elif kind == 2:
            result_pos[:, ids] = xipos[:, bodies]
        else:
            result_pos[:, ids] = xpos[:, bodies] + np.einsum("ebij,bj->ebi", xmat[:, bodies], pos[ids])
        if kind in (1, 3):
            result_mat[:, ids] = xmat[:, bodies]
        elif kind in (2, 4):
            result_mat[:, ids] = ximat[:, bodies]
        else:
            result_mat[:, ids] = _math.quat_to_mat(_math.quat_mul(xquat[:, bodies], quat[ids]))
    return result_pos, result_mat


def run(m: Model, d: Data) -> Data:
    if m.opt.enableflags & EnableBit.SLEEP:
        raise NotImplementedError("kinematics: sleeping bodies are not supported")
    if m.nflex:
        raise NotImplementedError("kinematics: flex is not supported")
    levels, frames = tables(m)
    xpos = np.zeros_like(d.xpos)
    xquat = np.zeros_like(d.xquat)
    xquat[..., 0] = 1
    xmat = np.broadcast_to(np.eye(3, dtype=d.dtype), d.xmat.shape).copy()
    xanchor = np.zeros_like(d.xanchor)
    xaxis = np.zeros_like(d.xaxis)
    for level in levels:
        for types, bodies, parents, joints, qindices, mocap, mocap_ids in level:
            pos = np.broadcast_to(m.body_pos[bodies], (d.nenv, len(bodies), 3)).copy()
            quat = np.broadcast_to(m.body_quat[bodies], (d.nenv, len(bodies), 4)).copy()
            pos[:, mocap] = d.mocap_pos[:, mocap_ids]
            quat[:, mocap] = _math.normalize(d.mocap_quat[:, mocap_ids])
            pos = xpos[:, parents] + np.einsum("ebij,ebj->ebi", xmat[:, parents], pos)
            quat = _math.quat_mul(xquat[:, parents], quat)
            for kind, ids, qids in zip(types, joints, qindices, strict=True):
                qpos = d.qpos[:, qids]
                if kind == JointType.FREE:
                    pos = qpos[..., :3].copy()
                    quat = _math.normalize(qpos[..., 3:])
                    xanchor[:, ids] = pos
                    xaxis[:, ids] = m.jnt_axis[ids]
                    continue
                anchor = pos + _math.rotate(m.jnt_pos[ids], quat)
                axis = _math.rotate(m.jnt_axis[ids], quat)
                if kind == JointType.SLIDE:
                    pos = pos + axis * (qpos - m.qpos0[qids])
                elif kind in (JointType.BALL, JointType.HINGE):
                    qloc = (_math.normalize(qpos) if kind == JointType.BALL else
                            _math.axis_angle_to_quat(m.jnt_axis[ids], (qpos - m.qpos0[qids])[..., 0]))
                    quat = _math.quat_mul(quat, qloc)
                    pos = anchor - _math.rotate(m.jnt_pos[ids], quat)
                else:
                    raise NotImplementedError(f"kinematics: unsupported joint type {kind}")
                xanchor[:, ids] = anchor
                xaxis[:, ids] = axis
            quat = _math.normalize(quat)
            xpos[:, bodies] = pos
            xquat[:, bodies] = quat
            xmat[:, bodies] = _math.quat_to_mat(quat)
    xipos = np.zeros_like(d.xipos)
    ximat = np.broadcast_to(np.eye(3, dtype=d.dtype), d.ximat.shape).copy()
    xipos, ximat = _local(m.body_ipos, m.body_iquat, frames["bodyid"],
                         frames["body"], xpos, xquat, xmat, xipos, ximat)
    geom_xpos, geom_xmat = _local(m.geom_pos, m.geom_quat, m.geom_bodyid, frames["geom"],
                                 xpos, xquat, xmat, xipos, ximat)
    site_xpos, site_xmat = _local(m.site_pos, m.site_quat, m.site_bodyid, frames["site"],
                                 xpos, xquat, xmat, xipos, ximat)
    return d.replace(xpos=xpos, xquat=xquat, xmat=xmat, xipos=xipos, ximat=ximat,
                     xanchor=xanchor, xaxis=xaxis, geom_xpos=geom_xpos, geom_xmat=geom_xmat,
                     site_xpos=site_xpos, site_xmat=site_xmat)
