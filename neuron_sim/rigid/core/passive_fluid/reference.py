# Copyright 2023 DeepMind Technologies Limited
# Adapted from https://github.com/google-deepmind/mujoco; upstream terms apply to the original portions.
# Upstream files: mjx/mujoco/mjx/_src/passive.py (MuJoCo 4.1.0).
# Changes: JAX -> NumPy, explicit environment axis, per-environment body records.
"""Body-level viscosity and drag using the C inertia-box convention."""

import numpy as np

from neuron_sim.rigid.core.passive_fluid.static import BINDING as BINDING
from neuron_sim.rigid.core.passive_fluid.static import inertia_boxes
from neuron_sim.primitives.vector_math import reference as _math
from neuron_sim.primitives.support import reference as _support
from neuron_sim.types import Data, DisableBit, EnableBit, Model


# Relative off-diagonal size (of the trace) below which a record inertia keeps the model's inertial frame.
_SAME_FRAME = 1e-6


def _record_boxes(m, d, records):
    """Bodies, inertia frames and inertia boxes of the per-environment body ``records``.

    ``records`` is ``(body_mass, body_ipos, body_inertia)`` (``body_override_com_pos.static.records``),
    the inertia a central tensor in the body frame. A record inertia that is diagonal in the model's
    inertial frame (within ``1e-6`` of its trace) keeps that frame, so unchanged or scaled records give
    the model's forces; any other one uses its principal axes.

    Returns
    -------
    tuple
        ``(bodies (nb,), ximat (nenv, nb, 3, 3), box (nenv, nb, 3), massive (nenv, nb))``: every
        non-world body, its inertial frame in world axes, its full inertia-box side lengths, and whether
        its record mass is at least ``1e-15`` (the others get no fluid force).
    """
    bodies = np.arange(1, m.nbody, dtype=np.int32)
    mass = np.asarray(records[0])[:, bodies]
    central = np.asarray(records[2])[:, bodies]
    rotation = np.broadcast_to(_math.quat_to_mat(np.asarray(m.body_iquat[bodies], d.dtype)), central.shape)
    local = rotation.swapaxes(-1, -2) @ central @ rotation
    moments = np.diagonal(local, axis1=-2, axis2=-1).copy()
    axes = rotation.copy()
    off = np.abs(local - moments[..., None] * np.eye(3, dtype=local.dtype)).max(axis=(-2, -1))
    rotated = off > _SAME_FRAME * np.abs(moments.sum(axis=-1))
    if np.any(rotated):
        values, vectors = np.linalg.eigh(local[rotated])
        flip = np.linalg.det(vectors) < 0
        vectors[flip, :, 0] *= -1
        moments[rotated] = values
        axes[rotated] = rotation[rotated] @ vectors
    ximat = d.xmat.reshape(d.nenv, m.nbody, 3, 3)[:, bodies] @ axes
    massive = mass >= 1e-15
    box = np.stack((moments[..., 1] + moments[..., 2] - moments[..., 0],
                    moments[..., 0] + moments[..., 2] - moments[..., 1],
                    moments[..., 0] + moments[..., 1] - moments[..., 2]), axis=-1)
    box = np.sqrt(np.maximum(box, np.asarray(1e-15, dtype=box.dtype))
                  / np.where(massive, mass, 1)[..., None] * 6.0).astype(d.dtype)
    return bodies, ximat, box, massive


def run(m: Model, d: Data, records=None) -> Data:
    """Fluid forces ``qfrc_fluid`` with the inertia-box model.

    ``records`` is the per-environment ``(body_mass, body_ipos, body_inertia)`` the step uses
    (``body_override_com_pos.static.records``); None (default) takes the model's bodies. With records the
    boxes and frames follow each environment's records (:func:`_record_boxes`) and the forces apply at
    ``xipos``, which the centre-of-mass pass sets from the records.
    """
    if m.opt.enableflags & EnableBit.SLEEP:
        raise NotImplementedError("passive_fluid: enableflags SLEEP")
    bodies, box = inertia_boxes(m)
    disabled = m.opt.disableflags
    passive_disabled = (disabled & DisableBit.SPRING) and (disabled & DisableBit.DAMPER)
    massive = None
    if records is not None and not passive_disabled and (m.opt.density or m.opt.viscosity):
        bodies, ximat, box, massive = _record_boxes(m, d, records)
    if passive_disabled or not bodies.size or (not m.opt.density and not m.opt.viscosity):
        return d.replace(qfrc_fluid=np.zeros((d.nenv, m.nv), dtype=d.dtype))

    if massive is None:
        ximat = d.ximat[:, bodies]
    offset = d.xipos[:, bodies] - d.subtree_com[:, m.body_rootid[bodies]]
    lvel = _math.transform_motion(d.cvel[:, bodies], offset, ximat)
    lvel[..., 3:] -= np.einsum("...ji,j->...i", ximat, m.opt.wind)
    lfrc_ang = np.zeros_like(lvel[..., :3])
    lfrc_vel = np.zeros_like(lvel[..., 3:])
    if m.opt.viscosity > 0:
        diam = np.mean(box, axis=-1)
        lfrc_ang = lvel[..., :3] * (-np.pi * diam * diam * diam * m.opt.viscosity)[..., None]
        lfrc_vel = lvel[..., 3:] * (-3.0 * np.pi * diam * m.opt.viscosity)[..., None]
    if m.opt.density > 0:
        scale_vel = box[..., [1, 0, 0]] * box[..., [2, 2, 1]]
        fourth = box * box * box * box
        scale_ang = box * (fourth[..., [1, 0, 0]] + fourth[..., [2, 2, 1]])
        lfrc_vel -= 0.5 * m.opt.density * scale_vel * np.abs(lvel[..., 3:]) * lvel[..., 3:]
        lfrc_ang -= m.opt.density * scale_ang * np.abs(lvel[..., :3]) * lvel[..., :3] / 64.0
    force = np.einsum("...ij,...j->...i", ximat, lfrc_vel)
    torque = np.einsum("...ij,...j->...i", ximat, lfrc_ang)
    if massive is not None:
        force = np.where(massive[..., None], force, 0)
        torque = np.where(massive[..., None], torque, 0)
    qfrc_fluid = _support.apply_ft(m, d, force, torque, d.xipos[:, bodies], bodies)
    return d.replace(qfrc_fluid=qfrc_fluid)
