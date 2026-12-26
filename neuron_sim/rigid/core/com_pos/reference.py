# Copyright 2023 DeepMind Technologies Limited
# Adapted from https://github.com/google-deepmind/mujoco; upstream terms apply to the original portions.
# Upstream files: mjx/mujoco/mjx/_src/smooth.py (MuJoCo 4.1.0).
# Changes: JAX -> NumPy, batched static sweeps.
"""Subtree centers of mass, spatial inertias and motion subspaces."""

import numpy as np

from neuron_sim.rigid.core.com_pos.static import BINDING as BINDING
from neuron_sim.rigid.core.com_pos.static import leaves, tables
from neuron_sim.primitives import scan as _scan
from neuron_sim.types import Data, EnableBit, JointType, Model


def run(m: Model, d: Data) -> Data:
    """Map inertia and motion axes to the frame of each kinematic tree's CoM."""
    if m.opt.enableflags & EnableBit.SLEEP:
        raise NotImplementedError("com_pos: enableflags SLEEP (awake-body filtering)")
    groups = tables(m)

    def moment(body_ids, carry):
        value = (d.xipos[:, body_ids] * m.body_mass[body_ids, None]).swapaxes(0, 1)
        return value if carry is None else value + carry

    mass = m.body_subtreemass
    minimum = np.asarray(1e-15, dtype=d.dtype)
    total = _scan.sweep_up(m, moment).swapaxes(0, 1)
    subtree_com = np.where(
        (mass < minimum)[None, :, None], d.xipos,
        total * np.reciprocal(np.maximum(mass, minimum))[None, :, None],
    )
    if d.dtype == np.dtype(np.float32):
        leaf_ids = leaves(m)
        subtree_com[:, leaf_ids] = d.xipos[:, leaf_ids]
    offset = d.xipos - subtree_com[:, m.body_rootid]
    ximat = d.ximat.reshape(d.nenv, m.nbody, 3, 3)
    inertia = (ximat * m.body_inertia[None, :, None, :]) @ ximat.swapaxes(-1, -2)
    cross = np.cross(offset[..., None, :], -np.eye(3, dtype=d.dtype))
    inertia += (cross @ cross.swapaxes(-1, -2)) * m.body_mass[None, :, None, None]
    cinert = np.concatenate((
        inertia[..., (0, 1, 2, 0, 0, 1), (0, 1, 2, 1, 2, 2)],
        offset * m.body_mass[None, :, None],
        np.broadcast_to(m.body_mass[None, :, None], (d.nenv, m.nbody, 1)),
    ), axis=-1)
    cinert[:, 0] = 0

    cdof = np.zeros((d.nenv, m.nv, 6), dtype=d.dtype)
    xmat = d.xmat.reshape(d.nenv, m.nbody, 3, 3)
    for kind, joints, bodies, roots, dofs in groups:
        if kind == JointType.SLIDE:
            cdof[:, dofs[:, 0], 3:] = d.xaxis[:, joints]
            continue
        offset = subtree_com[:, roots] - d.xanchor[:, joints]
        if kind == JointType.HINGE:
            axis = d.xaxis[:, joints]
            cdof[:, dofs[:, 0], :3] = axis
            cdof[:, dofs[:, 0], 3:] = np.cross(axis, offset)
        else:
            if kind == JointType.FREE:
                cdof[:, dofs[:, :3], 3:] = np.eye(3, dtype=d.dtype)
                dofs = dofs[:, 3:]
            axis = xmat[:, bodies].swapaxes(-1, -2)
            cdof[:, dofs, :3] = axis
            cdof[:, dofs, 3:] = np.cross(axis, offset[..., None, :])
    return d.replace(subtree_com=subtree_com, cinert=cinert, cdof=cdof)
