# Copyright 2023 DeepMind Technologies Limited
# Adapted from https://github.com/google-deepmind/mujoco; upstream terms apply to the original portions.
# Upstream files: mjx/mujoco/mjx/_src/smooth.py (MuJoCo 4.1.0).
# Changes: JAX -> NumPy, batched static sweeps, per-environment body records (xipos published).
"""Record centres of mass, subtree centers of mass, spatial inertias and motion subspaces."""

import numpy as np

from neuron_sim.rigid.core.body_override_com_pos.static import BINDING, OVERRIDES, check_records
from neuron_sim.rigid.core.com_pos.static import leaves, tables
from neuron_sim.primitives import scan as _scan
from neuron_sim.rigid.core.com_pos import reference as com_pos
from neuron_sim.types import Data, EnableBit, JointType, Model

__all__ = ['BINDING', 'run']


def run(m: Model, d: Data, overrides=None) -> Data:
    """Consume the effective randomize_step record, not its latest applied mask.

    The model supplies topology and joint tables; Data supplies current body
    poses and joint frames. Only the disabled path uses xipos and ximat. With
    records, the result also replaces ``xipos`` with the record centre of mass
    in world axes (``xpos + xmat @ body_ipos``), so gravity compensation, fluid
    forces, ``xfrc_applied`` and the rigid load terms apply their loads there;
    ``ximat`` keeps the model's inertial frame.
    On a model whose mass-matrix layout still has simple bodies (a compiled
    model that does not declare the pass), records that move a simple body's
    centre of mass or make its inertia non-diagonal raise
    (``static.check_records``): that layout has no entries for the couplings
    they create. A simulation that declares the pass has the full layout.
    """
    if overrides is None:
        return com_pos.run(m, d)
    if m.opt.enableflags & EnableBit.SLEEP:
        raise NotImplementedError("body_override_com_pos: enableflags SLEEP")
    groups = tables(m)
    for name, tail in zip(OVERRIDES, ((), (3,), (3, 3)), strict=True):
        array = overrides[name]
        if array.shape != (d.nenv, m.nbody, *tail) or array.dtype != d.dtype:
            raise ValueError(f'invalid per-environment {name} layout or dtype')
    mass, ipos, central = (overrides[name] for name in OVERRIDES)
    check_records(m, ipos, central)
    xmat = d.xmat.reshape(d.nenv, m.nbody, 3, 3)
    xipos = d.xpos + np.matvec(xmat, ipos)
    weighted = np.concatenate((xipos * mass[..., None], mass[..., None]), axis=-1)

    def moment(body_ids, carry):
        value = weighted[:, body_ids].swapaxes(0, 1)
        return value if carry is None else value + carry

    minimum = np.asarray(1e-15, dtype=d.dtype)
    total = _scan.sweep_up(m, moment).swapaxes(0, 1)
    subtree_mass = total[..., 3:]
    subtree_com = np.where(
        subtree_mass < minimum, xipos,
        total[..., :3] * np.reciprocal(np.maximum(subtree_mass, minimum)),
    )
    if d.dtype == np.dtype(np.float32):
        leaf_ids = leaves(m)
        subtree_com[:, leaf_ids] = xipos[:, leaf_ids]
    offset = xipos - subtree_com[:, m.body_rootid]
    inertia = xmat @ central @ xmat.swapaxes(-1, -2)
    cross = np.cross(offset[..., None, :], -np.eye(3, dtype=d.dtype))
    inertia += (cross @ cross.swapaxes(-1, -2)) * mass[..., None, None]
    cinert = np.concatenate((
        inertia[..., (0, 1, 2, 0, 0, 1), (0, 1, 2, 1, 2, 2)],
        offset * mass[..., None], mass[..., None],
    ), axis=-1)
    cinert[:, 0] = 0

    cdof = np.zeros((d.nenv, m.nv, 6), dtype=d.dtype)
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
    return d.replace(xipos=xipos, subtree_com=subtree_com, cinert=cinert, cdof=cdof)
