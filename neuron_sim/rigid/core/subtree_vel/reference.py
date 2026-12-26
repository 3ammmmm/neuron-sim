# Copyright 2023 DeepMind Technologies Limited
# Adapted from https://github.com/google-deepmind/mujoco; upstream terms apply to the original portions.
# Upstream files: mjx/mujoco/mjx/_src/smooth.py (MuJoCo 4.1.0).
# Changes: batched NumPy, explicit level sweeps, per-environment body records.
"""Subtree momentum, with velocities expressed at the respective centers of mass."""

import numpy as np

from neuron_sim.rigid.core.body_override_com_pos.static import records
from neuron_sim.rigid.core.subtree_vel.static import BINDING, MIN_MASS, coefficients
from neuron_sim.primitives.scan import sweep_up

__all__ = ["BINDING", "run"]

def run(m, d):
    """Subtree linear velocity and angular momentum about each subtree centre of mass.

    With per-environment body records (``ns.rigid.Options(body_override=...)`` or ``ns.randomize`` body
    ranges), each body is weighted with its record mass, the subtree mass is summed from those masses and
    the body spin uses the record central inertia in world axes (``xmat @ body_inertia @ xmat^T``), so the
    result matches the model recompiled with the records. ``xipos`` and ``subtree_com`` already come from
    the records (the centre-of-mass pass).
    """
    mass, subtree_mass, inverse, inertia = coefficients(m.cast(d.dtype))
    angular = d.cvel[..., :3]
    found = records(m, d)
    if found is None:
        spin = np.matvec(d.ximat, inertia * np.matvec(d.ximat.swapaxes(-1, -2), angular))
    else:
        mass = np.asarray(found[0], dtype=d.dtype)

        def mass_level(ids, children):
            own = mass[:, ids].swapaxes(0, 1)
            return own if children is None else own + children

        subtree_mass = sweep_up(m, mass_level).swapaxes(0, 1)
        inverse = 1 / np.maximum(subtree_mass, np.asarray(MIN_MASS, dtype=d.dtype))
        xmat = np.asarray(d.xmat).reshape(d.nenv, m.nbody, 3, 3)
        world = xmat @ np.asarray(found[2], dtype=d.dtype) @ xmat.swapaxes(-1, -2)
        spin = np.matvec(world, angular)
    velocity = d.cvel[..., 3:] - np.cross(d.xipos - d.subtree_com[:, m.body_rootid], angular)

    momentum = velocity * mass[..., None]

    def linear_level(ids, children):
        own = momentum[:, ids].swapaxes(0, 1)
        return own if children is None else own + children

    linvel = sweep_up(m, linear_level).swapaxes(0, 1) * inverse[..., None]
    local = np.cross(d.xipos - d.subtree_com, (velocity - linvel) * mass[..., None])
    local[:, 0] = 0
    parent = m.body_parentid
    transfer = np.cross(d.subtree_com - d.subtree_com[:, parent],
                        (linvel - linvel[:, parent]) * subtree_mass[..., None])
    # Only children contribute their transfer to a body's reported angular momentum.
    def angular_level(ids, carry):
        own = (spin[:, ids] + local[:, ids]).swapaxes(0, 1)
        if carry is not None:
            own = own + carry[..., :3] + carry[..., 3:]
        return np.concatenate((own, transfer[:, ids].swapaxes(0, 1)), axis=-1)

    angmom = sweep_up(m, angular_level)[..., :3].swapaxes(0, 1)
    return d.replace(subtree_linvel=linvel, subtree_angmom=angmom)
