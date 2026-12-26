"""World-frame momentum of overlapping sets of rigid bodies."""

import numpy as np


def body_group_momentum(body_mass, body_inertia, xipos, xmat, linvel, angvel, membership):
    """Return mass, com, linmom, linvel, angmom and valid by environment and group.

    xipos and linvel are world COM positions and velocities, angvel is world
    angular velocity (E,B,3). xmat (E,B,3,3) maps the axes of the full central
    inertia tensor to world axes. Mass (B,) and inertia (B,3,3) may each have
    an extra leading environment axis. Use a common float32 or float64 dtype.

    Boolean membership (G,B) or (E,G,B) gives each body one slot per group.
    Empty and massless groups have valid=False and zero numerical outputs.
    angmom is about the group COM. Vector outputs have shape (E,G,3).
    """
    if xipos.ndim != 3 or xipos.shape[-1] != 3:
        raise ValueError('expected xipos of shape (E,B,3)')
    nenv, nbody, _ = xipos.shape
    dtype = xipos.dtype
    if dtype not in (np.float32, np.float64) or any(
        array.dtype != dtype for array in (body_mass, body_inertia, xmat, linvel, angvel)
    ):
        raise TypeError('expected a common float32 or float64 dtype')
    if linvel.shape != xipos.shape or angvel.shape != xipos.shape or xmat.shape != (*xipos.shape, 3):
        raise ValueError('inconsistent body state shapes')
    if body_mass.shape not in ((nbody,), (nenv, nbody)) or not np.all(np.isfinite(body_mass) & (body_mass >= 0)):
        raise ValueError('expected finite nonnegative mass per body')
    if body_inertia.shape not in ((nbody, 3, 3), (nenv, nbody, 3, 3)):
        raise ValueError('expected full central inertia per body')
    if (membership.dtype != bool or membership.ndim not in (2, 3) or membership.shape[-1] != nbody
            or (membership.ndim == 3 and membership.shape[0] != nenv)):
        raise ValueError('expected boolean membership (G,B) or (E,G,B)')

    body_mass = np.broadcast_to(body_mass, (nenv, nbody))[:, None, :]
    weights = np.where(membership, body_mass, 0)
    active = weights > 0
    mass = weights.sum(axis=-1)
    valid = mass > 0
    divisor = np.where(valid, mass, 1)[..., None]
    com = (weights @ xipos) / divisor
    linmom = weights @ linvel
    velocity = linmom / divisor

    local_omega = np.einsum('...ji,...j->...i', xmat, angvel)
    spin = np.einsum('...ij,...j->...i', xmat, np.einsum('...ij,...j->...i', body_inertia, local_omega))
    offset = xipos[:, None] - com[:, :, None]
    relative = linvel[:, None] - velocity[:, :, None]
    orbital = np.cross(offset, weights[..., None] * relative)
    angmom = active.astype(dtype) @ spin + orbital.sum(axis=2)
    return dict(mass=mass, com=com, linmom=linmom, linvel=velocity, angmom=angmom, valid=valid)
