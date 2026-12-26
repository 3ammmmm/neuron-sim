"""Two-axis impulse response at a TGS contact."""

import numpy as np


def tgs_tangent_response(inv_mass, inv_inertia, arm, tangent, valid):
    """Map tangent impulses to changes in side-1 minus side-0 point speed.

    Per (environment, contact), inverse masses (2,), world inverse inertias
    (2, 3, 3) and COM-to-contact arms (2, 3) are ordered by side. The rows
    of tangent (2, 3) are orthonormal world directions. Return a (2, 2)
    matrix and a boolean per slot; invalid and double-static slots yield
    zero and False. Static sides have zero inverse mass and inverse inertia.
    """
    mobile = (inv_mass != 0) | np.any(inv_inertia != 0, axis=(-2, -1))
    active = valid & np.any(mobile, axis=-1)
    response = np.zeros((*valid.shape, 2, 2), dtype=inv_mass.dtype)
    offset = np.where(mobile[active, :, None], arm[active], 0)
    torque = np.cross(offset[:, :, None, :], tangent[active, None, :, :])
    angular = torque @ inv_inertia[active] @ torque.swapaxes(-1, -2)
    linear = inv_mass[active].sum(axis=-1)[:, None, None] * np.eye(2, dtype=inv_mass.dtype)
    response[active] = linear + angular.sum(axis=1)
    return response, active
