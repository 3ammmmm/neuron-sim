"""Normal impulse response at two world-space TGS anchors."""

import numpy as np


def tgs_normal_mass(anchor, com, inv_mass, inv_inertia, normal, valid):
    """Return relative normal speed change per unit impulse and effective mass.

    Per (environment, contact), world anchors and centers have shape (2, 3),
    inverse masses (2,), and world inverse inertia tensors (2, 3, 3). A static
    side has zero inverse mass and inverse inertia. The unit normal (3,) points
    from side 0 to side 1. Invalid and nonresponding slots return two zeros.
    """
    torque = np.cross(anchor - com, normal[..., None, :])
    angular = np.einsum("...i,...ij,...j->...", torque, inv_inertia, torque)
    response = np.where(valid, np.sum(inv_mass + angular, axis=-1), 0)
    mass = np.divide(1, response, out=np.zeros_like(response), where=response > 0)
    return response, mass
