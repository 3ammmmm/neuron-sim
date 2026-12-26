"""Sequential fixed-normal friction correction on post-solve velocities."""

import numpy as np

from neuron_sim.primitives.chol import reference as _chol
from neuron_sim.solver.tgs.friction_disk_projection.reference import friction_disk_projection


def noslip_sweep(qvel, normal_impulse, jacobian, response, friction, tangent_impulse, valid, iterations):
    """Return net impulse change, accumulated impulse, exit qvel and participation.

    qvel (env, nv) already includes the valid warm starts. Per (env, contact),
    jacobian is (2, nv), response is M^-1 J.T (nv, 2), tangent_impulse is (2,),
    and normal_impulse, friction and boolean valid are scalars. Real inputs
    share float32 or float64 precision. The local response J M^-1 J.T is PSD.

    Invalid or singular slots carry no seed or correction. A valid zero-radius
    disk releases its seed on the first visit. Participation denotes a positive
    disk visited with a usable response, not necessarily a nonzero change.
    Zero sweeps preserve usable seeds without projection.
    """
    if iterations < 0:
        raise ValueError("iterations must be nonnegative")

    jacobian = np.where(valid[..., None, None], jacobian, 0)
    response = np.where(valid[..., None, None], response, 0)
    block = jacobian @ response
    determinant = block[..., 0, 0] * block[..., 1, 1] - block[..., 1, 0] ** 2
    usable = valid & (determinant > 0)
    block = np.where(usable[..., None, None], block, np.eye(2, dtype=qvel.dtype))
    lower, failed = _chol.factor(block.reshape(-1, 2, 2))
    lower = lower.reshape(block.shape)
    usable &= ~failed.reshape(valid.shape)
    seed = np.where(usable[..., None], tangent_impulse, 0)
    impulse = seed.copy()
    velocity = qvel.copy()
    active = usable & (normal_impulse > 0) & (friction > 0) & (iterations > 0)

    for _ in range(iterations):
        for contact in range(valid.shape[1]):
            slip = np.einsum("eij,ej->ei", jacobian[:, contact], velocity)
            slip = np.where(active[:, contact, None], slip, 0)
            trial = impulse[:, contact] - _chol.solve(lower[:, contact], slip)
            slots = slice(contact, contact + 1)
            projected = friction_disk_projection(
                normal_impulse[:, slots], friction[:, slots], trial[:, None], active[:, slots]
            )[:, 0]
            delta = projected - impulse[:, contact]
            velocity += np.einsum("eij,ej->ei", response[:, contact], delta)
            impulse[:, contact] = projected

    return impulse - seed, impulse, velocity, active
