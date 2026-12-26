"""Two-axis TGS friction impulse update."""

import numpy as np

from neuron_sim.solver.tgs.friction_disk_projection.reference import friction_disk_projection


def tgs_friction_update(tangent_velocity, response, old_impulse, normal_impulse, friction, valid):
    """Return accumulated impulse, applied delta and a successful-update mask.

    Per (environment, contact), velocity and old impulse have two components,
    response is symmetric (2, 2), and normal impulse and friction are nonnegative
    scalars. Velocity already includes the old impulse. Positive definite slots
    commit even at zero radius, releasing the old impulse. Nonpositive-definite
    slots keep their old state without applying a delta; disabled slots clear
    both outputs. Neither reports a successful update.
    """
    matrix = np.where(valid[..., None, None], response, 0)
    first = matrix[..., 0, 0]
    cross = matrix[..., 0, 1]
    second = matrix[..., 1, 1]
    determinant = first * second - cross * cross
    active = valid & (first > 0) & (determinant > 0)
    normal = np.where(active, normal_impulse, 0)
    coefficient = np.where(active, friction, 0)
    solve = active & (normal > 0) & (coefficient > 0)
    velocity = np.where(solve[..., None], tangent_velocity, 0)
    speed0, speed1 = velocity[..., 0], velocity[..., 1]
    correction = np.stack((cross * speed1 - second * speed0, cross * speed0 - first * speed1), axis=-1)
    np.divide(correction, determinant[..., None], out=correction, where=solve[..., None])
    previous = np.where(valid[..., None], old_impulse, 0)
    projected = friction_disk_projection(normal, coefficient, previous + correction, active)
    accumulated = np.where(active[..., None], projected, previous)
    return accumulated, accumulated - previous, active
