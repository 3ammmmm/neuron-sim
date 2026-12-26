"""NumPy reference for the grid update alone, between particle transfers."""

import numpy as np


def mpm_grid_update(mass, momentum, force, gravity, dt):
    """Return node velocities (m/s) for independent environments.

    Mass (kg) has shape (nenv, nnode). Momentum (kg m/s) and net nodal
    force (N, excluding gravity) have shape (nenv, nnode, 3). The shared
    gravity vector (3,) is an acceleration (m/s²), applied once to velocity
    over the scalar step dt (s). Empty nodes ignore both momentum and force.
    """
    active = mass > 0
    velocity = np.zeros_like(momentum)
    velocity[active] = (momentum[active] + dt * force[active]) / mass[active, None] + dt * gravity
    return velocity
