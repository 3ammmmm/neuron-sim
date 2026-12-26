"""NumPy reference for the grid update alone, between particle transfers."""

import numpy as np


def mpm_grid_update(mass, momentum, force, gravity, dt, mass_floor=0.0):
    """Return node velocities (m/s) for independent environments.

    Mass (kg) has shape (nenv, nnode). Momentum (kg m/s) and net nodal
    force (N, excluding gravity) have shape (nenv, nnode, 3). The shared
    gravity vector (3,) is an acceleration (m/s²), applied once to velocity
    over the scalar step dt (s). Empty nodes ignore both momentum and force:
    a node is empty when its mass is at most ``mass_floor`` (kg, at least 0;
    ``static.floor`` gives the floor of a step, ``static.mass_floor`` a model's).
    """
    active = mass > np.asarray(mass_floor, dtype=mass.dtype)
    velocity = np.zeros_like(momentum)
    velocity[active] = (momentum[active] + dt * force[active]) / mass[active, None] + dt * gravity
    return velocity
