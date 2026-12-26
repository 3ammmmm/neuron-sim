"""Binds follower pressure on faces to the current FEM positions and adds its nodal force to the external load."""

import numpy as np

from neuron_sim import ops


def run(external_force, position, faces, pressure, device):
    load = ops.run('fem_pressure_tangent', faces, position, np.zeros_like(position), pressure, 0, device=device)
    return {'external_force': external_force + load.external_force}
