"""Binds face pressure and traction to the current FEM positions and adds their nodal force to the external load."""

import numpy as np

from neuron_sim import ops


def run(external_force, tets, position, faces, pressure, traction, device):
    # faces may be given as a nested list; the operator reads it as an array
    load = ops.run('fem_surface_load', tets, np.asarray(faces), position, pressure, traction, device=device)
    return {'external_force': external_force + load.external_force}
