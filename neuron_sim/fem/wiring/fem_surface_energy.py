"""Binds surface tension to the current FEM positions and adds its nodal force to the external load."""

from neuron_sim import ops


def run(external_force, tets, position, fixed, faces, tension, active, device):
    surface = ops.run('fem_surface_energy', tets, faces, position, tension, active, fixed, device=device)
    return {'external_force': external_force + surface.internal_force}
