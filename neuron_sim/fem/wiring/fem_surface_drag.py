"""Binds quadratic fluid drag to the current FEM boundary motion and adds its nodal force to the external load."""

from neuron_sim import ops


def run(external_force, position, velocity, faces, flow, density, normal_coeff, tangent_coeff, device):
    drag = ops.run('fem_surface_drag', position, velocity, faces, flow, density, normal_coeff, tangent_coeff,
                   device=device)
    return {'external_force': external_force + drag.external_force}
