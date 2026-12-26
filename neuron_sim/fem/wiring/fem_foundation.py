"""Binds the spring and dashpot support to the current FEM motion and adds its nodal force to the external load."""

from neuron_sim import ops


def run(external_force, position, velocity, faces, weights, area, support_reference, support_displacement,
        support_velocity, stiffness, damping, device):
    support = ops.run('fem_foundation', faces, weights, area, position, velocity, support_reference,
                      support_displacement, support_velocity, stiffness, damping, device=device)
    return {'external_force': external_force + support.external_force}
