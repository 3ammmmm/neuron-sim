"""Binds the moving-frame loads to the current FEM motion and adds the load on the free nodes to the external load."""

from neuron_sim import ops


def run(external_force, reference, tets, density, position, velocity, valid, fixed, origin, acceleration, omega,
        alpha, device):
    frame = ops.run('fem_rotating_frame', reference, tets, density, position, velocity, origin, acceleration, omega,
                    alpha, valid=valid, fixed=fixed, device=device)
    return {'external_force': external_force + frame.free_load}
