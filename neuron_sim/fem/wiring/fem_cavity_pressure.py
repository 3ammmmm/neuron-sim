"""Binds the cavity gas pressure to the current FEM positions and adds its nodal force to the external load."""

from neuron_sim import ops


def run(external_force, position, fixed, faces, cavity, reference_volume, reference_pressure, external_pressure,
        gamma, active, device):
    load = ops.run('fem_cavity_pressure', position, faces, cavity, reference_volume, reference_pressure,
                   external_pressure, gamma, fixed=fixed, active=active, device=device)
    return {'external_force': external_force + load.node_force}
