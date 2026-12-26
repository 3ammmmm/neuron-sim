"""Lumped cable mass and distributed loads on the committed cable chains, for the coming step."""

import numpy as np

from neuron_sim import ops


def reference_pose(solver, snapshot):
    """Node positions of ``Options.target`` on the slots of ``snapshot``, matched by node identity; a node
    the target does not hold keeps its committed position."""
    target = solver.options.target
    pose = snapshot['position'].copy()
    for env, cable in np.ndindex(pose.shape[:2]):
        known = {int(key): slot for slot, key in enumerate(target['node_id'][env, cable]) if key >= 0}
        for slot, key in enumerate(snapshot['node_id'][env, cable]):
            if key >= 0 and int(key) in known:
                pose[env, cable, slot] = target['position'][env, cable, known[int(key)]]
    return pose


def run(sim, device, density, edge_load, endpoint_load, acceleration):
    """Mass per reference length ``density`` lumped to the nodes, which replaces their inverse mass, and
    the consistent nodal force of ``edge_load`` (3,), ``endpoint_load`` (2, 3) and the uniform
    ``acceleration`` (3,), added to the nodal loads. Returns both on the cable grid."""
    solver = sim.solver('cable')
    snapshot = solver.committed()
    position = snapshot['position']
    reference = reference_pose(solver, snapshot)
    force = np.zeros_like(position)
    mass = np.zeros(position.shape[:-1], position.dtype)
    for group in solver.chains(snapshot):
        if not len(group.edges):
            continue
        result = ops.run('cable_mass_load', group.nodes(reference), group.nodes(position), group.edges, density,
                         edge_load, endpoint_load, acceleration, group.nodes(snapshot['fixed']), device=device)
        group.place(force, result.node_force)
        group.place(mass, result.node_mass)
    solver.load(snapshot['node_id'], force=force, mass=mass)
    return {'node_force': force, 'node_mass': mass}
