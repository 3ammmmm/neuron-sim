"""Compliant rotary supports at both ends of the committed cable chains, with nearest-turn angle history
(``cable_support_angle``)."""

from types import SimpleNamespace

import numpy as np

from neuron_sim import ops
from neuron_sim.cable.wiring import _frames


def run(sim, device, material, spin, angle, support, support_omega, stiffness, damping, lower, upper):
    """Support frames ``support`` (3, 3), world ``support_omega`` (3,) and the per-axis ``stiffness``,
    ``damping``, ``lower`` and ``upper`` (two swing axes and twist) broadcast to (2, ...) over the start and
    end support of every cable; zero stiffness and damping free an axis. An end's material frame has the
    columns director, binormal and tangent of its end segment (``cable_frame_transport`` conventions,
    ``cable_material``); its world angular velocity is that segment's spin (``cable_spin``) about the tangent.
    ``angle`` (env, cable, end, 3) is the history of the previous step. Returns the new history with the
    support torque and the active flag per end (env, cable, end)."""
    solver = sim.solver('cable')
    bound = solver.bound_ids()
    snapshot = solver.committed()
    ids = snapshot['node_id']
    directors = solver.remap(material, bound, ids, np.array(material, copy=True))
    spins = solver.remap(spin, bound, ids, np.array(spin, copy=True))
    history = np.array(angle, copy=True)
    torque = np.zeros(history.shape, history.dtype)
    active = np.zeros(history.shape[:-1], bool)
    for group in solver.chains(snapshot):
        if not len(group.edges):
            continue
        frames = _frames.frames(group, snapshot, group.segments(directors), device)
        ends = [0, len(group.edges) - 1]
        axes = np.stack((frames.director, frames.binormal, frames.tangent), axis=-1)[:, ends]
        node = np.array([0, len(group.edges)], np.int32)
        omega = np.zeros(group.nodes(snapshot['position']).shape, history.dtype)
        omega[:, node] = group.segments(spins)[:, ends, None] * frames.tangent[:, ends]
        previous = SimpleNamespace(active=np.ones((len(group.env), 2), bool),
                                   angle=history[group.env, group.cable])
        result = ops.run('cable_rotary_support', axes.astype(history.dtype), node, omega, support, support_omega,
                         stiffness, damping, lower, upper, fixed=group.nodes(snapshot['fixed']), previous=previous,
                         device=device)
        history[group.env, group.cable] = result.angle
        torque[group.env, group.cable] = result.torque
        active[group.env, group.cable] = result.active
    return {'angle': history, 'torque': torque, 'active': active}
