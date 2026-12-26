"""The FEM-rigid exchange of one substep computed by fem_rigid_attachment.

Switched on with ``Options(link, variant='fem_rigid_attachment')``.

The bound links of the link (owner tetrahedron, barycentric weights, body slot and COM-relative anchor, all in
live slot order) give the operator its material points (the reference positions they interpolate) and their
candidate tetrahedra; the substep frame gives the node, body and link states. Its link loads, endpoint states
and reactions replace the exchange outputs, which the link integrates and settles as it does the exchange's.
The operator's own nodal and free-body advance runs without element or applied loads and is not committed.
"""

from copy import copy
from functools import partial

import numpy as np

from neuron_sim import ops


def _points(links, reference):
    owner = links.owner
    bound = owner >= 0
    points = np.zeros((len(owner), 3), reference.dtype)
    points[bound] = np.einsum('lc,lcx->lx', links.weights[bound], reference[links.tets[owner[bound]]])
    return points


def run(model, links, reference, entry, *, launch=None):
    """Exchange outputs of one substep (``entry`` is the frame's ExchangeData), as fem_rigid_exchange returns them."""
    dtype = entry.dtype
    reference = np.asarray(reference, dtype)
    points = _points(links, reference)
    candidates = links.owner.astype(np.int64)
    inertia = np.zeros((model.nbody, 3, 3), dtype)
    inertia[:, np.arange(3), np.arange(3)] = model.body_inertia
    zero_nodes = np.zeros_like(entry.position)
    zero_bodies = np.zeros_like(entry.xpos)
    arguments = (reference, links.tets, points, candidates, links.body_id, links.local_anchor.astype(dtype),
                 entry.stiffness, entry.damping, entry.position, entry.velocity,
                 np.zeros((entry.nenv, len(links.tets), 4, 3), dtype), True, zero_nodes,
                 np.zeros(entry.position.shape[:2], dtype), entry.fixed, entry.xpos, entry.xquat, entry.body_velocity,
                 entry.omega, np.asarray(model.body_mass, dtype), inertia, zero_bodies, zero_bodies.copy(),
                 entry.body_fixed, dtype.type(model.opt.timestep))
    if launch is None:
        result = ops.reference('fem_rigid_attachment')(*arguments, active=entry.active)
    else:
        kernel = model.cache(('fem_rigid_attachment', 'variant'), lambda: ops.build(
            'fem_rigid_attachment', links.tets, candidates, links.body_id, len(reference), model.nbody))
        leaf = copy(kernel)
        leaf.simulate_batch = partial(launch, kernel)
        geometry = (arguments[0], arguments[2])
        result = leaf.run(*geometry, *arguments[5:], active=entry.active)
    embedded = result.embedded
    active_id = np.where(entry.active & embedded.valid, links.link_id, -1).astype(entry.active_id.dtype)
    return entry.replace(
        active_id=active_id, point_position=embedded.position, point_velocity=embedded.velocity,
        anchor_position=result.anchor_position, anchor_velocity=result.anchor_velocity, point_force=result.point_force,
        node_force=embedded.external_force, body_force=result.body_force, body_torque=result.body_torque,
        node_reaction=result.node_reaction, body_reaction=result.body_reaction, torque_reaction=result.torque_reaction)
