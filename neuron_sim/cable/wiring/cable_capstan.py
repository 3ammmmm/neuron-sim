"""Capstan wraps between two nodes of the committed cable chains (``cable_wrap_rest_length``,
``cable_wrap_slip``): one quasistatic stick-slip step per wrap before the cable step; the side tensions are
nodal loads of the coming step on the two nodes."""

import numpy as np

from neuron_sim import ops
from neuron_sim.cable.wiring import _supports


def run(sim, device, rest_length, slip, wraps, center, axis, radius, winding, friction, stiffness):
    """``wraps`` (wrap, 3) gives the cable and the two live nodes (local indices along the chain in slot
    order; negative ones count from the end) whose spans run onto (side 0) and off (side 1) a drum at the fixed
    world ``center`` (wrap, 3) with ``axis``, ``radius``, ``winding`` (+1 or -1) and ``friction``, each
    broadcast to one row per wrap; ``stiffness`` broadcasts to (wrap, side). A side's direction and elastic
    length are those of the straight span between its node and the drum center. ``rest_length`` (env, wrap,
    side) and ``slip`` (env, wrap) are the history of the previous step; a wrap whose cable has no live chain
    with those nodes keeps it. Returns the new history (written as state), the side tensions, the drum
    reaction per wrap and the nodal load added to the coming step. The cable's own segments between the two
    nodes keep their axial springs."""
    solver = sim.solver('cable')
    snapshot = solver.committed()
    position = snapshot['position']
    dtype = position.dtype
    table = np.asarray(wraps, np.intp).reshape(-1, 3)
    count = len(table)
    center, axis = (_supports.per_row(value, count, (3,), dtype) for value in (center, axis))
    radius, winding, friction = (_supports.per_row(value, count, (), dtype) for value in (radius, winding, friction))
    stiffness = _supports.per_row(stiffness, count, (2,), dtype)
    new_rest = np.array(rest_length, copy=True)
    new_slip = np.array(slip, copy=True)
    tension = np.zeros(np.shape(rest_length), dtype)
    reaction = np.zeros((*np.shape(slip), 3), dtype)
    force = np.zeros_like(position)
    for group in solver.chains(snapshot):
        if not len(group.edges):
            continue
        size = group.slots.shape[1]
        for wrap, (cable, first, last) in enumerate(table):
            rows = np.flatnonzero(group.cable == cable)
            pair, inside = _supports.local((first, last), size)
            if not rows.size or not inside:
                continue
            env = group.env[rows]
            nodes = group.nodes(position)[rows][:, pair]
            direction = np.stack((center[wrap] - nodes[:, 0], nodes[:, 1] - center[wrap]), axis=1).astype(dtype)
            length = np.linalg.norm(direction, axis=-1).astype(dtype)
            result = ops.run('cable_capstan', direction, axis[wrap], radius[wrap], winding[wrap], friction[wrap],
                             length, np.asarray(rest_length)[env, wrap].astype(dtype), stiffness[wrap],
                             np.asarray(slip)[env, wrap].astype(dtype), device=device)
            new_rest[env, wrap] = result.rest_length
            new_slip[env, wrap] = result.slip
            tension[env, wrap] = result.tension
            reaction[env, wrap] = result.reaction
            slots = group.slots[rows][:, pair]
            np.add.at(force, (env[:, None], np.full(slots.shape, cable), slots), result.force)
    solver.load(snapshot['node_id'], force=force)
    return {'rest_length': new_rest, 'slip': new_slip, 'tension': tension, 'reaction': reaction,
            'node_force': force}
