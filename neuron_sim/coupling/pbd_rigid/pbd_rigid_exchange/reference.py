"""One joint projection and final velocity handoff on caller-owned predictions."""

import numpy as np

from neuron_sim.coupling.pbd_rigid.pbd_rigid_exchange.static import BINDING as BINDING
from neuron_sim.coupling.pbd_rigid.pbd_rigid_exchange.static import Exchange, History
from neuron_sim.coupling.pbd_rigid.pbd_rigid_attachment.reference import pbd_rigid_attachment


def _ids(values, shape, unique=False):
    if values.shape != shape or values.dtype.kind not in 'iu' or np.any(values < 0):
        raise ValueError('expected nonnegative integer identities of matching shape')
    if unique and np.unique(values).size != values.size:
        raise ValueError('duplicate identity')


def _previous(old, current):
    claimed = np.full(current.valid.shape, -1, np.intp)
    previous = np.zeros_like(current.multiplier)
    if old is None:
        return claimed, previous

    count = len(old.link_id)
    shape = (len(claimed), count)
    _ids(old.link_id, (count,), True)
    _ids(old.rigid_id, (count,))
    _ids(old.generation, shape)
    if old.node_id.ndim != 2 or not old.node_id.shape[1]:
        raise ValueError('invalid history node table')
    width = old.node_id.shape[1]
    _ids(old.node_id, (count, width))
    if old.valid.shape != shape or old.valid.dtype != np.bool_:
        raise ValueError('invalid history mask')
    for field, tail in ((old.weights, (width,)), (old.local_anchor, (3,)),
                        (old.compliance, ()), (old.multiplier, (3,))):
        if (field.shape != shape + tail or field.dtype != previous.dtype
                or not np.isfinite(field[old.valid]).all()):
            raise ValueError('invalid history field')

    slots = {int(key): slot for slot, key in enumerate(old.link_id)}
    for row, key in enumerate(current.link_id):
        slot = slots.get(int(key))
        if (slot is None or old.rigid_id[slot] != current.rigid_id[row]
                or not np.array_equal(old.node_id[slot], current.node_id[row])):
            continue
        match = (old.valid[:, slot] & current.valid[:, row]
                 & (old.generation[:, slot] == current.generation[:, row])
                 & (old.compliance[:, slot] == current.compliance[:, row])
                 & (old.weights[:, slot] == current.weights[:, row]).all(-1)
                 & (old.local_anchor[:, slot] == current.local_anchor[:, row]).all(-1))
        claimed[match, row] = slot
        previous[match, row] = old.multiplier[match, slot]
    return claimed, previous


def run(timestep, position, predicted_position, inv_mass, valid, xpos, xquat, predicted_xpos,
        predicted_xquat, body_inv_mass, inv_inertia, body_valid, bindings, weights, body_id,
        local_anchor, compliance, constraint_valid, iterations, node_id, rigid_id, link_id,
        generation, history=None) -> Exchange:
    """Consume step-start and free predicted poses. Return final poses and world velocities.

    Shared unique IDs label node, body and link slots. Increment generation (E,C)
    on recreation. Pass only the immediately preceding history, in environment
    order. Matching reports the previous solved multiplier, never a warm start.
    The attachment projection starts at zero, commits in binding order for exactly
    iterations rounds and recovers velocities once. Do not integrate or recover
    again. Round-end totals are (E,iterations,C,3); only links solved this step
    publish history.
    """
    _ids(node_id, (position.shape[1],), True)
    _ids(rigid_id, (xpos.shape[1],), True)
    _ids(link_id, (len(bindings),), True)
    _ids(generation, (len(position), len(bindings)))
    frame = pbd_rigid_attachment(
        timestep, position, predicted_position, inv_mass, valid, xpos, xquat, predicted_xpos,
        predicted_xquat, body_inv_mass, inv_inertia, body_valid, bindings, weights, body_id,
        local_anchor, compliance, constraint_valid, iterations,
    )
    active = constraint_valid & valid[:, bindings].all(-1) & body_valid[:, body_id]
    solved = (~frame.no_response).any(axis=1)
    nodes = node_id[bindings]
    order = nodes.argsort(axis=1)
    snapshot = History(
        link_id.copy(), generation.copy(), np.take_along_axis(nodes, order, axis=1), rigid_id[body_id],
        np.take_along_axis(weights, order[None], axis=2), local_anchor.copy(), compliance.copy(),
        solved, frame.multiplier.copy(),
    )
    claimed, previous = _previous(history, snapshot)
    totals = np.cumsum(frame.delta_multiplier, axis=1)
    return Exchange(*frame, active, totals, claimed, previous, snapshot)
