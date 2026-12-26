"""Restore frame-distance candidates and rebind the PBD/rigid ledger without applying loads."""

from typing import NamedTuple

import numpy as np

from neuron_sim.coupling.pbd_rigid.pbd_rigid_ports import _slots, bind_distance
from neuron_sim.coupling.pbd_rigid.pbd_rigid_exchange.static import History
from neuron_sim.pbd.core.pbd_step_state import StepState
from neuron_sim.coupling.exchange.coupling_history_reset import reference as coupling_history_reset
from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="pbd_rigid_restore",
    summary="Restore frame-distance candidates and rebind the PBD/rigid ledger without applying loads.",
    reference=(),
    kernel=(),
    static=(),
    host=("Restored", "restore"),
    device_entry=None,
    status="reference",
    internal=False,
)


class Restored(NamedTuple):
    distance: StepState
    bindings: np.ndarray
    body_id: np.ndarray
    history: History
    claimed_slot: np.ndarray


def _canonical(record, count, dtype):
    if not isinstance(record, History):
        raise TypeError('expected a PBD rigid history')
    nodes = record.node_id
    if nodes.ndim != 2 or not nodes.shape[1]:
        raise ValueError('expected a nonempty node axis')
    links, width = nodes.shape
    shape = count, links
    for field, axes in ((record.link_id, (links,)), (record.rigid_id, (links,)),
                        (record.generation, shape), (nodes, nodes.shape)):
        if field.shape != axes or field.dtype.kind not in 'iu' or np.any(field < 0):
            raise ValueError('invalid connection identity')
    if record.valid.shape != shape or record.valid.dtype != np.bool_:
        raise ValueError('invalid link mask')
    for field, tail in ((record.weights, (width,)), (record.local_anchor, (3,)),
                        (record.compliance, ()), (record.multiplier, (3,))):
        if field.shape != shape + tail or field.dtype != dtype:
            raise ValueError('invalid link field')
    order = nodes.argsort(axis=1)
    return record._replace(node_id=np.take_along_axis(nodes, order, axis=1).astype(np.uint64),
                           weights=np.take_along_axis(record.weights, order[None], axis=2),
                           rigid_id=record.rigid_id.astype(np.uint64), generation=record.generation.astype(np.uint64))


def restore(current: StepState, links: History, *, rigid_id, body_valid, previous: StepState | None = None,
            history: History | None = None, reset=None) -> Restored:
    """Rebind the immediately preceding committed frame and exchange in unchanged environment order.

    Current motion is caller-owned. links.valid supplies current eligibility (false for zero
    rounds or known no-response); links.multiplier is ignored. Routes follow the returned
    history's canonical node/weight order. Only the distance port carries warm-start data.
    Feed history to the exchange as a report-only prior, never as a force or correction.
    The device still determines final claims. After advancing, replace both snapshots.
    """
    distance = bind_distance(current, previous, reset=reset)
    position = distance.data['position']
    count = len(position)
    if reset is None:
        reset = np.zeros(count, bool)
    if (rigid_id.ndim != 1 or rigid_id.dtype.kind not in 'iu' or np.any(rigid_id < 0)
            or np.unique(rigid_id).size != rigid_id.size):
        raise ValueError('expected unique nonnegative rigid IDs')
    if body_valid.shape != (count, len(rigid_id)) or body_valid.dtype != np.bool_:
        raise ValueError('invalid rigid mask')
    target = _canonical(links, count, position.dtype)
    bindings = _slots(distance.plan.node_id, target.node_id)
    body_id = _slots(rigid_id, target.rigid_id)
    live = target.valid & distance.data['valid'][:, bindings].all(-1) & body_valid[:, body_id]
    if history is not None:
        history = _canonical(history, count, position.dtype)
    ledger = coupling_history_reset.run(reset, history, target._replace(valid=live))
    return Restored(distance, bindings, body_id, ledger.history, ledger.claimed_slot)
