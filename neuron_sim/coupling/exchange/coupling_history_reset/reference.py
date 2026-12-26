"""Reindex the immediately preceding ledger without applying its loads."""

import numpy as np

from neuron_sim.coupling.exchange.coupling_history_reset.static import BINDING as BINDING
from neuron_sim.coupling.exchange.coupling_history_reset.static import EMPTY, CableHistory, ParticleHistory, PbdHistory, Result
from neuron_sim.coupling.pbd_rigid.pbd_rigid_exchange.reference import _previous


def _check(snapshot, nenv, dtype):
    def check(array, shape, kind):
        if array.shape != shape or (array.dtype.kind not in 'iu' if kind is int else array.dtype != kind):
            raise ValueError('incompatible history shape or dtype')

    cable = isinstance(snapshot, CableHistory)
    values = snapshot.history_impulse if cable else snapshot.multiplier
    if values.ndim != 3:
        raise ValueError('expected batched xyz history')
    count = values.shape[1]
    shape = (nenv, count)
    check(values, (*shape, 3), dtype)
    if cable:
        check(snapshot.committed, (nenv,), int)
        for field in (snapshot.history_id, snapshot.target_cable, snapshot.rigid_id, snapshot.target_node):
            check(field, shape, int)
        check(snapshot.coordinate, shape, dtype)
        live = snapshot.history_id >= 0
        if (snapshot.history_id.dtype.kind != 'i' or snapshot.committed.dtype.kind != 'i'
                or np.any(snapshot.history_id < -1) or np.any(snapshot.committed < -1)
                or np.any(snapshot.target_cable[live] < 0) or np.any(snapshot.rigid_id[live] < 0)
                or np.any(snapshot.target_node[live] < -1)
                or not np.isfinite(snapshot.coordinate[live & (snapshot.target_node == -1)]).all()):
            raise ValueError('invalid cable identity')
        _unique(snapshot.history_id, live)
        return
    check(snapshot.valid, shape, bool)
    check(snapshot.compliance, shape, dtype)
    if not snapshot.node_id.ndim or not snapshot.node_id.shape[-1]:
        raise ValueError('missing material nodes')
    width = snapshot.node_id.shape[-1]
    check(snapshot.weights, (*shape, width), dtype)
    if isinstance(snapshot, ParticleHistory):
        check(snapshot.constraint_id, shape, int)
        check(snapshot.target_id, shape, int)
        check(snapshot.node_id, (*shape, width), int)
        _unique(snapshot.constraint_id, snapshot.valid)
        if np.ndim(snapshot.timestep) or not np.isfinite(snapshot.timestep) or snapshot.timestep <= 0:
            raise ValueError('invalid history timestep')
    else:
        check(snapshot.link_id, (count,), int)
        check(snapshot.rigid_id, (count,), int)
        check(snapshot.node_id, (count, width), int)
        check(snapshot.generation, shape, int)
        check(snapshot.local_anchor, (*shape, 3), dtype)
        if np.unique(snapshot.link_id).size != count or any(np.any(field < 0) for field in (
                snapshot.link_id, snapshot.rigid_id, snapshot.node_id, snapshot.generation)):
            raise ValueError('duplicate or invalid PBD identity')


def _unique(ids, live):
    for row, mask in zip(ids, live, strict=True):
        if np.unique(row[mask]).size != np.count_nonzero(mask):
            raise ValueError('duplicate active connection')


def _rows(snapshot):
    if isinstance(snapshot, CableHistory):
        ids = snapshot.history_id
        coordinate = np.where(snapshot.target_node == -1, snapshot.coordinate, 0)
        return ids, ids >= 0, (snapshot.target_cable, snapshot.rigid_id, snapshot.target_node, coordinate)
    return snapshot.constraint_id, snapshot.valid, (
        snapshot.target_id, snapshot.node_id, snapshot.weights, snapshot.compliance,
    )


def _claim(selected, previous, current, payload):
    if previous is None:
        return np.full(payload.shape[:2], -1, np.intp), np.zeros_like(payload)
    if isinstance(current, PbdHistory):
        slots, values = _previous(previous, current)
        slots[selected] = -1
        values[selected] = 0
        return slots, values
    old_ids, old_live, old_fields = _rows(previous)
    ids, live, fields = _rows(current)
    cable = isinstance(current, CableHistory)
    source = previous.history_impulse if cable else previous.multiplier
    claimed = np.full(payload.shape[:2], -1, np.intp)
    values = np.zeros_like(payload)
    for env in np.flatnonzero(~selected):
        old_slots = np.flatnonzero(old_live[env])
        lookup = {int(old_ids[env, slot]): slot for slot in old_slots}
        for slot in np.flatnonzero(live[env]):
            before = lookup.get(int(ids[env, slot]))
            if before is not None and all(np.array_equal(old[env, before], new[env, slot])
                                          for old, new in zip(old_fields, fields, strict=True)):
                claimed[env, slot] = before
                values[env, slot] = source[env, before]
    return claimed, values


def run(selected, previous, current):
    """Return history in current order, with -1 for each unclaimed old slot.

    selected is the (E,) bool reset record. Pass None for first use, and
    EMPTY as current for exchanges without connection history (SPH, MPM
    rigid, FEM, cloth). Current supplies topology and eligibility only, not
    values. PBD nodes/weights are in native canonical order. Keep the old
    particle timestep: any warm-start scaling belongs to the next exchange.
    """
    if selected.ndim != 1 or selected.dtype != np.bool_:
        raise ValueError('expected an environment selection mask')
    if current is EMPTY:
        return Result(EMPTY, EMPTY)
    if not isinstance(current, (CableHistory, PbdHistory, ParticleHistory)):
        raise TypeError('unknown coupling history')
    cable = isinstance(current, CableHistory)
    payload = current.history_impulse if cable else current.multiplier
    if payload.dtype not in (np.float32, np.float64):
        raise TypeError('expected floating history')
    _check(current, len(selected), payload.dtype)
    if type(previous) is not type(current):
        previous = None
    if previous is not None:
        _check(previous, len(selected), payload.dtype)
    claimed, values = _claim(selected, previous, current, payload)
    if cable:
        committed = np.full_like(current.committed, -1)
        if previous is not None:
            committed[~selected] = previous.committed[~selected]
        ids = np.where(claimed >= 0, current.history_id, -1)
        result = CableHistory(committed, ids, values, current.target_cable.copy(), current.rigid_id.copy(),
                              current.target_node.copy(), current.coordinate.copy())
    else:
        fields = {name: field.copy() for name, field in current._asdict().items()
                  if name not in ('valid', 'multiplier', 'timestep')}
        if isinstance(current, ParticleHistory):
            fields['timestep'] = current.timestep if previous is None else previous.timestep
        result = type(current)(**fields, valid=claimed >= 0, multiplier=values)
    return Result(result, claimed)
