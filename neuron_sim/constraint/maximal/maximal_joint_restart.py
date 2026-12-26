"""Host checkpoints for the ordered joint forest of the maximal-joint step, not dynamic loop edges."""

from dataclasses import dataclass

import numpy as np

from neuron_sim.constraint.maximal.maximal_joint_step.static import BINDING
from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="maximal_joint_restart",
    summary="Host checkpoints for the ordered joint forest of the maximal-joint step.",
    reference=(),
    kernel=(),
    static=("STATE", "Snapshot", "save", "restore"),
    host=(),
    device_entry=None,
    status="reference",
    internal=False,
)

STATE = tuple(name for name in BINDING.writes if name in BINDING.reads)


@dataclass(frozen=True)
class Snapshot:
    body_ids: tuple
    joints: tuple
    support: np.ndarray
    state: dict[str, np.ndarray]


def _identities(values):
    ids = tuple(values)
    if any(isinstance(key, (bool, np.bool_)) or not isinstance(key, (str, int, np.integer)) for key in ids):
        raise ValueError('expected string or integer body identities')
    if len(set(ids)) != len(ids):
        raise ValueError('duplicate body identity')
    return ids


def _named(value, ids):
    """Body indices of a param (nested tuples of ints) as stable body identities."""
    if isinstance(value, tuple):
        return tuple(_named(item, ids) for item in value)
    return ids[value]


def _forest(ids, joints):
    """The ordered joint edges by body identity, each with its kind and normalized frames and params.

    ``joints`` is the tuple of ``Joint`` records or the ``Sweep`` of the population. Every joint kind
    and param that the sweep method accepts is accepted, as long as the population carries no state
    between steps; the joint endpoints must form a forest (each body has at most one parent joint).
    """
    from neuron_sim.constraint.maximal import step_maximal_joint as step

    records, settings = step._sweep(joints)
    kinds = step._SWEPT[settings.method]
    children = [[] for _ in ids]
    assigned = set()
    edges = []
    topology = []
    for joint in records:
        if joint.kind not in kinds:
            raise ValueError(f'unknown joint kind {joint.kind!r}; the {settings.method} sweep takes '
                             f'{", ".join(kinds)}')
        ends = joint.body_id
        if len(ends) != 2 or any(isinstance(end, (bool, np.bool_)) or not isinstance(end, (int, np.integer))
                                 or not 0 <= end < len(ids) for end in ends):
            raise ValueError('invalid joint endpoints')
        parent, child = ends
        if child in assigned:
            raise ValueError('multiple parents')
        assigned.add(child)
        children[parent].append(child)
        record = step._joint(joint, len(ids), kinds)
        topology.append(record)
        _, frames, table = kinds[joint.kind]
        params = []
        for name, value in record.params:
            shape = table[name][0]
            if isinstance(shape, tuple) and shape and shape[0] in (step._BODY, step._PAIRS):
                value = _named(value, ids)
            params.append((name, value))
        geometry = (record.local_anchor, *(getattr(record, name) for name in frames), tuple(params))
        edges.append((ids[parent], ids[child], joint.kind, geometry))
    carried = tuple(name for name in step._state(tuple(topology), settings) if name != 'lock')
    if carried:
        raise NotImplementedError(f'maximal_joint_restart: these joints carry {", ".join(carried)} between steps, '
                                  'which the checkpoint does not hold')
    pending = [index for index in range(len(ids)) if index not in assigned]
    visited = 0
    while pending:
        visited += 1
        pending.extend(children[pending.pop()])
    if visited != len(ids):
        raise ValueError('cycle in joint forest')
    return tuple(edges)


def _validate(state, nbody):
    if set(state) != set(STATE):
        raise ValueError('unexpected persistent state or history fields')
    position = state['xpos']
    if position.ndim != 3 or position.dtype not in (np.float32, np.float64):
        raise ValueError('expected batched float32 or float64 xpos')
    batch = (len(position), nbody)
    for name, value in state.items():
        if value.shape != (*batch, 4 if name == 'xquat' else 3) or value.dtype != position.dtype:
            raise ValueError(f'invalid shape or dtype for {name}')
    return batch


def _view(body_ids, inputs):
    ids = _identities(body_ids)
    if set(inputs) - set(BINDING.reads) or not set(STATE).issubset(inputs):
        raise ValueError('expected maximal-joint step inputs without extra history')
    state = {name: inputs[name] for name in STATE}
    batch = _validate(state, len(ids))
    joints = _forest(ids, inputs['joints'])
    fixed, kinematic = (np.broadcast_to(inputs.get(name, False), batch) for name in ('fixed', 'kinematic'))
    if fixed.dtype != bool or kinematic.dtype != bool:
        raise ValueError('expected boolean support masks')
    mass = np.broadcast_to(inputs['mass'], batch)
    if not np.all(mass >= 0):
        raise ValueError('expected nonnegative mass')
    support = np.stack((fixed, kinematic, mass == 0), axis=-1)
    return Snapshot(ids, joints, support, state)


def save(body_ids, inputs):
    """Copy the four feedback ports from maximal-joint step inputs keyed by stable body IDs.

    active is a per-step control. Joint diagnostics do not feed back into the
    step. Supply joints (the Joint records or their Sweep), mass and any
    fixed/kinematic masks alongside the state. Every joint kind and param of
    the sweep is accepted; the joint endpoints must form a forest (each body
    at most one parent joint), else ValueError. A population with carried
    joint or sweep state (Joint('screw'), Joint('rack'), Joint('latch'), hinge
    or slider params latch, Sweep(warmstart=True), Sweep(method='wake') or
    Sweep(method='breakable')) feeds back more than these four fields, and
    this checkpoint does not hold it: NotImplementedError.
    """
    view = _view(body_ids, inputs)
    return Snapshot(view.body_ids, view.joints, view.support, {key: value.copy() for key, value in view.state.items()})


def _rows(values, count):
    if values is None:
        return np.arange(count)
    rows = np.asarray(values)
    if rows.ndim != 1 or (rows.size and rows.dtype.kind not in 'iu') or any(
            isinstance(value, (bool, np.bool_)) for value in values):
        raise ValueError('expected integer environment indices')
    if np.any(rows < 0) or np.any(rows >= count):
        raise IndexError('environment outside batch')
    return rows.astype(np.intp, copy=False)


def restore(snapshot, body_ids, inputs, *, src_ids=None, dst_ids=None):
    """Return independent feedback arrays for inputs.update(), never mutating inputs.

    Omitted index lists select their entire batch. Sources may repeat. Joint
    order is part of the model: each projection reads earlier velocity writes.
    ``snapshot`` must be the Snapshot returned by save; anything else (the dict
    of another restart tool, an np.load result) is refused with ValueError.
    """
    if not isinstance(snapshot, Snapshot):
        raise ValueError('maximal_joint_restart: saved must be the Snapshot returned by save, not '
                         f'{type(snapshot).__name__}')
    target = _view(body_ids, inputs)
    slots = {key: index for index, key in enumerate(_identities(snapshot.body_ids))}
    if slots.keys() != set(target.body_ids) or snapshot.joints != target.joints:
        raise ValueError('incompatible body identities or ordered joint topology')
    batch = _validate(snapshot.state, len(slots))
    if snapshot.state['xpos'].dtype != target.state['xpos'].dtype:
        raise ValueError('incompatible state dtype')
    if snapshot.support.shape != (*batch, 3) or snapshot.support.dtype != bool:
        raise ValueError('invalid snapshot support')
    src = _rows(src_ids, batch[0])
    dst = _rows(dst_ids, len(target.support))
    if len(src) != len(dst) or len(np.unique(dst)) != len(dst):
        raise ValueError('expected equal counts and unique destinations')
    selection = np.ix_(src, [slots[key] for key in target.body_ids])
    if not np.array_equal(snapshot.support[selection], target.support[dst]):
        raise ValueError('incompatible body support')
    result = {name: value.copy() for name, value in target.state.items()}
    for name in STATE:
        result[name][dst] = snapshot.state[name][selection]
    return result
