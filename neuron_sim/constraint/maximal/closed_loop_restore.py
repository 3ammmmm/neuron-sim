"""Checkpoint supported_loop_step at a committed boundary, without projection."""

import numpy as np

from neuron_sim.constraint.maximal.supported_loop_step import static as schema
from neuron_sim.constraint.maximal.loop_edge_restart import _check_mapping, _ids, _topology
from neuron_sim.constraint.maximal.maximal_loop_step.static import HISTORY, STATE
from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="closed_loop_restore",
    summary="Checkpoint supported_loop_step at a committed boundary, without projection.",
    reference=(),
    kernel=(),
    static=(),
    host=("save", "restore"),
    device_entry=None,
    status="reference",
    internal=False,
)

_STATE = tuple('loop_' + name for name in STATE)
_FIELDS = _STATE + tuple('loop_' + name for name in HISTORY) + ('loop_cycle', 'loop_enabled', 'loop_resident')
_TRACES = ('loop_impulse', 'loop_position_history', 'loop_velocity_history')


def _check_layout(graph, arrays, count, dtype, *, archive=False):
    for spec, shape, kind in schema.layout(graph, count, dtype):
        if archive and spec.name not in _FIELDS:
            continue
        value = arrays.get(spec.name)
        if not isinstance(value, np.ndarray) or value.shape != shape or value.dtype != kind:
            raise ValueError(f'invalid supported loop field {spec.name}')


def _ownership(graph, arrays, row):
    enabled = arrays['loop_enabled'][row]
    resident = arrays['loop_resident'][row]
    owners, closure = _topology(graph, enabled)
    cycle = np.array([bool(group) for group in owners], bool)
    supports = {(graph.joint_id[slot], *graph.body_id[slot]) for slot in np.flatnonzero(resident)}
    return supports, owners, cycle, closure, cycle | (enabled & resident)


def _check_history(graph, arrays, row):
    supports, owners, cycle, closure, active = _ownership(graph, arrays, row)
    for name, expected in (('loop_cycle', cycle), ('loop_closure', closure), ('loop_active', active)):
        if not np.array_equal(arrays[name][row], expected):
            raise ValueError(f'inconsistent saved {name}')
    ids = arrays['loop_history_id'][row]
    valid = ids != -1
    if (np.any(valid & (~active | (ids != graph.joint_id))) or not np.array_equal(
            arrays['loop_history_body_id'][row], np.where(valid[:, None], graph.body_id, -1))):
        raise ValueError('invalid supported loop history identity')
    return supports, owners


def save(model, data):
    """Return detached np.savez fields. Input masks describe the saved topology only."""
    graph = schema.loop_model(model)
    _check_layout(graph, vars(data), data.nenv, data.dtype)
    arrays = {name: getattr(data, name).copy() for name in _FIELDS}
    for row in range(data.nenv):
        _check_history(graph, arrays, row)
    sizes = np.array([graph.nbody, graph.position_iterations, graph.velocity_iterations], np.int64)
    return dict(arrays, sizes=sizes, joint_id=graph.joint_id.copy(), body_id=graph.body_id.copy())


def restore(model, target, saved, *, src_ids=None, dst_ids=None):
    """Restore into the destination's inputs, retaining only owned edge histories.

    Body indices are stable. Resident identity is the directed joint, independent
    of cycle membership. Other edges require identical fundamental cycle sets.
    Missing histories stay at -1 with zero traces until the next advance.
    A checkpoint that is not the mapping of save (or np.load of it) is refused
    with ValueError.
    """
    graph = schema.loop_model(model)
    _check_mapping(saved, 'closed_loop_restore')
    if set(saved) != set(_FIELDS) | {'sizes', 'joint_id', 'body_id'}:
        raise ValueError('unexpected supported loop checkpoint fields')
    arrays = dict(saved)
    sizes = np.asarray(arrays['sizes'])
    if sizes.dtype.kind not in 'iu' or not np.array_equal(
            sizes, [graph.nbody, graph.position_iterations, graph.velocity_iterations]):
        raise ValueError('incompatible body or iteration counts')
    source = schema.LoopModel(graph.nbody, arrays['body_id'], arrays['joint_id'], *sizes[1:])
    count = np.shape(arrays['loop_xpos'])[0] if np.ndim(arrays['loop_xpos']) else 0
    _check_layout(source, arrays, count, target.dtype, archive=True)
    _check_layout(graph, vars(target), target.nenv, target.dtype)
    if src_ids is None and dst_ids is None and count != target.nenv:
        raise ValueError('different batch sizes require an explicit mapping')
    if src_ids is None:
        src_ids = np.arange(count) if dst_ids is None else dst_ids
    src = _ids(src_ids, count)
    dst = _ids(src if dst_ids is None else dst_ids, target.nenv)
    if len(src) != len(dst) or len(np.unique(dst)) != len(dst):
        raise ValueError('expected one distinct destination per source')

    result = target.replace(**{spec.name: getattr(target, spec.name).copy() for spec in schema.ADVANCE.state})
    for name in _STATE:
        getattr(result, name)[dst] = arrays[name][src]
    result.loop_response[dst] = 0
    result.loop_no_response[dst] = True
    result.loop_history_id[dst] = -1
    result.loop_history_body_id[dst] = -1
    for name in _TRACES:
        getattr(result, name)[dst] = 0
    slots = {joint: slot for slot, joint in enumerate(source.joint_id)}
    for old, new in zip(src, dst, strict=True):
        previous_supports, previous = _check_history(source, arrays, old)
        supports, current, cycle, closure, active = _ownership(graph, vars(target), new)
        if supports != previous_supports:
            raise ValueError('resident joint IDs or directed endpoints do not match')
        result.loop_cycle[new] = cycle
        result.loop_closure[new] = closure
        result.loop_active[new] = active
        for slot in np.flatnonzero(active):
            prior = slots.get(graph.joint_id[slot])
            if prior is None or arrays['loop_history_id'][old, prior] == -1:
                continue
            if not target.loop_resident[new, slot] and previous[prior] != current[slot]:
                continue
            result.loop_history_id[new, slot] = graph.joint_id[slot]
            result.loop_history_body_id[new, slot] = graph.body_id[slot]
            for name in _TRACES:
                getattr(result, name)[new, ..., slot, :] = arrays[name][old, ..., prior, :]
    return result
