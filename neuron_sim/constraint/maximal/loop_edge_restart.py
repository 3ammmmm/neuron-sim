"""Host checkpoints for the maximal_loop_step exchange, not solver warm starts."""

from collections.abc import Mapping

import numpy as np

from neuron_sim.constraint.maximal.maximal_loop_step.static import HISTORY, STATE, LoopModel, layout
from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="loop_edge_restart",
    summary="Host checkpoints for the maximal_loop_step exchange, not solver warm starts.",
    reference=(),
    kernel=(),
    static=("save", "restore"),
    host=(),
    device_entry=None,
    status="reference",
    internal=False,
)

_FIELDS = STATE + HISTORY + ('enabled',)
_META = ('sizes', 'joint_id', 'body_id')
_TRACES = ('impulse', 'position_history', 'velocity_history')


def _topology(model, enabled):
    """Identify each fundamental cycle by its complete set of directed edges."""
    forest = [[] for _ in range(model.nbody)]
    owners = [set() for _ in range(model.nlink)]
    closure = np.zeros(model.nlink, bool)
    for slot in np.argsort(model.joint_id):
        if not enabled[slot]:
            continue
        left, right = model.body_id[slot]
        parent = {left: None}
        stack = [left]
        while stack and right not in parent:
            body = stack.pop()
            for neighbor, edge in forest[body]:
                if neighbor not in parent:
                    parent[neighbor] = (body, edge)
                    stack.append(neighbor)
        if right not in parent:
            forest[left].append((right, slot))
            forest[right].append((left, slot))
            continue
        closure[slot] = True
        route = [slot]
        while right != left:
            right, edge = parent[right]
            route.append(edge)
        cycle = frozenset((model.joint_id[index], *model.body_id[index]) for index in route)
        for index in route:
            owners[index].add(cycle)
    return owners, closure


def _check_mapping(saved, tool):
    """Refuse a checkpoint that is not a mapping of arrays (bytes or a Snapshot of another tool, a path, lists)."""
    if not isinstance(saved, Mapping):
        raise ValueError(f'{tool}: saved must be the arrays returned by save (a mapping, or np.load of them), not '
                         f'{type(saved).__name__}')
    plain = sorted(str(name) for name, value in saved.items() if not isinstance(value, np.ndarray))
    if plain:
        raise ValueError(f'{tool}: checkpoint fields {plain} are not arrays')


def _check_layout(model, arrays, nenv, dtype):
    for spec, shape, kind in layout(model, nenv, dtype):
        if spec.name in arrays:
            value = arrays[spec.name]
            if value.shape != shape or value.dtype != kind:
                raise ValueError(f'invalid loop field {spec.name}')


def _residents(resident, nenv, nlink):
    """``resident`` as a ``(nenv, nlink)`` bool array, or None."""
    if resident is None:
        return None
    value = np.asarray(resident)
    if value.shape != (nenv, nlink) or value.dtype != np.bool_:
        raise ValueError(f'expected resident of shape {(nenv, nlink)} and dtype bool')
    return value


def _active(owners, enabled, resident):
    """Cycle edges, plus the enabled resident edges when ``resident`` (one row) is given."""
    cycle = np.array([bool(group) for group in owners], bool)
    return cycle if resident is None else cycle | (enabled & resident)


def _check_history(model, arrays, env, resident=None):
    owners, closure = _topology(model, arrays['enabled'][env])
    active = _active(owners, arrays['enabled'][env], resident)
    if not (np.array_equal(active, arrays['active'][env]) and np.array_equal(closure, arrays['closure'][env])):
        raise ValueError('saved active or closure does not match enabled graph'
                         + ('' if resident is None else ' and resident edges'))
    ids = arrays['history_id'][env]
    valid = ids != -1
    if (np.any(valid & (~active | (ids != model.joint_id))) or not np.array_equal(
            arrays['history_body_id'][env], np.where(valid[:, None], model.body_id, -1))):
        raise ValueError('invalid loop history identity')
    return owners


def save(model, data, *, resident=None):
    """Snapshot committed rows as independent arrays suitable for np.savez.

    enabled describes the saved graph only. All other read-only inputs and
    derived response blocks belong to the destination, not the checkpoint.

    ``resident`` (``(nenv, nlink)`` bool, optional) is the resident edge mask
    of a supported loop (supported_loop_step), where an edge is active when it
    lies on a cycle or is enabled and resident. It is then checked against the
    saved active edges and kept in the checkpoint as ``resident``. Without it
    an edge is active only on a cycle, as in maximal_loop_step.
    """
    arrays = {name: getattr(data, name).copy() for name in _FIELDS}
    _check_layout(model, arrays, data.nenv, data.dtype)
    resident = _residents(resident, data.nenv, model.nlink)
    for env in range(data.nenv):
        _check_history(model, arrays, env, None if resident is None else resident[env])
    sizes = np.array([model.nbody, model.position_iterations, model.velocity_iterations], np.int64)
    extra = {} if resident is None else {'resident': resident.copy()}
    return dict(arrays, **extra, sizes=sizes, joint_id=model.joint_id.copy(), body_id=model.body_id.copy())


def _ids(values, count):
    indices = np.asarray(values)
    if indices.ndim != 1 or (indices.size and indices.dtype.kind not in 'iu') or any(
            isinstance(value, (bool, np.bool_)) for value in values):
        raise ValueError('expected one-dimensional integer environment IDs')
    if np.any(indices < 0) or np.any(indices >= count):
        raise IndexError('environment ID outside batch')
    return indices.astype(np.intp, copy=False)


def restore(model, target, saved, *, src_ids=None, dst_ids=None, resident=None):
    """Return new data for the target's current enabled graph and inputs.

    By default restore all rows by index, or just dst_ids by index. Repeated
    sources are allowed. Active edges without matching history keep sentinel
    IDs and zero traces until the next maximal_loop_step commit.

    ``resident`` (``(target.nenv, nlink)`` bool, optional) is the target's
    resident edge mask of a supported loop: restored edges are then active on a
    cycle or when enabled and resident, and an active resident edge keeps its
    saved history when the saved edge had one between the same directed
    endpoints, whatever its cycles. A checkpoint saved with ``resident`` is
    checked against its own mask. Other edges keep their history only when
    their fundamental cycle sets are unchanged. A checkpoint that is not the
    mapping of save (or np.load of it) is refused with ValueError.
    """
    _check_mapping(saved, 'loop_edge_restart')
    keys = set(saved)
    if keys != set(_META + _FIELDS) and keys != set(_META + _FIELDS + ('resident',)):
        raise ValueError('unexpected loop checkpoint fields')
    arrays = dict(saved)
    sizes = arrays['sizes']
    if sizes.shape != (3,) or sizes.dtype.kind not in 'iu':
        raise ValueError('invalid loop checkpoint sizes')
    source = LoopModel(sizes[0], arrays['body_id'], arrays['joint_id'], *sizes[1:])
    if tuple(sizes) != (model.nbody, model.position_iterations, model.velocity_iterations):
        raise ValueError('incompatible body count or iteration counts')
    nenv = len(arrays['xpos'])
    _check_layout(source, arrays, nenv, target.dtype)
    _check_layout(model, vars(target), target.nenv, target.dtype)
    saved_resident = _residents(arrays.get('resident'), nenv, source.nlink)
    resident = _residents(resident, target.nenv, model.nlink)
    if src_ids is None and dst_ids is None and nenv != target.nenv:
        raise ValueError('different batch sizes require an explicit mapping')
    if src_ids is None:
        src_ids = np.arange(nenv) if dst_ids is None else dst_ids
    src = _ids(src_ids, nenv)
    dst = _ids(src if dst_ids is None else dst_ids, target.nenv)
    if len(src) != len(dst) or len(np.unique(dst)) != len(dst):
        raise ValueError('expected one distinct destination per source')

    result = target.replace(**{spec.name: getattr(target, spec.name).copy()
                               for spec, _, _ in layout(model, target.nenv, target.dtype)})
    for name in STATE:
        getattr(result, name)[dst] = arrays[name][src]
    slots = {joint: slot for slot, joint in enumerate(source.joint_id)}
    for old, new in zip(src, dst, strict=True):
        previous = _check_history(source, arrays, old, None if saved_resident is None else saved_resident[old])
        current, closure = _topology(model, target.enabled[new])
        row = None if resident is None else resident[new]
        active = _active(current, target.enabled[new], row)
        result.closure[new] = closure
        result.active[new] = active
        result.response[new] = 0
        result.no_response[new] = True
        result.history_id[new] = -1
        result.history_body_id[new] = -1
        for name in _TRACES:
            getattr(result, name)[new] = 0
        for slot, owners in enumerate(current):
            prior = slots.get(model.joint_id[slot])
            if not active[slot] or prior is None or arrays['history_id'][old, prior] == -1:
                continue
            if row is not None and row[slot]:
                if not np.array_equal(source.body_id[prior], model.body_id[slot]):
                    continue
            elif not owners or owners != previous[prior]:
                continue
            result.history_id[new, slot] = model.joint_id[slot]
            result.history_body_id[new, slot] = model.body_id[slot]
            for name in _TRACES:
                getattr(result, name)[new, ..., slot, :] = arrays[name][old, ..., prior, :]
    return result
