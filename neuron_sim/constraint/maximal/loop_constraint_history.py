"""Plan supported-loop history transfers without touching state or projection traces."""

from dataclasses import dataclass

import numpy as np

from neuron_sim.constraint.maximal.closed_loop_restore import _check_history, _ownership
from neuron_sim.constraint.maximal.supported_loop_step import static as schema
from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="loop_constraint_history",
    summary="Plan supported-loop history transfers without touching state or projection traces.",
    reference=(),
    kernel=(),
    static=(),
    host=("HistoryPlan", "plan"),
    device_entry=None,
    status="reference",
    internal=False,
)


@dataclass(frozen=True)
class HistoryPlan:
    """Environment-major masks in destination order, except invalidate in source order."""

    loop_cycle: np.ndarray
    loop_closure: np.ndarray
    loop_active: np.ndarray
    source_slot: np.ndarray
    initialize: np.ndarray
    invalidate: np.ndarray


def _fields(graph, data, *, committed):
    names = {'loop_enabled', 'loop_resident'}
    if committed:
        names.update(('loop_cycle', 'loop_closure', 'loop_active', 'loop_history_id', 'loop_history_body_id'))
    arrays = vars(data)
    for spec, shape, dtype in schema.layout(graph, data.nenv, data.dtype):
        if spec.name in names:
            value = arrays.get(spec.name)
            if not isinstance(value, np.ndarray) or value.shape != shape or value.dtype != dtype:
                raise ValueError(f'invalid supported loop field {spec.name}')
    return arrays


def plan(model, data, *, previous=None) -> HistoryPlan:
    """Match current declarations against the immediately preceding (model, committed data).

    A nonnegative source_slot selects one prior history for both layers. Active
    slots without a source initialize on advance; inactive slots stay empty.
    Only unclaimed valid old slots are invalidated, including removed joints.
    Any number of resident joints per environment is accepted, as in
    supported_loop_step.
    """
    graph = schema.loop_model(model)
    current = _fields(graph, data, committed=False)
    shape = (data.nenv, graph.nlink)
    cycle = np.empty(shape, bool)
    closure = np.empty(shape, bool)
    active = np.empty(shape, bool)
    source = np.full(shape, -1, np.int32)
    invalidate = np.empty((data.nenv, 0), bool)
    if previous is not None:
        prior_model, prior_data = previous
        prior = schema.loop_model(prior_model)
        if prior_data.nenv != data.nenv:
            raise ValueError('expected matching environment counts')
        old = _fields(prior, prior_data, committed=True)
        invalidate = old['loop_history_id'] != -1
        slots = {(joint, *prior.body_id[slot]): slot for slot, joint in enumerate(prior.joint_id)}

    for row in range(data.nenv):
        supports, owners, cycle[row], closure[row], active[row] = _ownership(graph, current, row)
        if previous is None:
            continue
        old_supports, old_owners = _check_history(prior, old, row)
        for slot in np.flatnonzero(active[row]):
            key = (graph.joint_id[slot], *graph.body_id[slot])
            origin = slots.get(key)
            if origin is None or old['loop_history_id'][row, origin] == -1:
                continue
            if (key in supports) != (key in old_supports):
                continue
            if key not in supports and owners[slot] != old_owners[origin]:
                continue
            source[row, slot] = origin
            invalidate[row, origin] = False
    return HistoryPlan(cycle, closure, active, source, active & (source == -1), invalidate)
