"""Frame distance inputs and ordered two-sided PBD/rigid device routes."""

from dataclasses import dataclass
from types import SimpleNamespace

import numpy as np

from neuron_sim.coupling.pbd_rigid.pbd_rigid_exchange import static as exchange
from neuron_sim.pbd.core import pbd_step_state as step
from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="pbd_rigid_ports",
    summary="Frame distance inputs and ordered two-sided routes between PBD nodes and rigid bodies.",
    reference=(),
    kernel=(),
    static=(),
    host=("bind_distance", "JointPorts", "bind_joint"),
    device_entry=None,
    status="chip",
    internal=False,
)


def _pairs(plan):
    return [tuple(sorted((plan.node_id[left], plan.node_id[right]))) for left, right in plan.distance]


def bind_distance(current: step.StepState, previous: step.StepState | None = None, *, reset=None) -> step.StepState:
    """Bind history only; current kinematics are already in current node order.

    Pass the immediately preceding committed frame in unchanged environment order.
    history_slot is a candidate source, not the device's final claimed_slot.
    The returned state feeds pbd_step_entry directly, including unscaled lambda.
    """
    current.validate()
    plan = current.plan
    if current.committed or plan.mode != 'frame':
        raise ValueError('expected an uncommitted frame input')
    data = {name: value.copy() for name, value in current.data.items()}
    result = step.StepState(plan, data)
    count = len(data['position'])
    if reset is None:
        reset = np.zeros(count, bool)
    if reset.shape != (count,) or reset.dtype != np.bool_:
        raise ValueError('expected boolean reset per environment')
    for name in ('history_valid', 'history_multiplier', 'history_compliance', 'history_timestep'):
        data[name].fill(0)
    data['history_slot'].fill(-1)
    if previous is None or not plan.warm_start or not plan.iterations:
        return result
    if not previous.committed or previous.plan.mode != 'frame':
        raise ValueError('expected a committed frame history')
    previous.validate()
    old = previous.data
    if len(old['position']) != count or old['position'].dtype != data['position'].dtype:
        raise ValueError('history environment count or precision changed')

    before, after = _pairs(previous.plan), _pairs(plan)
    edges = plan.endpoints('distance')
    eligible = data['distance_valid'] & data['valid'][:, edges].all(-1) & data['dynamic'][:, edges].any(-1)
    data['history_timestep'][~reset] = old['history_timestep'][~reset]
    for env in np.flatnonzero(~reset):
        sources = {old['distance_id'][env, slot]: slot for slot in np.flatnonzero(old['history_valid'][env])}
        for target in np.flatnonzero(eligible[env]):
            index = env, target
            source = sources.get(data['distance_id'][index])
            if source is None or before[source] != after[target]:
                continue
            origin = env, source
            compliance = old['history_compliance'][origin]
            if (old['distance_rest'][origin] != data['distance_rest'][index]
                    or (compliance == 0) != (data['distance_compliance'][index] == 0)):
                continue
            data['history_slot'][index] = source
            data['history_valid'][index] = True
            data['history_multiplier'][index] = old['history_multiplier'][origin]
            data['history_compliance'][index] = compliance
    return result


def _slots(ids, endpoints):
    if endpoints.dtype.kind not in 'iu':
        raise ValueError('expected integer endpoint IDs')
    lookup = {int(key): slot for slot, key in enumerate(ids)}
    try:
        slots = [lookup[int(key)] for key in endpoints.flat]
    except KeyError as error:
        raise ValueError(f'unknown endpoint ID: {error.args[0]}') from error
    return np.asarray(slots, np.intp).reshape(endpoints.shape)


@dataclass(frozen=True)
class JointPorts:
    """Exchange launch pair and ordered scatter targets for correction, translation and rotation."""

    spec: object
    data: SimpleNamespace
    bindings: np.ndarray
    body_id: np.ndarray
    binding = exchange.BINDING


def bind_joint(current: step.StepState, predicted_position, *, rigid_id, link_nodes, link_bodies,
               history: exchange.History | None = None, **fields) -> JointPorts:
    """Resolve persistent endpoints; all other joint fields follow exchange.BINDING.

    link_nodes (C,W) and link_bodies (C,) contain IDs, not slots. Keep weights
    in link_nodes order. Only the device matches the previous solved records;
    they never seed the joint multiplier. Supply the free prediction explicitly.
    """
    current.validate()
    data = current.data
    if current.committed or not len(data['position']):
        raise ValueError('expected a nonempty uncommitted step')
    if link_nodes.ndim != 2 or link_bodies.shape != (len(link_nodes),) or rigid_id.ndim != 1:
        raise ValueError('invalid joint endpoint axes')
    node_id = np.asarray(current.plan.node_id, dtype=np.uint64)
    bindings = _slots(node_id, link_nodes)
    body_id = _slots(rigid_id, link_bodies)
    spec, packed = exchange.bind(
        timestep=data['timestep'][0], position=data['original_position'], predicted_position=predicted_position,
        inv_mass=data['inv_mass'], valid=data['valid'], node_id=node_id, rigid_id=rigid_id,
        bindings=bindings, body_id=body_id, history=history, **fields,
    )
    return JointPorts(spec, packed, bindings, body_id)
