"""Frame-local cable_resident → cable_rigid_exchange wiring for a coupled advance.

Pass the cable_resident unpacked result, not its target or previous grid, to
bind_exchange. The arc_frame input travels with that result. Only the
selected aggregate loads are for application; cable scratch (including
reaction) and per-link diagnostics are not additional exchange loads.
"""

from dataclasses import dataclass

import numpy as np

from neuron_sim.cable.core import cable_step_state as cable
from neuron_sim.coupling.cable_rigid.cable_rigid_exchange import static as cable_rigid_exchange
from neuron_sim.coupling.cable_rigid.cable_rigid_exchange.static import BINDING
from neuron_sim.ops.operator import Operator
from neuron_sim.types import Data

OPERATOR = Operator(
    name="cable_rigid_ports",
    summary="Frame-local wiring from the resident cable advance to the cable-to-rigid exchange for a coupled advance.",
    reference=(),
    kernel=(),
    static=(),
    host=("CURRENT", "HISTORY", "INPUTS", "FORCES", "IMPULSES", "MaterialMap", "material_map", "ExchangePorts",
          "Commit", "bind_step", "bind_exchange", "commit"),
    device_entry=None,
    status="chip",
    internal=False,
)

CURRENT = tuple(name for name in BINDING.reads if name in cable.BINDING.writes)
HISTORY = tuple(name for name in BINDING.reads if name in BINDING.writes)
INPUTS = tuple(name for name in BINDING.reads if name not in CURRENT + HISTORY)
FORCES = ('node_force', 'body_force', 'body_torque')
IMPULSES = ('node_impulse', 'body_impulse', 'angular_impulse')


@dataclass(frozen=True)
class MaterialMap:
    """Per environment: (cable ID, low arc, high arc) → (cable, left, right) slots.

    The length slot is min(left, right). Endpoint slots use cable_step_entry order,
    with -1 for an empty cable and the same slot twice for a singleton.
    """

    intervals: tuple[dict, ...]
    endpoint_slots: np.ndarray


def material_map(model, state):
    cable.validate(model, state)
    intervals = tuple({} for _ in state['cable_id'])
    endpoints = np.full(state['endpoint_id'].shape, -1, np.int32)
    for index, identity in np.ndenumerate(state['cable_id']):
        env, slot = index
        nodes = np.flatnonzero(state['node_id'][index] >= 0)
        if not nodes.size:
            continue
        if state['reverse'][index]:
            nodes = nodes[::-1]
        endpoints[index] = nodes[[0, -1]]
        arc = state['arc'][index]
        for left, right in zip(nodes[:-1], nodes[1:], strict=True):
            intervals[env][identity, arc[left], arc[right]] = (slot, left, right)
    return MaterialMap(intervals, endpoints)


@dataclass(frozen=True)
class ExchangePorts:
    cable: dict
    material: MaterialMap
    data: Data
    sources: tuple[dict, ...]


@dataclass(frozen=True)
class Commit:
    cable: dict
    history: dict
    sources: tuple[dict, ...]
    links: dict
    loads: dict


def bind_step(model, target, bindings, dt, *, previous=None, **controls):
    """Use the last commit for migration, but target payout and supports for this grid."""
    from neuron_sim.cable.core import cable_step_entry

    old = None if previous is None else previous.cable
    return cable_step_entry.bind(model, target, bindings, dt, previous=old, **controls)


def _sources(data, previous):
    rows = tuple({} for _ in data.connection_id)
    for index, identity in np.ndenumerate(data.connection_id):
        if identity < 0:
            continue
        env, _ = index
        node = data.target_node[index]
        source = (data.target_cable[index], node, data.coordinate[index] if node < 0 else None, data.body_id[index])
        if previous is not None and previous.sources[env].get(identity, source) != source:
            raise ValueError('changed connection target or body requires a fresh connection_id')
        rows[env][identity] = source
    return rows


def bind_exchange(model, current, inputs, *, previous=None):
    """Pack current geometry, external INPUTS and only the previous exchange ledger."""
    if set(inputs) != set(INPUTS):
        raise ValueError('expected only external exchange inputs')
    material = material_map(model, current)
    if previous is None:
        history = dict(committed=np.full_like(inputs['frame'], -1),
                       history_id=np.full_like(inputs['connection_id'], -1),
                       history_impulse=np.zeros_like(inputs['anchor']))
    else:
        history = previous.history
    values = {name: current[name] for name in CURRENT}
    values.update(inputs, **history)
    data = cable_rigid_exchange.pack(*(values[name] for name in BINDING.reads))
    return ExchangePorts(current, material, data, _sources(data, previous))


def _addresses(ports, links):
    """Join returned slots to this grid without searching for a material point."""
    data = ports.data
    active = links['active']
    for name in ('connection_id', 'target_cable', 'target_node', 'body_id'):
        links[name] = np.where(active, getattr(data, name), -1)
    links['segment_slot'] = np.full_like(links['left'], -1)
    for index in zip(*np.nonzero(active), strict=True):
        env, _ = index
        slot, left, right = (links[name][index] for name in ('cable_slot', 'left', 'right'))
        if (data.connection_id[index] < 0 or not 0 <= slot < data.arc.shape[1]
                or not 0 <= min(left, right) <= max(left, right) < data.arc.shape[2]
                or data.cable_id[env, slot] != data.target_cable[index]):
            raise ValueError('wrong active cable address')
        arc = data.arc[env, slot]
        node = data.target_node[index]
        if node < 0 and links['material'][index] != data.coordinate[index]:
            raise ValueError('wrong material coordinate')
        if node >= 0:
            if left != right or data.node_id[env, slot, left] != node or links['material'][index] != arc[left]:
                raise ValueError('wrong node address')
        elif left == right:
            if not np.all(ports.material.endpoint_slots[env, slot] == left) or arc[left] != data.coordinate[index]:
                raise ValueError('wrong singleton address')
        else:
            key = (data.target_cable[index], arc[left], arc[right])
            if (ports.material.intervals[env].get(key) != (slot, left, right)
                    or not arc[left] <= data.coordinate[index] <= arc[right]
                    or (arc[right] == data.coordinate[index] and right != ports.material.endpoint_slots[env, slot, 1])):
                raise ValueError('wrong material interval')
            links['segment_slot'][index] = min(left, right)


def commit(ports, result, *, loads='force'):
    """Project one exchange result into next-frame state, active addresses and one load family."""
    if loads not in ('force', 'impulse'):
        raise ValueError('select force or impulse')
    data = ports.data
    if not np.array_equal(result.committed, data.frame):
        raise ValueError('wrong exchange frame')
    if not np.array_equal(result.history_id, np.where(result.active, data.connection_id, -1)):
        raise ValueError('wrong exchange history identity')

    def outputs(names):
        values = {}
        for name in names:
            value = getattr(result, name)
            template = getattr(data, name)
            valid = value.dtype.kind == 'i' if template.dtype.kind == 'i' else value.dtype == template.dtype
            if value.shape != template.shape or not valid:
                raise ValueError(f'invalid exchange output: {name}')
            values[name] = value.copy()
        return values

    links = outputs(('active', 'cable_slot', 'left', 'right', 'fraction', 'material'))
    _addresses(ports, links)
    state = {name: value.copy() for name, value in ports.cable.items()}
    return Commit(state, outputs(HISTORY), ports.sources, links, outputs(FORCES if loads == 'force' else IMPULSES))
