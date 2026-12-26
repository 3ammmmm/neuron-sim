"""Describe supported-loop transfers between independent shard snapshots."""

from dataclasses import dataclass

import numpy as np

from neuron_sim.runtime.shard.shard_state_migration import Slot, plan_migration
from neuron_sim.constraint.maximal.maximal_loop_step import static as base
from neuron_sim.constraint.maximal.supported_loop_step import static as loop
from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="partition_closed_loop",
    summary="Describe supported-loop transfers between independent shard snapshots.",
    reference=(),
    kernel=(),
    static=(),
    host=("Address", "Move", "plan_closed_loop"),
    device_entry=None,
    status="reference",
    internal=False,
)

_TOPOLOGY = {'loop_enabled', 'loop_resident', 'loop_active', 'loop_cycle', 'loop_closure'}
_ROUNDS = {'loop_position_history', 'loop_velocity_history'}
_BODY = tuple('loop_' + name for name in (*base.STATE, 'inv_mass', 'inv_inertia', 'fixed', 'kinematic'))
_HISTORY = set(loop.ADVANCE.binding.writes) - _TOPOLOGY - set(_BODY)


@dataclass(frozen=True, slots=True)
class Address:
    slot: Slot
    field: str
    edge: int | None = None

    @property
    def index(self):
        """NumPy index relative to the field on slot.core, including all rounds."""
        if self.edge is None:
            return (self.slot.local,)
        if self.field in _ROUNDS:
            return self.slot.local, slice(None), self.edge
        return self.slot.local, self.edge


@dataclass(frozen=True, slots=True)
class Move:
    env_id: int
    source: Address | None
    target: Address
    fill: int | bool | None = None
    history_valid: bool | None = None


def _check(graph, shards, batches):
    precision = None
    for shard in shards:
        if not shard.nenv:
            continue
        data = batches[shard.core]
        dtype = np.dtype(data.dtype)
        if dtype not in (np.dtype('float32'), np.dtype('float64')) or (precision is not None and dtype != precision):
            raise ValueError('incompatible loop precision')
        precision = dtype
        if data.nenv < shard.nenv:
            raise ValueError('missing live loop rows')
        for spec, shape, dtype in loop.layout(graph, data.nenv, data.dtype):
            value = getattr(data, spec.name)
            if value.shape != shape or value.dtype != dtype:
                raise ValueError(f'incompatible {spec.name}')


def _valid(data, row, edge, graph, topology, dest, slot):
    if not (data.loop_enabled[row, edge] and data.loop_active[row, edge]
            and data.loop_history_id[row, edge] == graph.joint_id[edge]
            and np.array_equal(data.loop_history_body_id[row, edge], graph.body_id[edge])
            and topology.loop_enabled[dest, slot] and topology.loop_active[dest, slot]):
        return False
    resident = data.loop_resident[row, edge]
    if resident != topology.loop_resident[dest, slot]:
        return False
    return bool(resident or (data.loop_cycle[row, edge] and topology.loop_cycle[dest, slot]
                             and data.loop_closure[row, edge] == topology.loop_closure[dest, slot]))


def plan_closed_loop(model, before, after, batches, *, target_model=None, topology=None) -> tuple[Move, ...]:
    """Plan copies from core-indexed committed batches using shard_state_migration.Shard.

    A pure repartition carries topology with the global row. For a transition,
    supply fresh target-order topology batches (not recycled destination buffers).
    Their five topology fields remain in place; other fields are copied or filled.
    Invalid history has no source. Read all sources before overwriting old slots.
    """
    graph = loop.loop_model(model)
    target = graph if target_model is None else loop.loop_model(target_model)
    if (graph.nbody, graph.position_iterations, graph.velocity_iterations) != (
            target.nbody, target.position_iterations, target.velocity_iterations):
        raise ValueError('incompatible body or history layout')
    edges = {identity: edge for edge, identity in enumerate(graph.joint_id)}
    if edges.keys() != set(target.joint_id):
        raise ValueError('incompatible joint IDs')
    order = [edges[identity] for identity in target.joint_id]
    if not np.array_equal(graph.body_id[order], target.body_id):
        raise ValueError('incompatible directed endpoints')

    before, after = tuple(before), tuple(after)
    mapping = plan_migration(before, after)
    _check(graph, before, batches)
    if topology is not None:
        _check(target, after, topology)
    moves = []
    for transfer in mapping.transfers:
        env, src, dst = transfer.env_id, transfer.source, transfer.target
        if dst is None:
            continue
        data = batches[src.core]
        current = data if topology is None else topology[dst.core]
        if np.dtype(current.dtype) != np.dtype(data.dtype):
            raise ValueError('incompatible loop precision')
        for name in _BODY:
            moves.append(Move(env, Address(src, name), Address(dst, name)))
        for slot, edge in enumerate(order):
            dest, index = (src.local, edge) if topology is None else (dst.local, slot)
            valid = _valid(data, src.local, edge, graph, current, dest, index)
            for spec in loop.ADVANCE.state:
                name = spec.name
                if name in _BODY or (topology is not None and name in _TOPOLOGY):
                    continue
                address = Address(dst, name, slot)
                if name in _HISTORY and not valid:
                    fill = True if name == 'loop_no_response' else spec.zero
                    moves.append(Move(env, None, address, fill, False))
                else:
                    moves.append(Move(env, Address(src, name, edge), address,
                                      history_valid=valid if name in _HISTORY else None))
    return tuple(moves)
