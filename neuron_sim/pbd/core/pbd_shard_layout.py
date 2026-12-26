"""Model-local PBD row transfers for a single snapshot of environment activity."""

from collections.abc import Iterable, Mapping
from dataclasses import dataclass, replace
from types import MappingProxyType

import numpy as np

from neuron_sim.ops.operator import Operator
from neuron_sim.runtime.shard import environment_shards
from neuron_sim.runtime import layout, step_extension
from neuron_sim.pbd.core import step_pbd
from neuron_sim.pbd.core.pbd_step_state import Plan

OPERATOR = Operator(
    name="pbd_shard_layout",
    summary="Per-environment PBD row transfers between global fields and core shards for one activity snapshot.",
    reference=(),
    kernel=(),
    static=(),
    host=("Row", "PbdShardLayout", "build"),
    device_entry=None,
    status="reference",
    internal=False,
)


@dataclass(frozen=True)
class Row:
    """Gather every input; scatter new outputs or copy the pre-step input version."""

    env: int
    shard: int
    local: int
    outputs: tuple[str, ...]
    old_outputs: tuple[str, ...]


@dataclass(frozen=True)
class PbdShardLayout:
    topology: Plan
    placement: environment_shards.EnvironmentShards
    dtypes: Mapping[str, np.dtype]
    inputs: tuple[str, ...]
    outputs: tuple[str, ...]
    enabled: tuple[bool, ...]

    def rows(self, selection: Iterable[int] | None = None) -> tuple[Row, ...]:
        """Select global IDs in caller order without compacting their physical slots."""
        ids = range(len(self.enabled)) if selection is None else selection
        result = []
        seen = set()
        for env in ids:
            shard, local = self.placement.local(env)
            if env in seen:
                raise ValueError(f'duplicate environment: {env}')
            seen.add(env)
            active = self.enabled[env]
            result.append(Row(int(env), shard, local, self.outputs if active else (), () if active else self.outputs))
        return tuple(result)


def build(model, data, groups, *, G=1) -> PbdShardLayout:
    """Use the formal advance ABI, including packed IDs and all read-before-write ports.

    Rebuild after changing activity. Groups are a core count or a partition of
    global IDs. Only the topology is shared; schedule codes travel with each row.
    """
    topology = step_pbd._plan(model)
    declarations = step_extension.declarations(model)
    if getattr(type(data), '_step_owner', None) is not declarations:
        raise ValueError('expected a PBD batch bound to this model')
    item = next(ext for ext in declarations if ext.binding.segment == step_pbd.BINDING.segment)
    if item.binding != step_pbd.BINDING:
        raise ValueError('invalid PBD binding')
    inputs, outputs = item.binding.reads, item.binding.writes
    specs = {spec.name: spec for spec in item.state}
    if specs.keys() != set(inputs) or not specs.keys() >= set(outputs):
        raise ValueError('incomplete PBD field binding')
    kinds = {'real': data.dtype, 'int': np.dtype(np.int32), 'bool': np.dtype(np.bool_)}
    shapes, dtypes = {}, {}
    for name in inputs:
        spec = specs[name]
        shapes[name] = layout.field_shapes(spec, model)[0]
        dtypes[name] = kinds[spec.kind]
        value = getattr(data, name, None)
        if (not isinstance(value, np.ndarray) or value.shape != (data.nenv, *shapes[name])
                or value.dtype != dtypes[name]):
            raise ValueError(f'invalid PBD field: {name}')
    placement = environment_shards.build(model, data, groups, G=G)
    placement = replace(placement, shapes=MappingProxyType(shapes))
    enabled = tuple(data.pbd_enabled.tolist())
    return PbdShardLayout(topology, placement, MappingProxyType(dtypes), inputs, outputs, enabled)
