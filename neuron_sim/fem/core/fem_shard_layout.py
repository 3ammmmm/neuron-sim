"""FEM migration at committed advance boundaries, in host C-order elements.

Model tables stay shared. Carry all logical nodes and elements, even if fixed,
inactive or unloaded. Substep scratch is local to the advance: allocate it
fresh on the destination, never restore a force or stress as material history.
"""

from collections.abc import Mapping
from dataclasses import dataclass
from types import MappingProxyType
from typing import Literal

import numpy as np

from neuron_sim.runtime.shard import environment_shards
from neuron_sim.runtime import layout, plan
from neuron_sim.fem.core import step_fem
from neuron_sim.fem.core import fem_step_state as fem
from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="fem_shard_layout",
    summary="Describe how a formal FEM advance batch is partitioned and migrated across environment shards.",
    reference=(),
    kernel=(),
    static=(),
    host=("Field", "FemShardLayout", "build"),
    device_entry=None,
    status="reference",
    internal=False,
)


@dataclass(frozen=True)
class Field:
    axes: tuple[str, ...]
    shape: tuple[int, ...]
    dtype: np.dtype
    lifetime: Literal['model', 'input', 'state', 'scratch']
    writable: bool


@dataclass(frozen=True)
class FemShardLayout(environment_shards.EnvironmentShards):
    """Only migrating fields have field/records addresses; env means global row."""

    fields: Mapping[str, Field]
    env_ids: tuple[int, ...]
    node_ids: tuple[int, ...]
    element_ids: tuple[int, ...]
    tets: tuple[tuple[int, ...], ...]

    def connected(self, elements):
        """Return unique node slots in first-use order and corners into that list."""
        nodes = {}
        corners = []
        seen = set()
        for value in elements:
            slot = environment_shards._index(value, len(self.tets), 'element')
            if slot in seen:
                raise ValueError('duplicate element')
            seen.add(slot)
            corners.append(tuple(nodes.setdefault(node, len(nodes)) for node in self.tets[slot]))
        return tuple(nodes), tuple(corners)

    def check(self, model, data, groups, *, G=1):
        """Check a proposed descriptor against the authoritative batch and placement."""
        if self != build(model, data, groups, G=G):
            raise ValueError('inconsistent FEM migration layout')


def build(model, data, groups, *, G=1):
    """Describe a complete partition of a logical step_fem batch, not padded rows."""
    items = plan.declarations(model)
    if items not in ((step_fem.ELASTIC,), (step_fem.HISTORY,)):
        raise ValueError('expected one formal FEM advance')
    if getattr(type(data), '_step_owner', None) is not items:
        raise ValueError('FEM batch belongs to another declaration')
    runtime = model.cast(data.dtype)
    fem.validate(runtime, data)
    if any(np.shares_memory(mesh.reference, data.position) for mesh in (model, runtime)):
        raise ValueError('position aliases reference')
    advance, = items
    placement = environment_shards.build(model, data, groups, G=G)
    fields = {}
    shapes = {}
    for spec in fem.MODEL_FIELDS:
        value = getattr(model, spec.name)
        fields[spec.name] = Field(fem.AXES[spec.name], value.shape, value.dtype, 'model', False)
    for spec in advance.state:
        name = spec.name
        writable = name in advance.binding.writes
        if name in fem.STATE:
            lifetime = 'state'
        elif name in fem.SCRATCH or (name == 'inv_mass' and writable):
            lifetime = 'scratch'
        else:
            lifetime = 'input'
        shape = layout.field_shapes(spec, model)[0]
        value = getattr(data, name)
        fields[name] = Field(fem.AXES[name], (data.nenv, *shape), value.dtype, lifetime, writable)
        if lifetime != 'scratch':
            shapes[name] = shape
    return FemShardLayout(placement.shards, placement.locations, MappingProxyType(shapes),
                          MappingProxyType(fields), tuple(map(int, data.env_id)), tuple(map(int, model.node_id)),
                          tuple(map(int, model.element_id)), tuple(tuple(map(int, row)) for row in model.tets))
