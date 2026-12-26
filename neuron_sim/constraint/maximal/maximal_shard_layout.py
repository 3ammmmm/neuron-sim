"""Field-relative transfers for the independent maximal-coordinate population."""

from dataclasses import dataclass, replace
from types import MappingProxyType

import numpy as np

from neuron_sim.runtime.shard import environment_shards
from neuron_sim.runtime import layout, plan
from neuron_sim.constraint.maximal import step_maximal_joint
from neuron_sim.constraint.maximal.maximal_joint_step.static import Joint
from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="maximal_shard_layout",
    summary="Field-relative transfers for the independent maximal-coordinate population.",
    reference=(),
    kernel=(),
    static=(),
    host=("Transfer", "MaximalShardLayout", "build"),
    device_entry=None,
    status="reference",
    internal=False,
)


@dataclass(frozen=True)
class Transfer:
    field: str
    shard: int
    source: slice
    destination: slice


@dataclass(frozen=True)
class MaximalShardLayout:
    rows: environment_shards.EnvironmentShards
    joints: tuple[Joint, ...]

    def copies(self):
        """Global to local, repeated each frame so loads and supports stay current."""
        for name in step_maximal_joint.BINDING.reads:
            for env in range(len(self.rows.locations)):
                address = self.rows.field(name, env)
                yield Transfer(name, address.shard, address.global_span, address.local_span)

    def restores(self, groups, topologies):
        """Check all returned row and edge identities before exposing any writes."""
        self.rows.check_inverse(groups)
        for _, joints in zip(self.rows.shards, topologies, strict=True):
            if tuple(joints) != self.joints:
                raise ValueError('maximal joint topology mismatch')
        for name in step_maximal_joint.BINDING.writes:
            for env in range(len(self.rows.locations)):
                address = self.rows.field(name, env)
                yield Transfer(name, address.shard, address.local_span, address.global_span)


def build(model, data, groups, *, G=1):
    """Describe C-order element spans on a formally bound, unpadded batch.

    Only a population without carried joint or sweep state is described (its binding is the plain
    step binding); one that carries state raises ``NotImplementedError`` naming the carried ports.
    """
    items = plan.declarations(model)
    advances = [item for item in items if isinstance(item, step_maximal_joint.MaximalJointAdvance)]
    if len(advances) != 1 or getattr(type(data), '_step_owner', None) is not items:
        raise ValueError('expected a bound maximal joint batch for this model')
    item = advances[0]
    if item.phase != 'advance':
        raise ValueError('invalid maximal joint binding')
    if item.binding != step_maximal_joint.BINDING:
        carried = [name for name in item.binding.writes if name not in step_maximal_joint.BINDING.writes]
        raise NotImplementedError(f'maximal_shard_layout: the population carries {", ".join(carried) or "state"} '
                                  'between steps, which these transfers do not move')
    rows = environment_shards.build(model, data, groups, G=G)
    shapes = {}
    for spec in item.state:
        shape = layout.field_shapes(spec, model)[0]
        array = getattr(data, spec.name)
        dtype = np.bool_ if spec.kind == 'bool' else data.dtype
        if array.shape != (data.nenv, *shape) or array.dtype != dtype:
            raise ValueError(f'invalid maximal field: {spec.name}')
        if spec.name in item.binding.writes and any(
            np.shares_memory(array, base) for base in (data.xpos, data.xquat, data.qpos, data.qvel)
        ):
            raise ValueError(f'{spec.name} overlaps base state')
        shapes[spec.name] = shape
    if shapes.keys() != set(item.binding.reads + item.binding.writes):
        raise ValueError('incomplete maximal joint layout')
    return MaximalShardLayout(replace(rows, shapes=MappingProxyType(shapes)), item.joints)
