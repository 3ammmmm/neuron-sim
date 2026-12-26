"""Field-relative C-order transfers for the formal Cartesian SPH extension."""

from dataclasses import dataclass, replace
from types import MappingProxyType

from neuron_sim.ops.operator import Operator
from neuron_sim.runtime.shard import environment_shards
from neuron_sim.runtime import layout, plan
from neuron_sim.sph.core.step_sph import host as step_sph
from neuron_sim.sph.core import sph_step_state as step

OPERATOR = Operator(
    name="sph_shard_layout",
    summary="Per-shard field transfers that split and reassemble an SPH batch.",
    reference=(),
    kernel=(),
    static=(),
    host=("Transfer", "SphShardLayout", "build"),
    device_entry=None,
    status="reference",
    internal=False,
)

_PARTICLES = frozenset('sph_' + name for name in (*step.STATE, 'external_force') if name != 'next_id')
_CACHE = frozenset('sph_' + name for name in (*step.CACHE, 'cache_pair_valid'))


@dataclass(frozen=True)
class Transfer:
    """One field in scalar elements. No source means fill the destination."""

    name: str
    shard: int
    source: slice | None
    target: slice
    fill: int | None


@dataclass(frozen=True)
class SphShardLayout:
    placement: environment_shards.EnvironmentShards
    fields: tuple[layout.FieldSpec, ...]

    def _row(self, env, reverse):
        for spec in self.fields:
            address = self.placement.field(spec.name, env)
            source, target = address.global_span, address.local_span
            if reverse:
                source, target = target, source
            if spec.name in _CACHE or (not reverse and spec.name not in step_sph.BINDING.reads):
                yield Transfer(spec.name, address.shard, None, target, spec.zero)
            else:
                yield Transfer(spec.name, address.shard, source, target, None)

    def split(self, env):
        """Copy state and current inputs; initialize all search and diagnostic slots."""
        return tuple(self._row(env, False))

    def reassemble(self, env):
        """Return updated rows including local-slot diagnostics, never a search cache."""
        return tuple(self._row(env, True))

    def particles(self, env, slots, *, reverse=False):
        """Sparse particle payload only, not a substitute for whole-row cache invalidation."""
        slots = tuple(slots)
        transfers = []
        for spec in self.fields:
            if spec.name not in _PARTICLES:
                continue
            for address in self.placement.records(spec.name, env, slots):
                source, target = address.global_span, address.local_span
                if reverse:
                    source, target = target, source
                transfers.append(Transfer(spec.name, address.shard, source, target, None))
        return tuple(transfers)


def build(model, data, groups, *, G=1):
    """Partition an enabled batch without reading particle values or retaining buffers.

    Particle and wall endpoints are slot numbers, not flat addresses. Keep slots
    fixed. Clearing cache_smoothing_length to zero forces a rebuild even when
    every particle is inactive (the formal support radius is strictly positive).
    """
    config = step_sph._config(model)
    items = plan.declarations(model)
    if getattr(type(data), '_step_owner', None) is not items:
        raise ValueError('SPH batch belongs to another model')
    extension, = (item for item in items if item.binding == step_sph.BINDING)
    fields = extension.state
    if fields != tuple(step_sph._field(spec, config) for spec in step_sph._SPECS):
        raise ValueError('invalid SPH field layout')
    placement = environment_shards.build(model, data, groups, G=G)
    shapes = {spec.name: layout.field_shapes(spec, model)[0] for spec in fields}
    return SphShardLayout(replace(placement, shapes=MappingProxyType(shapes)), fields)
