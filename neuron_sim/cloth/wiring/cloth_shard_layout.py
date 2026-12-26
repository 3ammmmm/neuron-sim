"""Byte copy plans for the attached cloth advance between snapshots of resident batches.

``sim.tool('cloth_shard_layout', shards=...)`` binds the simulation's cloth advance to the given
``shard_state_migration.Shard`` placements and returns the ``ClothLayout``; with ``source=`` (an earlier
layout) it returns ``plan_copies(source, layout, selected)`` instead. The plan covers the base cloth step
state only: when ``Options`` declares further cloth fields or selects another step, the tool raises
``NotImplementedError``.

When another attached topic declares a field name cloth also declares, ``Sim.attach`` stores the cloth
field as ``cloth_<name>``. The layout keeps the names cloth declares; each ``Copy.field`` of a plan names
the batch field that holds it.
"""

from dataclasses import replace

from neuron_sim.cloth.core import cloth_shard_layout
from neuron_sim.cloth.core import cloth_step_state as state
from neuron_sim.cloth.core import step_cloth
from neuron_sim.cloth.wiring import _glue
from neuron_sim.runtime import attach, step_extension


def _renamed(spec, name):
    return replace(spec, name=name, put=name if spec.put == spec.name else spec.put)


def _declared(sim, advance):
    """``advance`` with its fields under the names cloth declares, not the batch fields ``Sim.attach`` chose."""
    short = {field: name for name, field in step_extension.qualified_names(sim, 'cloth').items()}
    if not short:
        return advance
    fields = tuple(_renamed(spec, short.get(spec.name, spec.name)) for spec in advance.state)
    return replace(advance, state=fields, stored_as=())


def run(sim, shards, source=None, selected=None):
    model, _ = _glue.cloth(sim)
    attached, = (item for item in step_extension.declarations(sim._model)
                 if isinstance(item, step_cloth.ClothAdvance))
    advance = _declared(sim, attached)
    extra = sorted({spec.name for spec in advance.state} - set(state.STATE + state.SCRATCH))
    if extra or advance.binding != replace(state.BINDING, segment='cloth_step_entry'):
        raise NotImplementedError('cloth_shard_layout: copies the base cloth advance only'
                                  + (f', not {", ".join(extra)}' if extra else ''))
    layout = cloth_shard_layout.build(model, advance, shards)
    if source is None:
        return layout
    return tuple(replace(copy, field=attach.field(sim, 'cloth', copy.field))
                 for copy in cloth_shard_layout.plan_copies(source, layout, selected))
