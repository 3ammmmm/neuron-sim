"""Copy plans through sim.tool('cloth_shard_layout') against the unit on the attached advance."""

import pytest

import neuron_sim as ns
from neuron_sim import ops
from neuron_sim.cloth.core import cloth_shard_layout
from neuron_sim.cloth.core import step_cloth
from neuron_sim.runtime import attach, step_extension
from neuron_sim.runtime.shard.shard_state_migration import Shard
from neuron_sim.sim import Sim
from tests.cloth.wiring.case import DT, attached, panel

BEFORE = [Shard(0, 3, ((0, 0), (1, 1), (2, 2)))]
AFTER = [Shard(1, 2, ((2, 0), (0, 1))), Shard(4, 1, ((1, 0),))]


def _advance(sim):
    advance, = (item for item in step_extension.declarations(sim._model)
                if isinstance(item, step_cloth.ClothAdvance))
    return advance


def test_cloth_shard_layout_tool():
    model, snapshot = panel()
    sim = attached(model, snapshot)
    advance = _advance(sim)
    layout = sim.tool('cloth_shard_layout', shards=BEFORE)
    expected = cloth_shard_layout.build(model, advance, BEFORE)
    assert layout.model is model
    assert layout.fields == expected.fields
    assert dict(layout.locations) == dict(expected.locations)
    copies = sim.tool('cloth_shard_layout', shards=AFTER, source=layout, selected=[0, 2])
    assert copies == cloth_shard_layout.plan_copies(expected, cloth_shard_layout.build(model, advance, AFTER), [0, 2])
    assert {copy.env_id for copy in copies} == {0, 2}


def test_cloth_shard_layout_refuses_extra_fields():
    model, snapshot = panel()
    sim = attached(model, snapshot, terms=(ops.Use('cloth_bend_damping', damping=.5),))
    with pytest.raises(NotImplementedError, match='cloth_applied_force'):
        sim.tool('cloth_shard_layout', shards=BEFORE)


def test_cloth_shard_layout_with_fields_shared_by_another_topic():
    """With a FEM body attached as well, the cloth fields sit in the batch as ``cloth_<name>``: the layout
    is the one of cloth alone and every copy names the batch field that holds it."""
    from tests.fem.core.test_fem_step_state import _case as fem_case
    from tests.fem.core.test_step_fem_behaviour import XML as FEM_XML

    model, snapshot = panel()
    mesh, data = fem_case(snapshot.nenv)
    sim = Sim(FEM_XML, snapshot.nenv, 'reference')
    sim.attach(ns.fem.Options(mesh, data), ns.cloth.Options(model, snapshot, dt=DT))
    assert attach.field(sim, 'cloth', 'position') == 'cloth_position'
    alone = _advance(attached(model, snapshot))
    expected = cloth_shard_layout.build(model, alone, BEFORE)
    layout = sim.tool('cloth_shard_layout', shards=BEFORE)
    assert layout.fields == expected.fields
    assert dict(layout.locations) == dict(expected.locations)
    copies = sim.tool('cloth_shard_layout', shards=AFTER, source=layout)
    plain = cloth_shard_layout.plan_copies(expected, cloth_shard_layout.build(model, alone, AFTER))
    assert [copy.field for copy in copies] == [attach.field(sim, 'cloth', copy.field) for copy in plain]
    assert 'cloth_position' in {copy.field for copy in copies}
    assert [(c.env_id, c.source, c.target, c.nbytes) for c in copies] == \
        [(c.env_id, c.source, c.target, c.nbytes) for c in plain]
