"""Topics composed in one step that declare step fields of the same name: each keeps its fields under a
topic-qualified name, while its segments, initial arrays and solver handle keep the names it declared."""

from types import SimpleNamespace

import numpy as np
import pytest
from numpy.testing import assert_array_equal

import neuron_sim as ns
from neuron_sim.runtime import attach, plan
from neuron_sim.runtime.layout import FieldSpec
from neuron_sim.runtime.plan import StepExtension
from neuron_sim.sim import Sim, _qualified_fields
from neuron_sim.types import Binding
from tests.cloth.wiring.case import panel
from tests.fem.core.test_fem_step_state import _case as fem_case
from tests.fem.core.test_step_fem_behaviour import XML

NENV = 2
DT = 0.015625


def _item(segment, *names):
    specs = tuple(FieldSpec(name, (), 'real', 'advance', name) for name in names)
    return StepExtension(Binding(segment, names, names), 'advance', specs)


def _topics():
    """The FEM unit case and the cloth panel case, float32, ``NENV`` environments; both declare ``position``,
    ``velocity``, ``fixed``, ``env_id``, ``reaction`` and ``total_force``."""
    mesh, data = fem_case(NENV)
    model, snapshot = panel(NENV)
    return ns.fem.Options(mesh, data), ns.cloth.Options(model, snapshot, dt=DT)


def test_shared_names_are_qualified_per_topic():
    groups, names = _qualified_fields((('fem', (_item('fem_advance', 'position', 'dt'),)),
                                       ('cable', (_item('cable_advance', 'old', 'dt'),))), frozenset())
    assert names == {'fem': {'dt': 'fem_dt'}, 'cable': {'dt': 'cable_dt'}}
    (_, (fem,)), (_, (cable,)) = groups
    assert [spec.name for spec in fem.state] == ['position', 'fem_dt']
    assert [spec.name for spec in cable.state] == ['old', 'cable_dt']
    assert fem.binding.reads == ('position', 'dt')
    assert plan.batch_field(fem, 'dt') == 'fem_dt'
    assert plan.batch_field(fem, 'position') == 'position'


def test_distinct_names_are_kept():
    # a list, as Sim.attach passes the groups
    groups = [('fem', (_item('fem_advance', 'position'),)), ('pbd', (_item('pbd_advance', 'pbd_position'),))]
    assert _qualified_fields(groups, frozenset()) == (groups, {})


def test_coupling_load_is_not_qualified():
    with pytest.raises(ValueError, match='step reads by that name'):
        _qualified_fields((('coupling', (_item('first', 'qfrc_coupling'),)),
                           ('mpm', (_item('second', 'qfrc_coupling'),))), frozenset())


def test_taken_qualified_name_is_refused():
    with pytest.raises(ValueError, match='fem_dt'):
        _qualified_fields((('fem', (_item('first', 'dt', 'fem_dt'),)), ('cable', (_item('second', 'dt'),))),
                          frozenset())


def test_field_of_another_topic_follows_its_qualified_name():
    reader = StepExtension(Binding('start', ('position',), ('start',)), 'advance',
                           (FieldSpec('start', (), 'real', 'advance', 'start'),),
                           stored_as=(('position', 'fem.position'),))
    shared = (('fem', (_item('fem_advance', 'position'),)), ('cloth', (_item('cloth_advance', 'position'),)),
              ('coupling', (reader,)))
    groups, _ = _qualified_fields(shared, frozenset())
    assert groups[2][1][0].stored_as == (('position', 'fem_position'),)
    alone = (('fem', (_item('fem_advance', 'position'),)), ('coupling', (reader,)))
    groups, names = _qualified_fields(alone, frozenset())
    assert names == {} and groups[1][1][0].stored_as == ()


@pytest.mark.parametrize('link, topic', [(('fem', 'cloth', 'cable'), 'cable'), (('rigid', 'sph', 'fem'), 'fem')])
def test_topic_of_a_stepped_triple_is_not_attached(link, topic):
    def attach(sim):
        raise AssertionError('the refusal comes before any topic attaches')

    # stand-ins with an attach, as every Options has (an argument without one is refused first)
    options = (SimpleNamespace(topic='coupling', links=(ns.coupling.Link(*link),), attach=attach),
               SimpleNamespace(topic=topic, attach=attach))
    with pytest.raises(ValueError, match=f'{topic}: advanced by the coupling link'):
        Sim(XML, NENV, 'reference').attach(*options)


def test_fem_and_cloth_step_together_as_alone():
    together = Sim(XML, NENV, 'reference')
    together.attach(*_topics())
    fem_options, cloth_options = _topics()
    fem_alone, cloth_alone = Sim(XML, NENV, 'reference'), Sim(XML, NENV, 'reference')
    fem_alone.attach(fem_options)
    cloth_alone.attach(cloth_options)
    for sim in (together, fem_alone, cloth_alone):
        sim.step(2)
    for topic, alone in (('fem', fem_alone), ('cloth', cloth_alone)):
        expected = alone.solver(topic).read('position', 'velocity', 'reaction')
        actual = together.solver(topic).read('position', 'velocity', 'reaction')
        for name in expected:
            assert_array_equal(actual[name], expected[name])
    assert attach.field(together, 'fem', 'position') == 'fem_position'
    assert attach.field(together, 'cloth', 'position') == 'cloth_position'
    assert attach.field(fem_alone, 'fem', 'position') == 'position'
    assert_array_equal(together._data.fem_position, together.solver('fem').read('position')['position'])
    assert_array_equal(together._data.cloth_position, together.solver('cloth').read('position')['position'])


def test_handles_write_by_declared_names():
    sim = Sim(XML, NENV, 'reference')
    sim.attach(*_topics())
    cloth = sim.solver('cloth').read('velocity')['velocity']
    velocity = np.full_like(sim.solver('fem').read('velocity')['velocity'], .25)
    sim.solver('fem').write(velocity=velocity)
    assert_array_equal(sim.solver('fem').read('velocity')['velocity'], velocity)
    assert_array_equal(sim._data.fem_velocity, velocity)
    assert_array_equal(sim.solver('cloth').read('velocity')['velocity'], cloth)


def test_composed_item_reads_qualified_records_under_their_field():
    """A record of the centre-of-mass pass that another topic also declares is qualified; the item a later topic
    composed against that pass reads the record port from the pass's field, not from the other topic's."""
    from neuron_sim.rigid.core.body_override_com_pos.static import BINDING as OVERRIDE
    from neuron_sim.sim import _composed_records

    records = tuple(FieldSpec(name, (), 'real', 'pre_step', name) for name in ('body_mass', 'body_ipos',
                                                                               'body_inertia'))
    com = StepExtension(OVERRIDE, 'replace_com_pos', records)
    other = _item('fem_advance', 'body_mass')
    reader = StepExtension(Binding('poses', ('xpos', 'body_mass', 'body_inertia'), ('pose',)), 'advance',
                           (FieldSpec('pose', (), 'real', 'advance', 'pose'),))
    declared = [('rigid', (com,)), ('fem', (other,)), ('render', (reader,))]
    groups, names = _qualified_fields(declared, frozenset())
    assert names == {'rigid': {'body_mass': 'rigid_body_mass'}, 'fem': {'body_mass': 'fem_body_mass'}}
    (_, (qualified_com,)), _, (_, (before,)) = groups
    assert plan.batch_field(qualified_com, 'body_mass') == 'rigid_body_mass'
    assert plan.batch_field(before, 'body_mass') == 'body_mass'
    composed = _composed_records(declared, groups, {id(reader)})
    _, (_, (fem,)), (_, (after,)) = composed
    assert plan.batch_field(after, 'body_mass') == 'rigid_body_mass'
    assert plan.batch_field(after, 'body_inertia') == 'body_inertia'
    assert plan.batch_field(fem, 'body_mass') == 'fem_body_mass'
    assert _composed_records(declared, groups, set()) == groups


def test_composed_records_without_a_renamed_pass_change_nothing():
    from neuron_sim.rigid.core.body_override_com_pos.static import BINDING as OVERRIDE
    from neuron_sim.sim import _composed_records

    com = StepExtension(OVERRIDE, 'replace_com_pos')
    reader = StepExtension(Binding('poses', ('body_mass',), ('pose',)), 'advance',
                           (FieldSpec('pose', (), 'real', 'advance', 'pose'),))
    groups = [('rigid', (com,)), ('render', (reader,))]
    assert _composed_records(groups, groups, {id(reader)}) is groups
