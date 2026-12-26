"""fem_pbd_binding on the joined fem-pbd link, against the operator on the state both topics just advanced to.

The helpers attach the FEM and PBD unit cases together in one Sim; other tests of joined links import them.
"""

import numpy as np
import pytest
from numpy.testing import assert_array_equal

import neuron_sim as ns
from neuron_sim import ops
from neuron_sim.sim import Sim
from tests.fem.core.test_fem_step_state import _case as fem_case
from tests.fem.core.test_step_fem_behaviour import XML
from tests.pbd.core.test_pbd_step_state import MIXED, scene

NENV = 2
DT = np.float32(0.015625)
CONSTANTS = dict(owner=np.array([0, 1]),
                 fem_weights=np.array([[.25, .25, .25, .25], [.5, .25, .125, .125]], np.float32),
                 particles=np.array([[1], [3]]), pbd_weights=np.ones((NENV, 2, 1), np.float32),
                 compliance=np.zeros((NENV, 2), np.float32), constraint_valid=np.ones((NENV, 2), bool), iterations=2)


def topics():
    """The FEM and PBD options of the unit cases, float32, ``NENV`` environments."""
    mesh, data = fem_case(NENV)
    inputs = scene(NENV, np.float32)
    del inputs['timestep']
    return ns.fem.Options(mesh, data), ns.pbd.Options(MIXED, **inputs)


def joined(*terms):
    """A Sim with FEM and PBD attached together and, with ``terms``, the joined fem-pbd link running them."""
    options = topics()
    if terms:
        options += (ns.coupling.Options(ns.coupling.Link('fem', 'pbd'), terms=terms),)
    sim = Sim(XML, NENV, 'reference')
    sim.attach(*options)
    return sim


def test_topics_advance_together_as_alone():
    together = joined()
    fem_options, pbd_options = topics()
    fem_alone, pbd_alone = Sim(XML, NENV, 'reference'), Sim(XML, NENV, 'reference')
    fem_alone.attach(fem_options)
    pbd_alone.attach(pbd_options)
    for sim in (together, fem_alone, pbd_alone):
        sim.step(2)
    for topic, alone in (('fem', fem_alone), ('pbd', pbd_alone)):
        expected = alone.solver(topic).read('position', 'velocity')
        actual = together.solver(topic).read('position', 'velocity')
        for name in expected:
            assert_array_equal(actual[name], expected[name])


def test_fem_pbd_binding():
    plain, tied = joined(), joined(ops.Use('fem_pbd_binding', **CONSTANTS))
    plain.step()
    tied.step()
    fem = plain.solver('fem').read('position', 'velocity', 'inv_mass', 'fixed', 'valid')
    pbd = plain.solver('pbd').read('position', 'velocity', 'inv_mass', 'fixed', 'valid')
    mesh, _ = fem_case(NENV)
    expected = ops.reference('fem_pbd_binding')(
        timestep=DT, fem_position=fem['position'], fem_velocity=fem['velocity'],
        fem_inv_mass=np.where(fem['fixed'], 0, fem['inv_mass']).astype(np.float32), pbd_position=pbd['position'],
        pbd_velocity=pbd['velocity'],
        pbd_inv_mass=np.where(pbd['valid'] & ~pbd['fixed'], pbd['inv_mass'], 0).astype(np.float32),
        tets=mesh.tets, tet_valid=fem['valid'], **CONSTANTS)
    assert not np.array_equal(expected.pbd_position, pbd['position'])
    actual = tied.solver('fem').read('position', 'velocity')
    assert_array_equal(actual['position'], expected.fem_position)
    assert_array_equal(actual['velocity'], expected.fem_velocity)
    actual = tied.solver('pbd').read('position', 'velocity')
    assert_array_equal(actual['position'], expected.pbd_position)
    assert_array_equal(actual['velocity'], expected.pbd_velocity)


def test_joined_link_needs_both_topics():
    fem_options, _ = topics()
    with pytest.raises(ValueError, match='attach ns.pbd.Options'):
        Sim(XML, NENV, 'reference').attach(fem_options, ns.coupling.Options(ns.coupling.Link('fem', 'pbd')))


def test_joined_link_takes_no_arrays():
    with pytest.raises(ValueError, match='takes no arrays'):
        Sim(XML, NENV, 'reference').attach(*topics(), ns.coupling.Options(ns.coupling.Link('fem', 'pbd', owner=0)))


def test_term_of_another_link_is_refused():
    with pytest.raises(ValueError, match='sph-fem link'):
        joined(ops.Use('sph_fem_heat_exchange', conductance=1.))


def test_pbd_environment_switched_off_keeps_its_pbd_state():
    """PBD ``enabled`` false in environment 1: the binding leaves its PBD state as it is; environment 0 runs as
    with every environment switched on."""
    every, frozen = joined(ops.Use('fem_pbd_binding', **CONSTANTS)), joined(ops.Use('fem_pbd_binding', **CONSTANTS))
    frozen.solver('pbd').write(enabled=np.array([True, False]))
    before = frozen.solver('pbd').read('position', 'velocity')
    every.step()
    frozen.step()
    after = frozen.solver('pbd').read('position', 'velocity')
    expected = every.solver('pbd').read('position', 'velocity')
    for name in before:
        assert_array_equal(after[name][1], before[name][1])
        assert_array_equal(after[name][0], expected[name][0])


def test_fem_dt_other_than_the_timestep_is_refused_at_the_first_step():
    """The projection recovers the velocities of both topics over the model timestep; the FEM moves by its dt."""
    mesh, data = fem_case(NENV)
    data.dt.fill(DT / 2)
    inputs = scene(NENV, np.float32)
    del inputs['timestep']
    sim = Sim(XML, NENV, 'reference')
    sim.attach(ns.fem.Options(mesh, data), ns.pbd.Options(MIXED, **inputs),
               ns.coupling.Options(ns.coupling.Link('fem', 'pbd'), terms=(ops.Use('fem_pbd_binding', **CONSTANTS),)))
    with pytest.raises(ValueError, match='FEM dt must be the model timestep'):
        sim.step()


@pytest.mark.parametrize(('topic', 'field'), [('pbd', 'position'), ('pbd', 'velocity'), ('fem', 'position')])
def test_diverged_row_is_not_tied(topic, field):
    """A NaN in environment 1 (on a bound valid PBD node, or an FEM node) neither stops the batch nor is tied into
    the other topic: both topics of that row keep their state, and environment 0 is tied as the reference gives
    on the clean state."""
    from neuron_sim.coupling.wiring import fem_pbd_binding as wiring
    from neuron_sim.runtime import attach

    sim = joined()
    sim.step()
    names = ('position', 'velocity', 'inv_mass', 'fixed', 'valid')
    fem = sim.solver('fem').read(*names)
    pbd = sim.solver('pbd').read(*names)
    mesh, _ = fem_case(NENV)
    expected = ops.reference('fem_pbd_binding')(
        timestep=DT, fem_position=fem['position'], fem_velocity=fem['velocity'],
        fem_inv_mass=np.where(fem['fixed'], 0, fem['inv_mass']).astype(np.float32), pbd_position=pbd['position'],
        pbd_velocity=pbd['velocity'],
        pbd_inv_mass=np.where(pbd['valid'] & ~pbd['fixed'], pbd['inv_mass'], 0).astype(np.float32),
        tets=mesh.tets, tet_valid=fem['valid'], **CONSTANTS)
    node = int(CONSTANTS['particles'][0, 0]) if topic == 'pbd' else int(mesh.tets[0, 0])
    value = (pbd if topic == 'pbd' else fem)[field].copy()
    value[1, node] = np.nan
    # the pbd step extension declares its fields as pbd_<field>; the fem one by their plain names
    declared = f'pbd_{field}' if topic == 'pbd' else field
    attach.write_state(sim, **attach.qualified(sim, topic, {declared: value}))
    before = {name: sim.solver(name).read('position', 'velocity') for name in ('fem', 'pbd')}
    wiring.entry(sim, sim._model.opt, mesh.tets, 'reference', **CONSTANTS)
    tied = {'fem': (expected.fem_position, expected.fem_velocity),
            'pbd': (expected.pbd_position, expected.pbd_velocity)}
    for name in ('fem', 'pbd'):
        actual = sim.solver(name).read('position', 'velocity')
        for index, key in enumerate(('position', 'velocity')):
            assert_array_equal(actual[key][1], before[name][key][1], err_msg=f'{name} {key}')
            assert_array_equal(actual[key][0], tied[name][index][0], err_msg=f'{name} {key}')
    assert not np.array_equal(expected.pbd_position[1], pbd['position'][1])
