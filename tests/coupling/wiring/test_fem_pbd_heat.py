"""fem_pbd_heat on the joined pbd-fem link, against the operator on the state both topics just advanced to."""

import numpy as np
import pytest
from numpy.testing import assert_array_equal

import neuron_sim as ns
from neuron_sim import ops
from neuron_sim.sim import Sim
from neuron_sim.errors import OptionsError
from tests.coupling.wiring.test_cloth_pbd_heat import pbd_options
from tests.coupling.wiring.test_fem_pbd_binding import DT, NENV
from tests.fem.core.test_fem_step_state import _case as fem_case
from tests.fem.core.test_step_fem_behaviour import XML
from tests.fem.wiring.test_fem_phase_enthalpy import CONSTANTS as PHASE
from tests.pbd.core.test_pbd_step_state import MIXED, scene

CONSTANTS = dict(fem_capacity=2., pbd_capacity=3., owner=np.array([0, 1]),
                 fem_weights=np.array([[.25, .25, .25, .25], [.5, .25, .125, .125]], np.float32),
                 particles=np.array([[1], [3]]), pbd_weights=np.ones((NENV, 2, 1), np.float32), resistance=.5,
                 connection_valid=np.ones((NENV, 2), bool))


def joined(*terms):
    """The FEM unit case and the PBD case with node temperatures attached together and, with ``terms``, the
    joined fem-pbd link running them."""
    mesh, data = fem_case(NENV)
    options = (ns.fem.Options(mesh, data), pbd_options(NENV))
    if terms:
        options += (ns.coupling.Options(ns.coupling.Link('fem', 'pbd'), terms=terms),)
    sim = Sim(XML, NENV, 'reference')
    sim.attach(*options)
    return sim


def test_fem_pbd_heat():
    plain, heated = joined(), joined(ops.Use('fem_pbd_heat', **CONSTANTS))
    plain.step()
    heated.step()
    fem = plain.solver('fem').read('temperature', 'valid')
    pbd = plain.solver('pbd').read('valid', 'thermal_temperature')
    mesh, _ = fem_case(NENV)
    expected = ops.reference('fem_pbd_heat')(
        DT, fem['temperature'], 2., pbd['thermal_temperature'], 3., mesh.tets, fem['valid'], CONSTANTS['owner'],
        CONSTANTS['fem_weights'], CONSTANTS['particles'], CONSTANTS['pbd_weights'], .5,
        CONSTANTS['connection_valid'], pbd_fixed=~pbd['valid'])
    assert np.any(expected.heat)
    assert_array_equal(heated.solver('fem').read('temperature')['temperature'], expected.fem_temperature)
    assert_array_equal(heated.solver('pbd').read('thermal_temperature')['thermal_temperature'],
                       expected.pbd_temperature)


def test_fem_pbd_heat_refused_at_attach_without_pbd_temperatures():
    mesh, data = fem_case(NENV)
    inputs = scene(NENV, np.float32)
    del inputs['timestep']
    sim = Sim(XML, NENV, 'reference')
    with pytest.raises(OptionsError, match='thermal_temperature'):
        sim.attach(ns.fem.Options(mesh, data), ns.pbd.Options(MIXED, **inputs),
                   ns.coupling.Options(ns.coupling.Link('fem', 'pbd'), terms=[ops.Use('fem_pbd_heat', **CONSTANTS)]))


def test_fem_pbd_heat_refused_at_attach_next_to_fem_phase_enthalpy():
    mesh, data = fem_case(NENV)
    fem = ns.fem.Options(mesh, data, terms=(ops.Use('fem_phase_enthalpy', **PHASE),))
    sim = Sim(XML, NENV, 'reference')
    with pytest.raises(OptionsError, match='fem_phase_enthalpy'):
        sim.attach(fem, pbd_options(NENV),
                   ns.coupling.Options(ns.coupling.Link('fem', 'pbd'), terms=[ops.Use('fem_pbd_heat', **CONSTANTS)]))


def test_pbd_environment_switched_off_keeps_its_temperatures():
    """PBD ``enabled`` false in environment 1: its PBD nodes are held at their temperature, as fixed ones."""
    plain, heated = joined(), joined(ops.Use('fem_pbd_heat', **CONSTANTS))
    enabled = np.array([True, False])
    for sim in (plain, heated):
        sim.solver('pbd').write(enabled=enabled)
    before = heated.solver('pbd').read('thermal_temperature')['thermal_temperature']
    plain.step()
    heated.step()
    fem = plain.solver('fem').read('temperature', 'valid')
    pbd = plain.solver('pbd').read('valid', 'thermal_temperature')
    mesh, _ = fem_case(NENV)
    expected = ops.reference('fem_pbd_heat')(
        DT, fem['temperature'], 2., pbd['thermal_temperature'], 3., mesh.tets, fem['valid'], CONSTANTS['owner'],
        CONSTANTS['fem_weights'], CONSTANTS['particles'], CONSTANTS['pbd_weights'], .5,
        CONSTANTS['connection_valid'], pbd_fixed=~pbd['valid'] | ~enabled[:, None])
    after = heated.solver('pbd').read('thermal_temperature')['thermal_temperature']
    assert_array_equal(after[1], before[1])
    assert_array_equal(after, expected.pbd_temperature)
    assert_array_equal(heated.solver('fem').read('temperature')['temperature'], expected.fem_temperature)


def _poison(sim, field, env=1):
    """Write a NaN into row ``env``: the FEM ``temperature`` of node 0, or the PBD ``thermal_temperature`` of the
    first valid node."""
    from neuron_sim.runtime import attach

    if field == 'thermal_temperature':
        solver = sim.solver('pbd')
        node = int(np.flatnonzero(solver.read('valid')['valid'][env])[0])
        value = solver.read(field)[field]
        value[env, node] = np.nan
        solver.write(**{field: value})
        return
    value = sim.solver('fem').read(field)[field]
    value[env, 0] = np.nan
    attach.write_state(sim, **attach.qualified(sim, 'fem', {field: value}))


@pytest.mark.parametrize('field', ['temperature', 'thermal_temperature'])
def test_diverged_row_keeps_its_temperatures(field):
    """A NaN FEM temperature or PBD temperature (on a valid node) in environment 1 neither stops the batch nor
    exchanges: both sides of that row keep the temperatures of the run without the term, and environment 0
    exchanges as in the run without the NaN."""
    use = ops.Use('fem_pbd_heat', **CONSTANTS)
    clean, held, plain = joined(use), joined(use), joined()
    _poison(held, field)
    _poison(plain, field)
    for sim in (clean, held, plain):
        sim.step()
    for topic, name in (('fem', 'temperature'), ('pbd', 'thermal_temperature')):
        actual = held.solver(topic).read(name)[name]
        assert_array_equal(actual[0], clean.solver(topic).read(name)[name][0], err_msg=name)
        assert_array_equal(actual[1], plain.solver(topic).read(name)[name][1], err_msg=name)
    assert not np.array_equal(clean.solver('fem').read('temperature')['temperature'][1],
                              plain.solver('fem').read('temperature')['temperature'][1])


def test_nan_on_an_invalid_pbd_node_is_kept_and_does_not_hold_the_row():
    """A NaN temperature on a PBD node that is not valid never exchanges: it stays NaN, and every environment
    exchanges as in the run without it."""
    use = ops.Use('fem_pbd_heat', **CONSTANTS)
    clean, nan = joined(use), joined(use)
    valid = nan.solver('pbd').read('valid')['valid']
    if valid.all():
        pytest.skip('the PBD case has no invalid node')
    env, node = map(int, np.argwhere(~valid)[0])
    value = nan.solver('pbd').read('thermal_temperature')['thermal_temperature']
    value[env, node] = np.nan
    nan.solver('pbd').write(thermal_temperature=value)
    clean.step()
    nan.step()
    actual = nan.solver('pbd').read('thermal_temperature')['thermal_temperature']
    expected = clean.solver('pbd').read('thermal_temperature')['thermal_temperature']
    assert np.isnan(actual[env, node])
    keep = np.ones_like(valid)
    keep[env, node] = False
    assert_array_equal(actual[keep], expected[keep])
    assert_array_equal(nan.solver('fem').read('temperature')['temperature'],
                       clean.solver('fem').read('temperature')['temperature'])
