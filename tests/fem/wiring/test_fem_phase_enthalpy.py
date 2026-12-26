import numpy as np
import pytest
from numpy.testing import assert_array_equal

from neuron_sim import fem, ops
from neuron_sim.sim import Sim
from tests.fem.core.test_fem_step_state import _case
from tests.fem.core.test_step_fem_behaviour import XML

CONSTANTS = dict(solid_capacity=np.float32(2), liquid_capacity=np.float32(3), latent_heat=np.float32(5),
                 solidus=np.float32(272), liquidus=np.float32(274), solid_conductivity=np.float32(1),
                 liquid_conductivity=np.float32(2), heat_flux=np.float32(0), convection=np.float32(.5),
                 ambient=np.float32(300), plateau_fraction=np.float32(0))
MATERIAL = ('solid_capacity', 'liquid_capacity', 'latent_heat', 'solidus', 'liquidus', 'solid_conductivity',
            'liquid_conductivity')


def _phase(mesh, dt, **state):
    return ops.reference('fem_phase_enthalpy')(
        mesh.reference, mesh.tets, *(CONSTANTS[name] for name in MATERIAL), dt, heat_flux=CONSTANTS['heat_flux'],
        convection=CONSTANTS['convection'], ambient=CONSTANTS['ambient'], **state)


def test_fem_phase_enthalpy_after_step():
    mesh, data = _case()
    plain = Sim(XML, data.nenv, 'reference')
    plain.attach(fem.Options(mesh, data))
    plain.step()
    entry = plain.solver('fem').read()

    sim = Sim(XML, data.nenv, 'reference')
    sim.attach(fem.Options(mesh, data, terms=(ops.Use('fem_phase_enthalpy', **CONSTANTS),)))
    solver = sim.solver('fem')
    initial = _phase(mesh, np.float32(0), temperature=data.temperature,
                     plateau_fraction=CONSTANTS['plateau_fraction']).initial_enthalpy
    assert_array_equal(solver.read('enthalpy')['enthalpy'], initial)
    sim.step()
    state = solver.read()

    expected = _phase(mesh, entry['dt'][:, 0], enthalpy=initial, fixed=entry['fixed'])
    assert np.any(expected.temperature != entry['temperature'])
    assert_array_equal(state['enthalpy'], expected.enthalpy)
    assert_array_equal(state['temperature'], expected.temperature)
    assert_array_equal(state['position'], entry['position'])

    with pytest.raises(ValueError, match='enthalpy'):
        solver.write(temperature=state['temperature'])


def test_fem_phase_enthalpy_refuses_other_temperature_writers():
    mesh, data = _case()
    heat = ops.Use('fem_heat_transfer', conductivity=np.float32(1), heat_capacity=np.float32(2),
                   heat_flux=np.float32(0), convection=np.float32(0), ambient=np.float32(0))
    sim = Sim(XML, data.nenv, 'reference')
    with pytest.raises(ValueError, match='fem_heat_transfer'):
        sim.attach(fem.Options(mesh, data, terms=(ops.Use('fem_phase_enthalpy', **CONSTANTS), heat)))


@pytest.mark.parametrize('name', ['fem.fem_phase_enthalpy', '_fem_phase_enthalpy'])
def test_fem_phase_enthalpy_refuses_temperature_write_for_any_term_spelling(name):
    mesh, data = _case()
    sim = Sim(XML, data.nenv, 'reference')
    sim.attach(fem.Options(mesh, data, terms=(ops.Use(name, **CONSTANTS),)))
    solver = sim.solver('fem')
    with pytest.raises(ValueError, match='enthalpy'):
        solver.write(temperature=solver.read('temperature')['temperature'])
