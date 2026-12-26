"""cloth_chamber_energy as a term: before each step the chambers do the volume work since the last call,
take heat and exchange gas; their pressure loads go into cloth_applied_force for the step."""

import numpy as np
import pytest

from neuron_sim import ops
from tests.cloth.wiring import case

CONSTANTS = dict(sides=case.CHAMBER_SIDES, openings=np.array([[0, 1]]), heat=.01, conductance=.5,
                 external_pressure=.5, external_temperature=1., gas_constant=.4, cv=1.)
USE = ops.Use('cloth_chamber_energy', **CONSTANTS)
FIELDS = {'cloth_gas': np.array([.2, .1], np.float32), 'cloth_gas_energy': np.array([.3, .15], np.float32)}


def expected(state):
    gas, energy = state['cloth_gas'].copy(), state['cloth_gas_energy'].copy()
    force = state['cloth_applied_force'].copy()
    for row, count in enumerate(state['count']):
        live = (slice(row, row + 1), slice(None, count))
        result = ops.reference('cloth_chamber_energy')(
            state['cloth_previous_position'][live], state['position'][live], state['faces'][row],
            case.CHAMBER_SIDES[state['face_id'][row]], state['cloth_gas'][row], state['cloth_gas_energy'][row],
            CONSTANTS['heat'], CONSTANTS['openings'], CONSTANTS['conductance'], case.DT,
            CONSTANTS['external_pressure'], CONSTANTS['external_temperature'],
            gas_constant=CONSTANTS['gas_constant'], cv=CONSTANTS['cv'])
        assert result.valid.all()
        gas[row], energy[row] = result.gas[0], result.energy[0]
        force[live] += result.node_force
    return {'cloth_gas': gas, 'cloth_gas_energy': energy, 'cloth_previous_position': state['position'],
            'cloth_applied_force': force}


def test_cloth_chamber_energy_term():
    model, snapshot = case.chambers()
    before, called, _ = case.check_before_term(model, snapshot, USE, expected, fields=FIELDS)
    assert np.array_equal(before['cloth_previous_position'], before['position'])
    assert called['cloth_applied_force'].any()
    assert not np.array_equal(called['cloth_gas_energy'], before['cloth_gas_energy'])


@pytest.mark.parametrize('other', [
    ops.Use('cloth_chamber_exchange', sides=case.CHAMBER_SIDES, openings=np.array([[0, 1]]), conductance=.5,
            external_pressure=.5),
    ops.Use('cloth_seam_vent', sides=case.CHAMBER_SIDES, openings=np.array([[0, 1]]), width=.1, permeability=.5,
            external_pressure=.5),
])
def test_cloth_chamber_energy_refuses_pv_terms(other):
    model, snapshot = case.chambers()
    with pytest.raises(ValueError, match='cloth_chamber_energy keeps a gas mass'):
        case.attached(model, snapshot, terms=(USE, other), fields=FIELDS)


def test_cloth_chamber_energy_keeps_a_row_whose_cooling_exceeds_its_energy():
    """With a cooling heat, the row whose chamber runs out of energy is kept as it is for the step (no load, gas and
    energy unchanged); the other row steps as usual and the step goes on."""
    from numpy.testing import assert_array_equal

    from neuron_sim.cloth.solver import OPERATORS
    from neuron_sim.runtime import attach

    model, snapshot = case.chambers()
    constants = dict(CONSTANTS, heat=-.05)
    use = ops.Use('cloth_chamber_energy', **constants)
    fields = {'cloth_gas': FIELDS['cloth_gas'], 'cloth_gas_energy': np.array([[.3, .15], [.3, .01]], np.float32)}
    sim = case.attached(model, snapshot, terms=(use,), fields=fields)
    solver = sim.solver('cloth')
    before = solver.read()
    attach.call(sim, 'cloth', use.name, OPERATORS[use.name], use.options())
    called = solver.read()
    live = (slice(0, 1), slice(None, before['count'][0]))
    result = ops.reference('cloth_chamber_energy')(
        before['cloth_previous_position'][live], before['position'][live], before['faces'][0],
        case.CHAMBER_SIDES[before['face_id'][0]], before['cloth_gas'][0], before['cloth_gas_energy'][0],
        constants['heat'], constants['openings'], constants['conductance'], case.DT, constants['external_pressure'],
        constants['external_temperature'], gas_constant=constants['gas_constant'], cv=constants['cv'])
    assert_array_equal(called['cloth_gas'][0], result.gas[0])
    assert_array_equal(called['cloth_gas_energy'][0], result.energy[0])
    for name in ('cloth_gas', 'cloth_gas_energy', 'cloth_previous_position'):
        assert_array_equal(called[name][1], before[name][1])
    assert not called['cloth_applied_force'][1].any()
    assert called['cloth_applied_force'][0].any()
    sim.step(1)
