"""cloth_chamber_exchange as a term: gas flows between two closed chambers and presses on the cloth before
each step."""

import numpy as np

from neuron_sim import ops
from tests.cloth.wiring import case

CONSTANTS = dict(sides=case.CHAMBER_SIDES, openings=np.array([[0, 1], [1, -1]]), conductance=(.5, .25),
                 external_pressure=.5)
USE = ops.Use('cloth_chamber_exchange', **CONSTANTS)
FIELDS = {'cloth_gas': np.array([.4, .1], np.float32)}


def expected(state):
    gas, force = state['cloth_gas'].copy(), np.zeros_like(state['position'])
    for row, count in enumerate(state['count']):
        live = (slice(row, row + 1), slice(None, count))
        result = ops.reference('cloth_chamber_exchange')(
            state['position'][live], state['faces'][row], case.CHAMBER_SIDES[state['face_id'][row]],
            state['cloth_gas'][row], CONSTANTS['openings'], CONSTANTS['conductance'], case.DT,
            CONSTANTS['external_pressure'])
        assert result.valid.all()
        gas[row], force[live] = result.gas[0], result.node_force
    return {'cloth_gas': gas, 'cloth_applied_force': force}


def test_cloth_chamber_exchange_term():
    model, snapshot = case.chambers()
    before, called, _ = case.check_before_term(model, snapshot, USE, expected, fields=FIELDS)
    assert not np.array_equal(called['cloth_gas'], before['cloth_gas'])
