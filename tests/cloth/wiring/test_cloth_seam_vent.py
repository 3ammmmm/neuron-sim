"""cloth_seam_vent as a term: after each step gas leaks between two chambers through a failed stitch."""

import numpy as np
from numpy.testing import assert_allclose, assert_array_equal

from neuron_sim import ops
from neuron_sim.cloth.wiring import _glue
from tests.cloth.wiring import case
from tests.cloth.wiring import test_cloth_chamber_exchange as exchange

CONSTANTS = dict(sides=case.CHAMBER_SIDES, openings=np.array([[0, 1]]), width=.1, permeability=2.,
                 external_pressure=.5)
USE = ops.Use('cloth_seam_vent', **CONSTANTS)
FIELDS = {'cloth_gas': np.array([.4, .1], np.float32)}


def expected(state, model):
    gas, force = state['cloth_gas'].copy(), state['cloth_applied_force'].copy()
    for row, count in enumerate(state['count']):
        live = (slice(row, row + 1), slice(None, count))
        seams = state['seam_id'][row]
        result = ops.reference('cloth_seam_vent')(
            state['position'][live], state['cloth_gas'][row], state['seam_damage'][row:row + 1],
            CONSTANTS['permeability'], case.DT, CONSTANTS['external_pressure'], faces=state['faces'][row],
            sides=case.CHAMBER_SIDES[state['face_id'][row]], edges=state['seam_edges'][row],
            coordinate=model.binding.coordinate[seams], width=CONSTANTS['width'],
            openings=CONSTANTS['openings'][seams])
        assert result.area.all()
        gas[row] = result.gas[0]
        force[live] += result.node_force
    return {'cloth_gas': gas, 'cloth_applied_force': force}


def test_cloth_seam_vent_term():
    model, snapshot = case.chambers(failed=True)
    before, called, _ = case.check_after_term(model, snapshot, USE, lambda state: expected(state, model),
                                              fields=FIELDS)
    assert (before['seam_damage'] == 1).all()
    assert not np.array_equal(called['cloth_gas'], before['cloth_gas'])


def test_cloth_seam_vent_with_chamber_exchange_presses_once():
    """With cloth_chamber_exchange among the terms too, the vent writes the gas only: the next step applies
    the plain load plus one chamber pressure load (the exchange's, of the vented gas), not the vent's too."""
    model, snapshot = case.chambers(failed=True)
    both = case.attached(model, snapshot, terms=(exchange.USE, USE), fields=FIELDS)
    alone = case.attached(model, snapshot, terms=(exchange.USE,), fields=FIELDS)
    for sim in (both, alone):
        sim.step(1)
    vented, exchanged = (sim.solver('cloth').read() for sim in (both, alone))
    assert not vented[_glue.APPLIED].any()
    for name in ('position', 'velocity', 'seam_damage'):
        assert_array_equal(vented[name], exchanged[name])
    assert_array_equal(vented['cloth_gas'], expected(exchanged, model)['cloth_gas'])
    assert not np.array_equal(vented['cloth_gas'], exchanged['cloth_gas'])

    loads = [exchange.expected(state)[_glue.APPLIED] for state in (vented, exchanged)]
    assert not np.allclose(loads[0], loads[1])
    for sim in (both, alone):
        sim.step(1)
    stepped, plain = (sim.solver('cloth').read('external_force')['external_force'] for sim in (both, alone))
    assert_allclose(stepped, plain - loads[1] + loads[0], rtol=1e-5, atol=1e-6)
