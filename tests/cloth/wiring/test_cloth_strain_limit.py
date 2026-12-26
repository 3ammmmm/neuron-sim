"""cloth_strain_limit as a term: after each step the advanced positions are projected to the stretch bounds."""

import numpy as np
from numpy.testing import assert_array_equal

from neuron_sim import ops
from neuron_sim.cloth.solver import OPERATORS
from neuron_sim.runtime import attach
from tests.cloth.wiring import case

CONSTANTS = dict(lower=.875, upper=1., iterations=4)
USE = ops.Use('cloth_strain_limit', **CONSTANTS)


def expected(state, model):
    position, velocity = state['position'].copy(), state['velocity'].copy()
    for row, count in enumerate(state['count']):
        live = (slice(row, row + 1), slice(None, count))
        mass, fixed = state['mass'][live], state['fixed'][live]
        inverse = np.divide(1, mass, out=np.zeros_like(mass), where=~fixed & (mass > 0))
        result = ops.reference('cloth_strain_limit')(
            case.face_uv(case.PANEL_UV, model, state['face_id'][row]), state['position'][live],
            state['velocity'][live], state['faces'][row], inverse, CONSTANTS['lower'], CONSTANTS['upper'], case.DT,
            CONSTANTS['iterations'])
        position[live], velocity[live] = result.position, result.velocity
    return position, velocity


def test_cloth_strain_limit_term():
    model, snapshot = case.panel()
    sim = case.attached(model, snapshot, uv=case.PANEL_UV, terms=(USE,))
    solver = sim.solver('cloth')
    before = solver.read()
    attach.call(sim, 'cloth', USE.name, OPERATORS[USE.name], USE.options())
    called = solver.read('position', 'velocity')
    position, velocity = expected(before, model)
    assert not np.array_equal(position, before['position'])
    assert_array_equal(called['position'], position)
    assert_array_equal(called['velocity'], velocity)

    _, _, after = case.stepped(model, snapshot, uv=case.PANEL_UV, terms=(USE,))
    _, _, plain = case.stepped(model, snapshot)
    position, velocity = expected(plain, model)
    assert not np.array_equal(position, plain['position'])
    assert_array_equal(after['position'], position)
    assert_array_equal(after['velocity'], velocity)
    for name in ('triangle_force', 'external_force'):
        assert_array_equal(after[name], plain[name])
