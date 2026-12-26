"""cloth_zip_seam as a term: a zipper between two panel edges, three quarters closed, pulls the nodes before
each step."""

import numpy as np

from neuron_sim import ops
from tests.cloth.wiring import case

CONSTANTS = dict(lines=(np.array([0, 2]), np.array([1, 3])), lengths=(np.array([0., 1.]), np.array([0., 1.])),
                 samples=np.array([[.25, .25], [.75, .75]]), bounds=np.array([0., .5, 1.]), stiffness=2.,
                 damping=.5)
USE = ops.Use('cloth_zip_seam', **CONSTANTS)
FIELDS = {'cloth_zip_progress': .75}


def expected(state):
    closure, force = state['cloth_zip_closure'].copy(), np.zeros_like(state['position'])
    values = dict(CONSTANTS)
    for row, count in enumerate(state['count']):
        live = (slice(row, row + 1), slice(None, count))
        lines = tuple(case.slot_of(state, row, line) for line in CONSTANTS['lines'])
        result = ops.reference('cloth_zip_seam')(
            state['position'][live], state['velocity'][live], lines, values['lengths'], values['samples'],
            values['bounds'], state['cloth_zip_progress'][row], values['stiffness'], values['damping'],
            previous_closure=state['cloth_zip_closure'][row:row + 1], fixed=state['fixed'][live])
        closure[row], force[live] = result.closure[0], result.node_force
    return {'cloth_zip_closure': closure, 'cloth_applied_force': force}


def test_cloth_zip_seam_term():
    model, snapshot = case.panel()
    before, called, _ = case.check_before_term(model, snapshot, USE, expected, fields=FIELDS)
    assert before['cloth_zip_closure'].shape == (snapshot.nenv, 2)
    np.testing.assert_array_equal(called['cloth_zip_closure'], np.tile([1., .5], (snapshot.nenv, 1)))
