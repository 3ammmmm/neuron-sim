"""pbd_layer_thickness as an after term: face 0-1-2 and a second layer 3-4-5 held 1.5 apart.

The two layers need six distinct nodes, so the shared check runs on the mixed scene with two free nodes
appended (they belong to no family of the plan).
"""

import numpy as np
import pytest

from neuron_sim import pbd
from neuron_sim.sim import Sim
from tests.pbd.core.test_pbd_step_state import MIXED, scene
from tests.pbd.wiring import test_pbd_curve_length as shared
from tests.runtime.test_step_extension_behaviour import XML

PLAN = pbd.Plan(MIXED.node_id + (15, 16), MIXED.distance, MIXED.angle, MIXED.area, MIXED.schedule)
CONSTANTS = dict(weights=np.tile([[.5, .25, .25], [.25, .5, .25]], (2, 1, 1, 1)), thickness=np.full((2, 1), 1.5),
                 compliance=np.full((2, 1), 1e-3), bindings=np.array([[[0, 1, 2], [3, 4, 5]]]),
                 constraint_valid=np.ones((2, 1), bool), iterations=2)


def six_node_sim(terms):
    """``shared.term_sim`` with nodes 4 at (1, 0, 1) and 5 at (0, 1, 1), both of inverse mass 1."""
    inputs = {key: value for key, value in scene(2).items() if key != 'timestep'}
    extra = np.tile([[1., 0., 1.], [0., 1., 1.]], (2, 1, 1))
    inputs['position'] = np.concatenate((inputs['position'], extra), axis=1)
    inputs['velocity'] = np.zeros_like(inputs['position'])
    inputs['acceleration'] = np.zeros_like(inputs['position'])
    inputs['inv_mass'] = np.concatenate((inputs['inv_mass'], np.ones((2, 2))), axis=1)
    inputs['valid'] = np.ones((2, 6), bool)
    sim = Sim(XML, nenv=2, dtype=np.float64)
    sim.attach(pbd.Options(PLAN, **inputs, terms=terms))
    sim.solver('pbd').write(enabled=shared.ENABLED)
    return sim


@pytest.fixture
def six_nodes(monkeypatch):
    monkeypatch.setattr(shared, 'term_sim', six_node_sim)


def test_pbd_layer_thickness_term(six_nodes):
    shared.check_continued('pbd_layer_thickness', CONSTANTS)


def test_pbd_layer_thickness_constants(six_nodes):
    shared.check_missing_constants('pbd_layer_thickness', CONSTANTS)
