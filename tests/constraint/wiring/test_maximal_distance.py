"""Joint('distance') in the maximal joint sweep against maximal_distance on the same state."""

import pytest

import neuron_sim as ns
from neuron_sim.constraint.maximal.maximal_distance import reference as maximal_distance
from tests.constraint.wiring.test_max_point_line import ANCHORS, DT, attached, check, local

PARAMS = {'target': .02, 'compliance': 1e-4, 'damping': .5, 'iterations': 2}


def test_distance_joint():
    def project(before, free, valid):
        result = maximal_distance.run(before['xpos'], before['xquat'], local(before, ANCHORS, 2, 3)[:, None],
                                      free.velocity, free.omega, free.inv_inertia, free.inv_mass, ((0, 1),),
                                      PARAMS['target'], DT, compliance=PARAMS['compliance'],
                                      damping=PARAMS['damping'], valid=valid[:, None],
                                      iterations=PARAMS['iterations'])
        return result.velocity, result.omega, result.impulse, result.no_response[:, 0]

    check(ns.constraint.Joint('distance', (0, 1), ANCHORS, params=PARAMS), project)


def test_distance_params_are_checked():
    with pytest.raises(ValueError, match='target'):
        attached(ns.constraint.Joint('distance', (0, 1), ANCHORS))
    with pytest.raises(ValueError, match='unknown params'):
        attached(ns.constraint.Joint('distance', (0, 1), ANCHORS, params={'target': .1, 'stiffness': 1}))
