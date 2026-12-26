"""Joint('differential') in the maximal joint sweep against maximal_differential on the same state."""

import pytest

import neuron_sim as ns
from neuron_sim.constraint.maximal.maximal_differential import reference as maximal_differential
from tests.constraint.wiring.test_max_point_line import ANCHORS, BETA, DT, XML, local
from tests.constraint.wiring.test_maximal_gear_joint import three_bodies
from tests.constraint.wiring.test_maximal_screw import stepped

# three shafts: (0, 1), (1, 2), (0, 2); each axis on the shaft's end 0
AXES = ((0, 0, 1), (1, 0, 0), (0, 1, 0))
PARAMS = {'pairs': ((1, 2), (0, 2)), 'ratio': (1, -.5, -.5), 'max_torque': 2.}


def attached(params, nenv=3):
    sim = ns.Sim(XML, nenv, 'reference')
    joint = ns.constraint.Joint('differential', (0, 1), ANCHORS, AXES, params=params)
    sim.attach(ns.rigid.Options(maximal=ns.rigid.MaximalBodies(**three_bodies(nenv), joints=(joint,), beta=BETA)))
    return sim


def test_differential_joint():
    sim = attached(PARAMS)

    def project(before, free, valid):
        result = maximal_differential.run(before['xquat'], free.omega, free.inv_inertia,
                                          ((0, 1), *PARAMS['pairs']), local(before, AXES, 3, 3), PARAMS['ratio'],
                                          PARAMS['max_torque'], DT, valid)
        assert not result.no_response.any()
        return free.velocity, result.omega, result.impulse[:, None], result.no_response, {}

    stepped(sim, project)
    # the row impulse starts at zero every step: nothing is carried
    assert 'angle' not in sim.solver('rigid').fields
    stepped(sim, project)


def test_differential_shafts_are_checked():
    with pytest.raises(ValueError, match='pairs of distinct'):
        attached({**PARAMS, 'pairs': ((1, 1), (0, 2))})
