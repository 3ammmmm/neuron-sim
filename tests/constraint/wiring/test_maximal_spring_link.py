"""Joint('spring') in the maximal joint step against free motion under the maximal_spring_link loads."""

import neuron_sim as ns
from neuron_sim.constraint.maximal.maximal_spring_link import reference as maximal_spring_link
from tests.constraint.wiring.test_max_point_line import ANCHORS, DT, local
from tests.constraint.wiring.test_maximal_bushing import loaded

PARAMS = {'rest_length': .01, 'stiffness': 30., 'damping': .4}


def test_spring_link_loads():
    def loads(before):
        result = maximal_spring_link.run(before['xpos'], before['xquat'], before['velocity'], before['omega'],
                                         before['mass'], before['inertia'], ((0, 1),),
                                         local(before, ANCHORS, 2, 3)[:, None], PARAMS['rest_length'],
                                         PARAMS['stiffness'], PARAMS['damping'], DT, tension_only=False,
                                         valid=before['active'][:, :1], fixed=before['fixed'])
        return result.force, result.torque

    loaded(ns.constraint.Joint('spring', (0, 1), ANCHORS, params=PARAMS), loads)
