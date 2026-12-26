"""Joint('rack') in the maximal joint sweep against maximal_rack_joint on the same state, its twist carried."""

import numpy as np

import neuron_sim as ns
from neuron_sim.constraint.maximal.maximal_rack_joint import reference as maximal_rack_joint
from tests.constraint.wiring.test_max_point_line import ANCHORS, BETA, DT, XML, local
from tests.constraint.wiring.test_maximal_gear_joint import PAIR_ANCHOR, three_bodies
from tests.constraint.wiring.test_maximal_screw import stepped

# hinge axis on the shaft (body 0), slide axis on the guide (body 0)
AXES = ((0, 0, 1), (1, 0, 0))
# no backlash: one flank is in contact in every environment
PARAMS = {'pair': (0, 2), 'pitch': .05, 'sign': -1, 'reference': .01, 'backlash': (0, 0), 'pair_anchor': PAIR_ANCHOR}


def test_rack_joint_carries_its_twist():
    nenv = 3
    joint = ns.constraint.Joint('rack', (0, 1), ANCHORS, AXES, params=PARAMS)
    sim = ns.Sim(XML, nenv, 'reference')
    sim.attach(ns.rigid.Options(maximal=ns.rigid.MaximalBodies(**three_bodies(nenv), joints=(joint,), beta=BETA)))

    def project(before, free, valid):
        anchors = np.stack((local(before, ANCHORS, 2, 3), local(before, PAIR_ANCHOR, 2, 3)), axis=1)
        rack = maximal_rack_joint.run(before['xpos'], before['xquat'], anchors, free.velocity, free.omega,
                                      free.inv_inertia, free.inv_mass, ((0, 1), PARAMS['pair']),
                                      local(before, AXES, 2, 3),
                                      PARAMS['pitch'], PARAMS['sign'], PARAMS['reference'], PARAMS['backlash'],
                                      before['beta'], DT, valid, angle=before['angle'][:, 0])
        assert not rack.no_response.any() and rack.active.any(axis=1).all()
        rows = (rack.impulse[:, 0] - rack.impulse[:, 1])[:, None]
        return rack.velocity, rack.omega, rows, rack.no_response, {'angle': rack.coordinate[:, 0]}

    before, _ = stepped(sim, project, 'angle')
    assert not before['angle'].any()
    stepped(sim, project, 'angle')
