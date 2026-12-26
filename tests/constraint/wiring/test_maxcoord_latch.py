"""Joint('latch') in the maximal joint sweep against maxcoord_latch: open, captured on lock, held, released."""

import numpy as np
from numpy.testing import assert_array_equal

import neuron_sim as ns
from neuron_sim.constraint.maximal.maxcoord_latch import reference as maxcoord_latch
from tests.constraint.wiring.test_max_point_line import ANCHORS, DT, attached, local
from tests.constraint.wiring.test_maximal_screw import stepped

QUATS = ((1, 0, 0, 0), (.6, 0, .8, 0))
STATE = ('lock', 'locked', 'latch_ref_pos', 'latch_ref_quat')


def project(before, free, valid):
    result = maxcoord_latch.run(before['xpos'], before['xquat'], local(before, ANCHORS, 2, 3),
                                local(before, QUATS, 2, 4), free.velocity, free.omega, free.inv_inertia, free.inv_mass,
                                before['lock'][:, 0], before['beta'], DT, valid=valid, locked=before['locked'][:, 0],
                                ref_pos=before['latch_ref_pos'][:, 0], ref_quat=before['latch_ref_quat'][:, 0])
    carried = {'locked': result.locked, 'latch_ref_pos': result.ref_pos, 'latch_ref_quat': result.ref_quat}
    return result.velocity, result.omega, result.impulse, result.no_response, carried


def test_latch_joint():
    nenv = 3
    sim = attached(ns.constraint.Joint('latch', (0, 1), ANCHORS, local_quat=QUATS), nenv)
    solver = sim.solver('rigid')
    _, after = stepped(sim, project, *STATE)
    assert after['no_response'].all() and not after['locked'].any()
    solver.write(lock=np.ones((nenv, 1), bool))
    _, after = stepped(sim, project, *STATE)
    assert after['locked'].all()
    captured = after['latch_ref_pos'].copy()
    _, after = stepped(sim, project, *STATE)
    assert_array_equal(after['latch_ref_pos'], captured)
    assert not after['no_response'].any()
    solver.write(lock=np.zeros((nenv, 1), bool))
    _, after = stepped(sim, project, *STATE)
    assert not after['locked'].any()
