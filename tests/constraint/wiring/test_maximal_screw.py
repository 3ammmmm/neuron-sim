"""Joint('screw') in the maximal joint sweep against maximal_screw on the same state, its twist carried.

The helper here steps a population once and compares it with an operator that also returns state; the
other stateful joint tests import it.
"""

import numpy as np
from numpy.testing import assert_array_equal

import neuron_sim as ns
from neuron_sim.constraint.maximal.maximal_free_motion import reference as maximal_free_motion
from neuron_sim.constraint.maximal.maximal_screw import reference as maximal_screw
from tests.constraint.wiring.test_max_point_line import ANCHORS, DT, STATE, attached, local

AXES = ((0, 0, 1), (0, 0, 1))
LEAD = .05
REFERENCE = .1


def stepped(sim, project, *names):
    """Step ``sim`` once; compare with free motion followed by ``project`` on the state before the step.

    ``project(before, free, valid)`` returns the velocity and omega of every body, the joint's row
    impulses (nenv, rows), its no_response and the state the joint carries to the next step by name.
    ``names`` are the further rigid fields to read. Returns the rigid state before and after the step.
    """
    solver = sim.solver('rigid')
    before = solver.read(*STATE, 'beta', *names)
    free = maximal_free_motion.run(before['xpos'], before['xquat'], before['velocity'], before['omega'],
                                   before['mass'], before['inertia'], before['force'], before['torque'],
                                   before['gravity'], DT, before['fixed'], before['kinematic'])
    velocity, omega, rows, no_response, carried = project(before, free, before['active'][:, 0])
    sim.step()
    after = solver.read('xpos', 'velocity', 'omega', 'impulse', 'no_response', *names)
    commit = ((free.inv_mass > 0) & ~no_response[:, None])[..., None]
    assert_array_equal(after['velocity'], np.where(commit, velocity, free.velocity))
    assert_array_equal(after['omega'], np.where(commit, omega, free.omega))
    assert_array_equal(after['impulse'][:, 0, :rows.shape[1]], rows)
    assert not after['impulse'][:, 0, rows.shape[1]:].any()
    assert_array_equal(after['no_response'][:, 0], no_response)
    for name, value in carried.items():
        assert_array_equal(after[name][:, 0], value)
    assert_array_equal(after['xpos'], before['xpos'] + np.float32(DT) * after['velocity'])
    return before, after


def test_screw_joint_carries_its_twist():
    sim = attached(ns.constraint.Joint('screw', (0, 1), ANCHORS, AXES, params={'lead': LEAD, 'reference': REFERENCE}))

    def project(before, free, valid):
        result = maximal_screw.run(before['xpos'], before['xquat'], local(before, ANCHORS, 2, 3),
                                   local(before, AXES, 2, 3), LEAD, REFERENCE, before['angle'][:, 0] + REFERENCE,
                                   free.velocity, free.omega, free.inv_inertia, free.inv_mass, before['beta'], DT,
                                   valid)
        assert not result.no_response.any()
        return result.velocity, result.omega, result.impulse, result.no_response, {'angle': result.angle - REFERENCE}

    before, _ = stepped(sim, project, 'angle')
    assert not before['angle'].any()
    stepped(sim, project, 'angle')
