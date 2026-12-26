"""Joint('gear') in the maximal joint sweep against maximal_gear_joint on the same state."""

import numpy as np
from numpy.testing import assert_array_equal

import neuron_sim as ns
from neuron_sim.constraint.maximal.maximal_free_motion import reference as maximal_free_motion
from neuron_sim.constraint.maximal.maximal_gear_joint import reference as maximal_gear_joint
from tests.constraint.wiring.test_max_point_line import ANCHORS, BETA, DT, STATE, XML, local, population

AXES = ((0, 0, 1), (1, 0, 0))
PAIR_ANCHOR = ((.1, 0, 0), (-.1, 0, 0))
PARAMS = {'pair': (1, 2), 'hinge': (True, False), 'ratio': -.5, 'reference': .02, 'pair_anchor': PAIR_ANCHOR}


def three_bodies(nenv):
    """The two-body population and a third body beside body 1, spinning the other way."""
    values = population(nenv)
    third = {name: value[:, 1:].copy() for name, value in values.items()}
    third['xpos'] += np.asarray((.2, 0, 0), third['xpos'].dtype)
    third['omega'] *= -1
    return {name: np.concatenate((values[name], third[name]), axis=1) for name in values}


def test_gear_joint():
    nenv = 3
    joint = ns.constraint.Joint('gear', (0, 1), ANCHORS, AXES, params=PARAMS)
    sim = ns.Sim(XML, nenv, 'reference')
    sim.attach(ns.rigid.Options(maximal=ns.rigid.MaximalBodies(**three_bodies(nenv), joints=(joint,), beta=BETA)))
    solver = sim.solver('rigid')
    before = solver.read(*STATE)
    free = maximal_free_motion.run(before['xpos'], before['xquat'], before['velocity'], before['omega'],
                                   before['mass'], before['inertia'], before['force'], before['torque'],
                                   before['gravity'], DT, before['fixed'], before['kinematic'])
    anchors = np.stack((local(before, ANCHORS, 2, 3), local(before, PAIR_ANCHOR, 2, 3)), axis=1)
    gear = maximal_gear_joint.run(before['xpos'], before['xquat'], anchors, free.velocity, free.omega,
                                  free.inv_inertia, free.inv_mass, ((0, 1), (1, 2)), local(before, AXES, 2, 3),
                                  PARAMS['hinge'], PARAMS['ratio'], PARAMS['reference'], BETA, DT,
                                  before['active'][:, 0])
    sim.step()
    after = solver.read('xpos', 'velocity', 'omega', 'impulse', 'no_response')
    assert gear.committed.all()
    commit = (free.inv_mass > 0)[..., None]
    assert_array_equal(after['velocity'], np.where(commit, gear.velocity, free.velocity))
    assert_array_equal(after['omega'], np.where(commit, gear.omega, free.omega))
    assert_array_equal(after['impulse'][:, 0, 0], gear.impulse)
    assert not after['impulse'][:, 0, 1:].any()
    assert not after['no_response'].any()
    assert_array_equal(after['xpos'], before['xpos'] + np.float32(DT) * after['velocity'])
