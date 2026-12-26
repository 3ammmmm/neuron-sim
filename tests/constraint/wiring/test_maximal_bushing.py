"""Joint('bushing') in the maximal joint step against free motion under the maximal_bushing loads.

``loaded`` is shared with the spring link test.
"""

import numpy as np
from numpy.testing import assert_array_equal

import neuron_sim as ns
from neuron_sim.constraint.maximal.maximal_bushing import reference as maximal_bushing
from neuron_sim.constraint.maximal.maximal_free_motion import reference as maximal_free_motion
from tests.constraint.wiring.test_max_point_line import ANCHORS, DT, STATE, attached, local

QUATS = ((1, 0, 0, 0), (.96, 0, .28, 0))
STIFFNESS = np.diag((40., 40., 40., 2., 2., 2.))
DAMPING = np.diag((.5, .5, .5, .05, .05, .05))


def loaded(joint, loads):
    """Step once with ``joint``; compare with free motion whose loads include ``loads(before)``.

    ``loads(before)`` returns the joint's force and torque on both bodies (nenv, 2, 3).
    """
    sim = attached(joint)
    solver = sim.solver('rigid')
    before = solver.read(*STATE)
    force, torque = loads(before)
    assert force.any() and torque.any()
    free = maximal_free_motion.run(before['xpos'], before['xquat'], before['velocity'], before['omega'],
                                   before['mass'], before['inertia'], before['force'] + force,
                                   before['torque'] + torque, before['gravity'], DT, before['fixed'],
                                   before['kinematic'])
    sim.step()
    after = solver.read('xpos', 'velocity', 'omega', 'impulse', 'no_response')
    assert_array_equal(after['velocity'], free.velocity)
    assert_array_equal(after['omega'], free.omega)
    assert not after['impulse'].any()
    assert not after['no_response'].any()
    assert_array_equal(after['xpos'], before['xpos'] + np.float32(DT) * after['velocity'])


def test_bushing_loads():
    def loads(before):
        result = maximal_bushing.run(before['xpos'], before['xquat'], before['velocity'], before['omega'],
                                     before['mass'], before['inertia'], local(before, ANCHORS, 2, 3),
                                     local(before, QUATS, 2, 4), STIFFNESS, DAMPING, DT, fixed=before['fixed'],
                                     valid=before['active'][:, 0])
        return result.force, result.torque

    joint = ns.constraint.Joint('bushing', (0, 1), ANCHORS, local_quat=QUATS,
                                params={'stiffness': STIFFNESS, 'damping': DAMPING})
    loaded(joint, loads)
