"""body_drag_view as a load term of the rigid step."""

import numpy as np
from numpy.testing import assert_array_equal

import neuron_sim as ns
from neuron_sim import ops
from neuron_sim.sim import Sim
from tests.rigid.wiring.test_disturbance_event import MODEL, NENV, check_load_term

CONSTANTS = dict(body_id=np.array([1, 2, 2]), local_pos=np.array([[.1, 0, 0], [0, .2, 0], [0, 0, -.1]], np.float32),
                 material_mat=np.eye(3, dtype=np.float32), linear=np.array([.5, 1, 2], np.float32),
                 quadratic=np.array([0, .2, .1], np.float32), flow_velocity=np.array([1, -.5, .2], np.float32),
                 flow_gradient=np.array([[0, -.3, 0], [.3, 0, 0], [0, 0, 0]], np.float32))


def test_body_drag_view_term():
    rootid = Sim(ns.asset(MODEL), NENV, 'reference')._model.body_rootid
    expected = {}

    def load_of(state, dt):
        cvel = state['cvel']
        offset = state['xipos'] - state['subtree_com'][:, rootid]
        velocity = cvel[..., 3:] + np.cross(cvel[..., :3], offset)
        view = ops.reference('body_drag_view')(
            state['xpos'], state['xmat'], state['xipos'], velocity, cvel[..., :3], CONSTANTS['body_id'],
            CONSTANTS['local_pos'], CONSTANTS['material_mat'], CONSTANTS['linear'], CONSTANTS['quadratic'],
            np.tile(CONSTANTS['flow_velocity'], (NENV, 1)), np.tile(CONSTANTS['flow_gradient'], (NENV, 1, 1)))
        expected['load'] = np.concatenate((view.body_force, view.body_torque), axis=-1)
        return expected['load']

    sim = check_load_term('body_drag_view', CONSTANTS, load_of)
    assert_array_equal(sim.solver('rigid').read('body_drag_view_load')['body_drag_view_load'], expected['load'])
    sim.solver('rigid').reset([0])
    assert not np.any(sim.solver('rigid').read('body_drag_view_load', env_ids=[0])['body_drag_view_load'])
