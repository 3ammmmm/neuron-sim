"""disturbance_envelope as a load term of the rigid step."""

import numpy as np
from numpy.testing import assert_array_equal

from neuron_sim import ops
from neuron_sim.rigid.solver import OPERATORS
from neuron_sim.runtime import attach
from tests.rigid.wiring.test_disturbance_event import check_load_term, rows


def _constants(**shape):
    return dict(start=np.array([0, .01], np.float32), stop=np.array([.03, .05], np.float32),
                body_id=np.array([1, 2]), local_pos=np.array([[.1, 0, 0], [0, .2, 0]], np.float32),
                local_end=np.array([[.1, .1, 0], [0, .2, .1]], np.float32),
                force=np.array([[0, 0, 2], [1, 0, 0]], np.float32),
                torque=np.array([[0, .5, 0], [0, 0, 0]], np.float32), **shape)


def _load_of(constants):
    def load_of(state, dt):
        knots, values = constants['knots'], constants['values']
        _, _, history = ops.reference('disturbance_envelope')(
            state['time'], dt, rows(constants['start']), rows(constants['stop']), rows(constants['body_id']),
            rows(constants['local_pos']), rows(constants['local_end']), rows(constants['force']),
            rows(constants['torque']), state['xpos'], state['xquat'], state['xipos'], state['xfrc_applied'],
            knots=None if knots is None else rows(knots), values=None if values is None else rows(values))
        return history.disturbance

    return load_of


def test_disturbance_envelope_term():
    constants = _constants(knots=None, values=None)
    sim = check_load_term('disturbance_envelope', constants, _load_of(constants))
    total = sim.read('xfrc_applied')['xfrc_applied']
    attach.call(sim, 'rigid', 'disturbance_envelope', OPERATORS['disturbance_envelope'], constants)
    assert_array_equal(sim.read('xfrc_applied')['xfrc_applied'], total)


def test_disturbance_envelope_shaped_term():
    constants = _constants(knots=np.array([[0, .5, 1], [0, .25, 1]], np.float32),
                           values=np.array([[1, 2, 0], [0, 1, -1]], np.float32))
    check_load_term('disturbance_envelope', constants, _load_of(constants))
