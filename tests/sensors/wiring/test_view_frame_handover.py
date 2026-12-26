"""view_frame_handover as a query: body poses of a stepped prop as candidate frames, against the operator."""

import numpy as np
import pytest

from neuron_sim import ops
from neuron_sim.errors import InvalidTypeError, OutOfRangeError
from tests.sensors.wiring.test_body_id_checks import NBODY, scene
from tests.sensors.wiring.test_view_material_points import DEVICES, assert_same, stepped

FRAMES, TARGET = np.array([1, 5]), 2


@pytest.mark.parametrize('device', DEVICES)
def test_view_frame_handover_query(device):
    _, sim = stepped(device)
    state = expected_state = None
    for valid in (np.ones((3, 2), bool), np.array([[0, 1], [1, 1], [0, 0]], bool)):
        result = sim.query('view_frame_handover', frame_bodies=FRAMES, target_body=TARGET, valid=valid, state=state)
        pose = sim.read('xpos', 'xquat')
        poses = np.concatenate((pose['xpos'], pose['xquat']), axis=-1)
        expected = ops.run('view_frame_handover', poses[:, FRAMES], poses[:, TARGET], valid, np.arange(2),
                           state=expected_state, device=device)
        assert_same(result, expected)
        state, expected_state = result.state, expected.state
        sim.step(2)
    np.testing.assert_array_equal(result.source, [1, 0, -1])


@pytest.mark.parametrize('bodies', [dict(frame_bodies=[1, -1], target_body=2),
                                    dict(frame_bodies=[1, NBODY], target_body=2),
                                    dict(frame_bodies=[1], target_body=-1),
                                    dict(frame_bodies=[1], target_body=NBODY)])
def test_view_frame_handover_refuses_a_body_id_out_of_range(bodies):
    """-1 is no body here: it never selects the last body's pose."""
    with pytest.raises(OutOfRangeError):
        scene().query('view_frame_handover', **bodies)


def test_view_frame_handover_refuses_a_float_body_id():
    with pytest.raises(InvalidTypeError):
        scene().query('view_frame_handover', frame_bodies=[1.5], target_body=2)


def test_view_frame_handover_takes_names_and_one_body():
    """Body names resolve as ``sim.body`` takes them, and one frame body may be given as a scalar."""
    sim = scene()
    by_id = sim.query('view_frame_handover', frame_bodies=[1], target_body=2)
    for frames, target in ((['torso'], 'arm'), (1, 2), ('torso', 'arm')):
        assert_same(sim.query('view_frame_handover', frame_bodies=frames, target_body=target), by_id)
