"""view_wrench_sensor as a query: force-torque readings from the body wrenches of a stepped double pendulum."""

import numpy as np
from numpy.testing import assert_array_equal

from neuron_sim import ops
from tests.sensors.models.test_view_wrench_sensor import LIMIT
from tests.sensors.wiring.test_imu_specific_force import FORCE, TORQUE, swinging


def test_view_wrench_sensor_matches_the_operator_and_the_model_sensors():
    """Mounted at the force and torque sensors' site, the raw reading is those sensors' reading in the same state."""
    sim = swinging()
    model = sim._model
    load = 1
    body = np.array([model.site_bodyid[load]])
    mount_pos, mount_quat = model.site_pos[load:load + 1], model.site_quat[load:load + 1]
    result = sim.query('view_wrench_sensor', body_id=body, mount_pos=mount_pos, mount_quat=mount_quat)

    state = sim.read('cfrc_int', 'subtree_com', 'xpos', 'xquat', 'sensordata')
    dtype = state['xpos'].dtype
    largest = np.finfo(dtype).max
    expected = ops.reference('view_wrench_sensor')(
        state['cfrc_int'][..., 3:], state['cfrc_int'][..., :3], state['subtree_com'][:, model.body_rootid],
        state['xpos'], state['xquat'], body, body, mount_pos, mount_quat, np.eye(6, dtype=dtype)[None],
        np.zeros((1, 6), dtype), np.tile(np.array([-largest, largest], dtype), (1, 6, 1)))
    for actual, wanted in zip(result, expected, strict=True):
        assert_array_equal(actual, wanted)
    assert not result.saturated.any()
    assert_array_equal(result.calibrated, result.raw)

    for reading, channels in ((result.raw[:, 0, :3], FORCE), (result.raw[:, 0, 3:], TORQUE)):
        target = state['sensordata'][:, channels]
        assert np.max(np.abs(reading - target) / (LIMIT * (np.abs(target) + 1))) <= 1


def test_view_wrench_sensor_external_wrench():
    """``source='cfrc_ext'`` reads the external wrench; the hanging pendulum has neither contacts nor applied loads."""
    sim = swinging()
    model = sim._model
    result = sim.query('view_wrench_sensor', source='cfrc_ext', body_id=[2], mount_pos=model.site_pos[1:2],
                       mount_quat=model.site_quat[1:2])
    assert_array_equal(result.raw, 0)
