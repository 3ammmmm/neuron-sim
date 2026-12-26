"""Live learning and independent task checks."""

import mujoco
import numpy as np
import pytest

from tools.chip_runs.envs import train_humanoid_elbow as training

pytestmark = pytest.mark.chip


def test_elbow_mapping_and_reward():
    model = mujoco.MjModel.from_xml_path(training.MODEL)
    for index, name in enumerate(('elbow_right', 'elbow_left')):
        joint = model.joint(name)
        assert joint.qposadr[0] == training.ANGLES[index]
        assert joint.dofadr[0] == training.VELOCITIES[index]
        assert model.actuator(name).id == training.MOTORS[index]
    angles = np.array([[-0.65, -0.65], [-1.65, 0.35], [-0.65, 0.35]], np.float32)
    np.testing.assert_array_equal(training.reward(angles), [1, 0, 0.5])
    weights = np.zeros((3, 13))
    weights[:, [0, 9]] = 1
    ctrl = training.action(np.stack([angles, np.zeros_like(angles)], axis=-1), weights)
    assert ctrl.dtype == np.float32 and ctrl.shape == (3, model.nu)
    assert ctrl[1, 17] < 0 < ctrl[1, 20] and not np.delete(ctrl, [17, 20], axis=1).any()


def test_live_reproducible_training_and_frozen_control():
    env = training.environment()
    first = training.train(env, 0)
    repeat = training.train(env, 0)
    assert training.validate(first) == training.validate(repeat) >= 4
    for left, right in zip(first['history'], repeat['history'], strict=True):
        for key in ('parameters', 'initial_angles', 'returns', 'controls_sha256', 'observations'):
            assert left[key] == right[key]
    frozen = training.train(env, 0, frozen=True)
    for row in frozen['history'][::2]:
        assert row['parameters'] == first['history'][0]['parameters']
        assert row['returns'] == first['history'][0]['returns']
    with pytest.raises(ValueError, match='unchanged policy'):
        training.validate(frozen)
