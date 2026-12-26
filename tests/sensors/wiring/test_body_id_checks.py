"""Body and site ids given to the sensor queries are range-checked, and names resolve as ``sim.body`` takes them."""

import numpy as np
import pytest
from numpy.testing import assert_array_equal

from neuron_sim.errors import InvalidTypeError, OutOfRangeError, UnknownNameError
from neuron_sim.sensors.wiring import _frames
from neuron_sim.sensors.wiring.rolling_camera_projection import frame_poses
from neuron_sim.sim import Sim

XML = '''<mujoco><option timestep="0.01"/><worldbody>
<body name="torso" pos="0 0 1"><freejoint/><geom size=".1" mass="1"/><site name="imu"/>
<body name="arm" pos=".2 0 0"><joint name="hinge" type="hinge" axis="0 1 0"/><geom size=".05" mass=".5"/></body>
</body></worldbody></mujoco>'''
NENV = 2
NBODY = 3


def scene():
    sim = Sim(XML, NENV, 'reference')
    sim.step()
    return sim


def test_element_ids_takes_ids_and_names_and_refuses_the_rest():
    sim = scene()
    model = sim._model
    assert_array_equal(_frames.element_ids('body', [1, 'arm'], NBODY, model), [1, 2])
    assert int(_frames.element_ids('body', 'torso', NBODY, model)) == 1
    assert _frames.element_ids('body', np.array([2, 0]), NBODY).dtype == np.intp
    for bad in (-1, NBODY, [0, -1], np.array([NBODY])):
        with pytest.raises(OutOfRangeError):
            _frames.element_ids('body', bad, NBODY, model)
    for bad in (1.5, True, np.array([1.]), [None]):
        with pytest.raises(InvalidTypeError):
            _frames.element_ids('body', bad, NBODY, model)
    with pytest.raises(InvalidTypeError):
        _frames.element_ids('body', 'torso', NBODY)
    with pytest.raises(UnknownNameError):
        _frames.element_ids('body', 'leg', NBODY, model)


@pytest.mark.parametrize('body', [-1, NBODY])
def test_queries_refuse_a_body_id_out_of_range(body):
    sim = scene()
    nv = sim.read('qvel')['qvel'].shape[1]
    zeros = np.zeros(NENV, np.int64)
    calls = [
        lambda: sim.query('observation_derivative', body=body, sample_id=zeros, episode_id=zeros),
        lambda: sim.query('orientation_history_view', start=sim.read('xquat', 'time'), bodies=[body]),
        lambda: sim.query('task_velocity_view', body_ids=[body], task_ids=0, group_mask=np.ones((1, nv), bool)),
        lambda: sim.query('task_wrench_view', body_ids=[body], task_ids=[0], point=np.zeros(3), wrench=np.zeros(6)),
        lambda: sim.query('group_wrench_view', groups=np.ones((1, NBODY), bool), ref_body=[body]),
        lambda: sim.query('trajectory_error_view', body_id=body, target_xpos=np.zeros((NENV, 3)),
                          target_xquat=np.tile([1., 0, 0, 0], (NENV, 1)), target_velocity=np.zeros((NENV, 6))),
    ]
    for call in calls:
        with pytest.raises(OutOfRangeError):
            call()


def test_queries_take_a_body_name():
    sim = scene()
    zeros = np.zeros(NENV, np.int64)
    by_name = sim.query('observation_derivative', body='torso', sample_id=zeros, episode_id=zeros)
    by_id = sim.query('observation_derivative', body=1, sample_id=zeros, episode_id=zeros)
    for name, value in by_id._asdict().items():
        if isinstance(value, np.ndarray):
            assert_array_equal(getattr(by_name, name), value, err_msg=name)
    start = sim.read('xquat', 'time')
    sim.step()
    by_name = sim.query('orientation_history_view', start=start, bodies=['arm'])
    by_id = sim.query('orientation_history_view', start=start, bodies=[2])
    for name, value in by_id._asdict().items():
        if isinstance(value, np.ndarray):
            assert_array_equal(getattr(by_name, name), value, err_msg=name)


def test_sensor_mount_randomization_checks_site_ids():
    sim = scene()
    with pytest.raises(OutOfRangeError):
        sim.tool('sensor_mount_randomization', sites=[-1])
    with pytest.raises(OutOfRangeError):
        sim.tool('sensor_mount_randomization', sites=[1])
    rng = np.random.default_rng(0)
    draw = dict(group_samples=rng.random((NENV, NBODY, 6), dtype=np.float32), group_bounds=(-.02, .02),
                sensor_samples=rng.random((NENV, 1, 6), dtype=np.float32), sensor_bounds=(-.01, .01))
    by_name = sim.tool('sensor_mount_randomization', sites=['imu'], **draw)
    by_id = sim.tool('sensor_mount_randomization', sites=[0], **draw)
    for name in ('pos', 'quat', 'world_pos', 'world_quat'):
        assert_array_equal(by_name[name], by_id[name], err_msg=name)


def test_frame_poses_checks_body_ids():
    ncam = 1
    poses = dict(cam_xpos=np.zeros((NENV, ncam, 3)), cam_xmat=np.tile(np.eye(3), (NENV, ncam, 1, 1)),
                 xpos=np.zeros((NENV, NBODY, 3)), xquat=np.tile([1., 0, 0, 0], (NENV, NBODY, 1)))
    for bad in ([-1], [NBODY]):
        with pytest.raises(OutOfRangeError):
            frame_poses(poses, poses, bad)
    with pytest.raises(InvalidTypeError):
        frame_poses(poses, poses, ['torso'])
    with pytest.raises(ValueError, match='vector'):
        frame_poses(poses, poses, 1)
    _, objects = frame_poses(poses, poses, ['arm'], scene()._model)
    assert objects.shape == (NENV, 1, 2, 7)
