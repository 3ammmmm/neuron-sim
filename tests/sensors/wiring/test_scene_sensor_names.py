"""Sensor names in the in-step sensor terms and the IMU queries: full names and scene short names, as sim.sensor."""

import numpy as np
import pytest

import neuron_sim as ns
from neuron_sim import ops
from neuron_sim.sensors.wiring import _frames
from neuron_sim.sensors.wiring.gravity_attitude_fusion import sensor_columns
from neuron_sim.types import SensorType
from tests.sensors.wiring.test_observation_stats import same

NAMES = ('dog/gyro', 'dog/accelerometer', 'drone/gyro', 'drone/accelerometer', 'drone/height')


def _table():
    """A name table of two robots, laid out as the model keeps it: one zero-ended blob and the start of each name."""
    blob = b''.join(name.encode() + b'\0' for name in NAMES)
    starts = np.cumsum([0] + [len(name) + 1 for name in NAMES[:-1]])
    sensor_type = np.array([SensorType.GYRO, SensorType.ACCELEROMETER, SensorType.GYRO, SensorType.ACCELEROMETER,
                            SensorType.ACCELEROMETER])
    sensor_adr = np.arange(len(NAMES)) * 3
    return sensor_type, sensor_adr, starts, np.frombuffer(blob, np.uint8)


def test_sensor_index_takes_full_and_unique_short_names():
    _, _, starts, names = _table()
    assert _frames.sensor_index(names, starts, 'drone/gyro') == 2
    assert _frames.sensor_index(names, starts, 'height') == 4
    with pytest.raises(ValueError, match="ambiguous.*'dog/gyro', 'drone/gyro'"):
        _frames.sensor_index(names, starts, 'gyro')
    with pytest.raises(ValueError, match='no sensor named'):
        _frames.sensor_index(names, starts, 'missing')


def test_sensor_columns_resolve_short_names_and_refuse_ambiguous_ones():
    table = _table()
    assert sensor_columns(*table, SensorType.GYRO, 'drone/gyro') == slice(6, 9)
    assert sensor_columns(*table, SensorType.GYRO, 2) == slice(6, 9)
    assert sensor_columns(*table, SensorType.GYRO) == slice(0, 3)          # None: the first gyro of the model
    with pytest.raises(ValueError, match='ambiguous'):
        sensor_columns(*table, SensorType.GYRO, 'gyro')
    with pytest.raises(ValueError, match='not a gyro'):
        sensor_columns(*table, SensorType.GYRO, 'height')
    with pytest.raises(ValueError, match='no sensor named'):
        sensor_columns(*table, SensorType.GYRO, 'missing')


def _imu_noise(gyro, accelerometer):
    return ns.sensors.Options(imu_noise_process=dict(gyro=gyro, accelerometer=accelerometer, density=1e-3,
                                                     walk_scale=1e-4, mixing=np.eye(6)))


def test_imu_noise_process_takes_a_scene_short_name():
    """One drone: its gyro is 'drone/gyro' in the model, and 'gyro' finds it, as sim.sensor does."""
    scene = ns.Scene(options=[_imu_noise('gyro', 'accelerometer')])
    scene.add_plane()
    scene.add_drone(name='drone')
    sim = scene.build(nenv=2, device='cpu')
    sim.step()
    assert sim.read('sensordata')['sensordata'].shape[0] == 2


def _two_robots(options=()):
    scene = ns.Scene(options=list(options))
    scene.add_plane()
    scene.add_robot('quadruped', name='dog', world=False)
    scene.add_drone(name='drone', pos=(2.0, 0.0, 0.5))
    return scene


def test_imu_noise_process_refuses_a_short_name_two_robots_share():
    with pytest.raises(ValueError, match='ambiguous'):
        _two_robots([_imu_noise('gyro', 'accelerometer')]).build(nenv=2, device='cpu')
    sim = _two_robots([_imu_noise('drone/gyro', 'drone/accelerometer')]).build(nenv=2, device='cpu')
    sim.step()


def test_imu_queries_follow_the_named_robot():
    sim = _two_robots().build(nenv=2, device='cpu')
    sim.step(3)
    with pytest.raises(ValueError, match='ambiguous'):
        sim.query('view_imu_preintegration', gyro_sensor='gyro', accelerometer_sensor='accelerometer')
    result = sim.query('view_imu_preintegration', gyro_sensor='drone/gyro', accelerometer_sensor='drone/accelerometer')
    dt = sim._model.opt.timestep
    gyro, accel = sim.sensor('drone/gyro'), sim.sensor('drone/accelerometer')
    edges = np.tile(np.array([0, dt], gyro.dtype), (2, 1))
    expected = ops.reference('view_imu_preintegration')(edges, gyro[:, None], accel[:, None], None)
    same(result, expected)
