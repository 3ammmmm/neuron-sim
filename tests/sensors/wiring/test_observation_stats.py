"""observation_stats as a query: running statistics of the sensordata frame of a stepped simulation."""

import numpy as np
import pytest
from numpy.testing import assert_array_equal

from neuron_sim import ops
from neuron_sim.sim import Sim

TIMESTEP = 0.005
SCENE = """<mujoco><option timestep="0.005"/><worldbody><body name="arm" pos="0 0 1">
  <joint name="swing" type="hinge" axis="0 1 0"/><joint name="spin" type="hinge" axis="0 0 1"/>
  <geom size=".1" pos=".25 0 0"/><site name="imu" pos=".25 0 0"/>
</body></worldbody><sensor>
  <gyro name="gyro" site="imu"/><accelerometer name="accelerometer" site="imu"/>
  <framequat name="attitude" objtype="site" objname="imu"/>
  <framepos name="position" objtype="site" objname="imu"/>
  <jointpos name="swing_pos" joint="swing"/><jointpos name="spin_pos" joint="spin"/>
  <jointvel name="swing_vel" joint="swing"/>
</sensor></mujoco>"""
GYRO, ACCELEROMETER, ATTITUDE, POSITION = slice(0, 3), slice(3, 6), slice(6, 10), slice(10, 13)
SWING, SPIN, SWING_VEL = 13, 14, 15


def stepped(nenv=3, steps=4):
    """A swinging, spinning arm per environment, each from its own start angle, after a few steps."""
    sim = Sim(SCENE, nenv, 'reference')
    start = np.stack((np.linspace(-.6, .6, nenv), np.linspace(0, 1, nenv)), axis=1).astype(np.float32)
    sim.reset(qpos=start)
    sim.step(steps)
    return sim


def frame(sim):
    return sim.read('sensordata')['sensordata']


def same(actual, expected):
    """Every field of two result tuples is equal, nested tuples included."""
    assert type(actual) is type(expected)
    for name, value in zip(expected._fields, expected, strict=True):
        if isinstance(value, tuple):
            same(getattr(actual, name), value)
        else:
            assert_array_equal(getattr(actual, name), value, err_msg=name)


def test_observation_stats_merges_the_sensor_frame():
    """The query merges sim.read('sensordata') into the caller's statistics as the operator does."""
    sim = stepped()
    reference = ops.reference('observation_stats')
    first = sim.query('observation_stats')
    width = frame(sim).shape[1]
    zero = np.zeros(width, np.float32)
    same(first, reference(frame(sim), np.zeros(width, np.int64), zero, zero))
    sim.step()
    second = sim.query('observation_stats', count=first.count, mean=first.mean, m2=first.m2, clip=5.0)
    same(second, reference(frame(sim), first.count, first.mean, first.m2, clip=5.0))
    assert (second.count == 6).all()


def test_observation_stats_selected_channels():
    sim = stepped()
    channels = np.array([SWING, SWING_VEL])
    result = sim.query('observation_stats', channels=channels, update=False)
    zero = np.zeros(2, np.float32)
    same(result, ops.reference('observation_stats')(frame(sim)[:, channels], np.zeros(2, np.int64), zero, zero,
                                                    update=False))


def test_observation_stats_partial_state_is_refused():
    sim = stepped()
    with pytest.raises(ValueError, match='together'):
        sim.query('observation_stats', count=np.zeros(16, np.int64))
