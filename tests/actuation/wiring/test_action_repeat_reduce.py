import numpy as np
from numpy.testing import assert_array_equal

from neuron_sim import ops
from neuron_sim.sim import Sim

XML = """<mujoco><option timestep="0.05"/><worldbody><body><joint type="slide" axis="0 0 1"/><geom size=".1"/>
    </body></worldbody></mujoco>"""
QVEL = np.array([[0], [1], [2]], np.float32)


def reward(frame):
    return -np.square(frame['qpos'][:, 0])


def terminated(frame):
    return frame['qpos'][:, 0] < -0.1


def test_action_repeat_reduce_steps_and_reduces():
    sim = Sim(XML, 3, 'reference')
    sim.write(qvel=QVEL)
    repeat = np.array([4, 3, 2])
    result = sim.tool('action_repeat_reduce', repeat=repeat, fields=('qpos', 'qvel'), reward=reward,
                      terminated=terminated, discount=0.9)

    numpy_ref = Sim(XML, 3, 'reference')
    numpy_ref.write(qvel=QVEL)
    frames = []
    for _ in range(4):
        numpy_ref.step()
        frames.append(numpy_ref.read('qpos', 'qvel'))
    assert_array_equal(sim.read('qpos')['qpos'], numpy_ref.read('qpos')['qpos'])
    obs = np.stack([np.concatenate((frame['qpos'], frame['qvel']), axis=1) for frame in frames], axis=1)
    expected = ops.reference('action_repeat_reduce')(
        np.stack([reward(frame) for frame in frames], axis=1), np.stack([terminated(frame) for frame in frames], 1),
        np.zeros((3, 4), bool), obs, np.ones((3, 4), bool), repeat, 0.9)
    for actual, wanted in zip(result, expected, strict=True):
        assert_array_equal(actual, wanted, strict=True)
