"""GymStep reports contact geom ids on the MJCF (source) geoms on a model with decomposed meshes, as GymBatch does.

The step stores piece ids; sim.read, GymBatch and the batch-view read report the MJCF geoms.
"""

import numpy as np
import pytest
from numpy.testing import assert_array_equal

import neuron_sim as ns
from neuron_sim.envs.gym_step_extension import GymStep

pytest.importorskip('scipy')

from tests.contact.core.test_nonconvex_mesh import scene  # noqa: E402
from tests.contact.wiring.test_nonconvex_contacts import ABOVE_THE_TOP  # noqa: E402

BALL = 3          # the ball's model geom id; it is MJCF geom 1
STEPS = 300


def test_gym_step_contact_geom_uses_mjcf_geom_ids():
    nenv = len(ABOVE_THE_TOP)
    seen = []

    def reward(state):
        seen.append({name: state[name].copy() for name in ('contact_geom', 'contact_dist')})
        return np.zeros(nenv, np.float32)

    env = GymStep(scene('groove'), nenv=nenv, device='cpu', options=[ns.contact.Options(nonconvex=True)],
                  fields=('qpos', 'qvel', 'contact_geom', 'contact_dist'), reward=reward,
                  observation=lambda state: state['qpos'])
    qpos = env.sim.read('qpos')['qpos']
    qpos[:, :3] = ABOVE_THE_TOP
    qpos[:, 3:7] = (1, 0, 0, 0)
    env.reset(qpos=qpos)
    action = np.zeros((nenv, env.action_width), np.float32)
    for _ in range(STEPS):
        env.step(action)
    last = seen[-1]
    active = last['contact_dist'] < 0
    assert active.any(axis=1).all()
    geoms = last['contact_geom'][active]
    assert not (geoms == BALL).any()
    assert_array_equal(np.sort(geoms, axis=1), np.tile([0, 1], (int(active.sum()), 1)))
