"""tgs_joint_loss with Options(method="tgs", joint_loss=True): the step against the operator on a slide joint."""

import numpy as np
import pytest

from neuron_sim import ops
from neuron_sim.sim import Sim
from neuron_sim.solver.solver import Options
from neuron_sim.solver.tgs.tgs_contact_joint.reference import tgs_contact_joint
from tests.solver.wiring.test_tgs_active_rows import SETTINGS, check_commit, committed, entry, stepped

SLIDE = '''<mujoco><option timestep=".125" gravity="0 0 0"/>
  <worldbody><body pos="0 0 1"><joint type="slide" axis="1 0 0" frictionloss="2"/><geom size=".1" mass="1"/></body>
  </worldbody></mujoco>'''
QPOS = np.array([[0.]])
QVEL = np.array([[1.]])


def test_tgs_joint_loss_slide():
    sim = stepped(Options(method='tgs', joint_loss=True, **SETTINGS), SLIDE, QPOS, QVEL)
    state, args = entry(SLIDE, QPOS, QVEL)
    accumulated = np.zeros((1, 1))

    def insert(linear, angular, position, xquat, impulse, duration, sweep):
        if not sweep:
            accumulated[...] = 0
        trace = ops.reference('tgs_joint_loss')(
            position, xquat, linear, angular, args['inv_mass'], args['inv_inertia'], np.array([[[0, 1]]]),
            np.array([[[1., 0, 0]]]), np.zeros((1, 1), bool), np.full((1, 1), 2.), np.ones((1, 1), bool), duration,
            1, 1, accumulated=accumulated)
        linear[...], angular[...] = trace.linear[:, :, -1], trace.angular[:, :, -1]
        accumulated[...] = trace.impulse[:, :, -1]
        assert np.all(np.abs(accumulated) <= 2 * duration * (1 + 1e-12))

    trace = tgs_contact_joint(**args, inserts=(('sweep', insert),))
    qpos, qvel = committed(state, trace)
    check_commit(sim, qpos, qvel)
    assert 0 < qvel[0, 0] < QVEL[0, 0]


def test_tgs_joint_loss_refusals():
    with pytest.raises(NotImplementedError, match='slide limits'):
        Sim(SLIDE, 1, 'reference', np.float64, options=(Options(method='tgs', **SETTINGS),)).step()
    with pytest.raises(ValueError, match='method="tgs"'):
        Options(joint_loss=True)
    hinge = SLIDE.replace('type="slide"', 'type="hinge"')
    with pytest.raises(NotImplementedError):
        Sim(hinge, 1, 'reference', options=(Options(method='tgs', joint_loss=True),))
