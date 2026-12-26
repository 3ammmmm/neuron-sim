"""Cone groups after a plain Sim.reset: the reset rows keep the fixed row keys and step again."""

import numpy as np
import pytest

from neuron_sim.runtime.layout_constraint import make_constraint_layout
from neuron_sim.sim import Sim
from neuron_sim.solver.solver import Options

XML = '''<mujoco><option cone="elliptic"><flag island="disable"/></option>
  <worldbody><geom type="plane" size="0 0 .1" conaffinity="0"/>
    <body pos="0 0 .09"><joint type="slide" axis="0 0 1"/>
      <geom size=".1" priority="1" condim="3" contype="0"/></body>
    <body pos="1 0 .09"><joint type="slide" axis="0 0 1" range="-.2 .2" frictionloss=".1"/>
      <geom size=".1" priority="1" condim="4" contype="0"/></body>
  </worldbody></mujoco>'''


def _keys(sim):
    return sim.read('efc_type', 'efc_id')


def test_plain_reset_keeps_the_row_keys_and_steps():
    sim = Sim(XML, 2, 'cpu', options=(Options(cone_groups=True),))
    layout = make_constraint_layout(sim._model)
    assert layout.nc
    sim.step()
    sim.reset([0])
    keys = _keys(sim)
    for name in ('efc_type', 'efc_id'):
        np.testing.assert_array_equal(keys[name], np.broadcast_to(getattr(layout, name), keys[name].shape))
    sim.step()
    assert np.isfinite(sim.read('qpos')['qpos']).all()


def test_reset_rows_step_like_a_fresh_sim():
    sim = Sim(XML, 2, 'cpu', options=(Options(cone_groups=True),))
    sim.step(3)
    sim.reset()
    sim.step(2)
    fresh = Sim(XML, 2, 'cpu', options=(Options(cone_groups=True),))
    fresh.step(2)
    np.testing.assert_array_equal(sim.read('qpos')['qpos'], fresh.read('qpos')['qpos'])


@pytest.mark.chip
def test_plain_reset_keeps_the_row_keys_on_trainium():
    """The device reset table holds the full keys, so a plain reset leaves no blank contact suffix."""
    sim = Sim(XML, 2, 'trn', options=(Options(cone_groups=True),))
    layout = make_constraint_layout(sim._model)
    assert layout.nc
    sim.step()
    sim.reset([0])
    keys = _keys(sim)
    for name in ('efc_type', 'efc_id'):
        np.testing.assert_array_equal(keys[name], np.broadcast_to(getattr(layout, name), keys[name].shape))
    plan = sim.tool('cone_shard_layout', physical_envs=2, mapping=((0, 0), (1, 1)))
    assert [part.global_env for part in plan.environments] == [0, 1]
    sim.step()
    assert np.isfinite(sim.read('qpos')['qpos']).all()
