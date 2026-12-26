"""Reset of the friction cone Sim takes the same keywords as Sim.reset."""

import inspect

import numpy as np

from neuron_sim.runtime.layout_constraint import make_constraint_layout
from neuron_sim.sim import Sim
from neuron_sim.solver.core.step_friction_cone import FrictionConeSim

_XML = '''<mujoco><option cone="elliptic"><flag island="disable"/></option>
  <worldbody><geom type="plane" size="0 0 .1" conaffinity="0"/>
    <body pos="0 0 .09"><joint type="slide" axis="0 0 1"/><geom size=".1" condim="3" contype="0"/></body>
    <body pos="1 0 .09"><joint type="slide" axis="0 0 1" range="-.2 .2"/><geom size=".1" condim="4" contype="0"/></body>
  </worldbody></mujoco>'''


def test_reset_keywords_match_sim():
    own = inspect.signature(FrictionConeSim.reset).parameters
    base = inspect.signature(Sim.reset).parameters
    assert list(own) == list(base)
    assert all(own[name].kind == base[name].kind for name in base)


def test_reset_policy_sets_start_and_keeps_row_keys():
    sim = FrictionConeSim(_XML, 2)
    sim.forward()
    calls = []

    def lift(sim_, env_ids, start, episodes):
        calls.append((env_ids.tolist(), episodes.tolist()))
        qpos = start['qpos'].copy()
        qpos[:, 1] = .1
        return {'qpos': qpos}

    sim.reset([1], policy=lift)
    assert calls == [([1], [1])]
    np.testing.assert_array_equal(sim._data.qpos[1], np.array([0, .1], dtype=np.float32))
    rows = make_constraint_layout(sim._model)
    for name in ('efc_type', 'efc_id'):
        np.testing.assert_array_equal(getattr(sim._data, name)[1], getattr(rows, name))
