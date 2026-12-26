"""cone_shard_layout as a tool: row transfer plans of the attached cone-group solve."""

import pytest

from neuron_sim.sim import Sim
from neuron_sim.solver.core.cone_shard_layout import plan_cone_shard_layout
from neuron_sim.solver.solver import Options
from tests.solver.wiring.test_noslip_restart import groove

XML = '''<mujoco><option cone="elliptic"><flag island="disable"/></option>
  <worldbody><geom type="plane" size="0 0 .1" conaffinity="0"/>
    <body pos="0 0 .09"><joint type="slide" axis="0 0 1"/>
      <geom size=".1" priority="1" condim="3" contype="0"/></body>
    <body pos="1 0 .09"><joint type="slide" axis="0 0 1" range="-.2 .2" frictionloss=".1"/>
      <geom size=".1" priority="1" condim="4" contype="0"/></body>
  </worldbody></mujoco>'''


def test_cone_shard_layout_tool_matches_the_plan():
    sim = Sim(XML, 2, 'reference', options=(Options(cone_groups=True),))
    sim.step()
    mapping = ((1, 0), (0, 1))
    layout = sim.tool('cone_shard_layout', physical_envs=2, mapping=mapping)
    assert layout == plan_cone_shard_layout(sim._model, sim._data, 2, mapping)
    assert [part.global_env for part in layout.environments] == [1, 0]
    assert all(group.active for part in layout.environments for group in part.groups)


def test_cone_shard_layout_needs_cone_groups():
    sim = Sim(XML, 1, 'reference', options=(Options(method='newton'),))
    with pytest.raises(ValueError, match='cone_groups'):
        sim.tool('cone_shard_layout', physical_envs=1, mapping=((0, 0),))


def test_cone_shard_layout_on_decomposed_meshes():
    """The plan checks contacts against the candidates in model (piece) geom ids."""
    sim = groove(Options(cone_groups=True))
    mapping = ((1, 0), (0, 1))
    layout = sim.tool('cone_shard_layout', physical_envs=2, mapping=mapping)
    assert layout == plan_cone_shard_layout(sim._model, sim._data, 2, mapping)
