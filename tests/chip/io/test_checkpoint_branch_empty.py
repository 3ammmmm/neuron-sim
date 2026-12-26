"""Fork and branch restore of an empty trainium batch (nenv 0) give a Sim that owns its storage."""

import pytest

import neuron_sim as ns
from neuron_sim.io.checkpoint.checkpoint_branch_ownership import check_branch_ownership, restore_branches

pytestmark = pytest.mark.chip

XML = """
<mujoco>
  <worldbody>
    <body pos="0 0 .3">
      <freejoint/>
      <geom type="box" size=".1 .1 .1"/>
    </body>
  </worldbody>
</mujoco>
"""


def test_fork_of_an_empty_batch(tmp_path):
    sim = ns.Sim(XML, 0, "trainium")
    path = tmp_path / "empty"
    sim.save(path)
    branch = sim.fork(path)
    assert branch.nenv == 0 and branch._data is not sim._data
    check_branch_ownership(sim, branch)
    assert branch.read("qpos")["qpos"].shape == (0, 7)


def test_branches_of_an_empty_batch(tmp_path):
    sim = ns.Sim(XML, 0, "trainium")
    path = tmp_path / "empty"
    sim.save(path)
    left, right = restore_branches(sim, path)
    assert left._data is not right._data and left._data is not sim._data
    check_branch_ownership(sim, left)
