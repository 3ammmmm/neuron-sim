"""pose_publish_shard_layout as a tool: shard routes of the pose export attached to a simulation."""

import numpy as np
import pytest

from neuron_sim import render
from neuron_sim.render.export import pose_publish_shard_layout as routes
from tests.render.wiring.test_render_pose import moving

GROUPS = [[6, 1], [3, 5, 0, 2, 4]]


def test_pose_publish_shard_layout_tool():
    sim = moving(7)
    sim.attach(render.Options(poses=True))
    assert sim.tool('pose_publish_shard_layout', groups=GROUPS) == routes.build(sim._model, sim._data, GROUPS)
    sim.step()
    publication = sim.tool('pose_publish_shard_layout', groups=2)
    assert publication == routes.build(sim._model, sim._data, 2)
    np.testing.assert_array_equal([row.time for row in publication.rows], sim.read('time')['time'])


def test_pose_publish_shard_layout_needs_pose_export():
    sim = moving()
    with pytest.raises(ValueError, match='pose export is not enabled'):
        sim.tool('pose_publish_shard_layout', groups=1)
