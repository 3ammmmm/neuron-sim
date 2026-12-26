"""Boundary tables for the attached MPM grid through ``sim.tool``."""

from neuron_sim.mpm.core.scene_mpm_boundary import Region, load_mpm_boundary
from tests.mpm.wiring.test_mpm_volume_projection import scene_sim

REGIONS = (Region('z-', 'normal', friction=.5), Region('x+', 'sticky', motion='lid', priority=1))
MOTIONS = {'lid': (1, 0, 0)}


def test_tool_uses_the_attached_grid():
    sim, _ = scene_sim()
    index = sim.tool('scene_mpm_boundary', regions=REGIONS, motions=MOTIONS)
    assert index == load_mpm_boundary((3, 2, 2), 1, REGIONS, MOTIONS)
    assert index.grid_shape == (3, 2, 2)
    assert index.region_nodes[0] == (0, 2, 4, 6, 8, 10)
    assert index.region_nodes[1] == (8, 9, 10, 11)
    assert index.active[8, 0] == (1,) and index.conflicts[8, 0] == (1, 0)
