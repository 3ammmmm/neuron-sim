"""render_occlusion_hierarchy as a tool: visible instances tested against the published depth images."""

from neuron_sim import ops, render
from tests.render.wiring.test_external_camera_packet import FAR, NEAR, same, stepped
from tests.render.wiring.test_render_visibility import culled


def test_render_occlusion_hierarchy_tool():
    sim = stepped(3, render.Options(lighting=True))
    instances, visibility, clip = culled(sim)
    result = sim.tool('render_occlusion_hierarchy', world_aabb=visibility.world_aabb, visible=visibility.visible,
                      instance_id=instances.instance_id, near=NEAR, far=FAR)
    images = sim.read('raster_depth', 'raster_geomid')
    assert (images['raster_geomid'] >= 0).any()
    expected = ops.reference('render_occlusion_hierarchy')(
        visibility.world_aabb, visibility.visible, instances.instance_id, clip, images['raster_depth'],
        images['raster_geomid'] >= 0)
    same(result, expected)
