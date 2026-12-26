"""deformed_surface_export as a tool: the triangle list of a bind mesh skinned to the bodies of a stepped simulation."""

import numpy as np

from neuron_sim import ops
from tests.render.wiring.test_render_pose import moving
from tests.render.wiring.test_render_skinning import bound_mesh

SURFACE = dict(tri=np.array([[0, 1, 2]], np.int32), smoothing_group=np.zeros(1, np.int32),
               uv=np.array([[[0, 0], [1, 0], [0, 1]]], np.float32), seam=np.zeros((1, 3), np.int32))


def test_deformed_surface_export_tool():
    sim = moving()
    skin = bound_mesh(sim)
    for _ in range(2):
        sim.step()
        result = sim.tool('deformed_surface_export', **skin, **SURFACE)
        poses = sim.read('xpos', 'xmat')
        nodes = ops.reference('render_skinning')(poses['xpos'], poses['xmat'], **skin).position
        target = ops.reference('deformed_surface_export')(nodes, SURFACE['tri'], SURFACE['smoothing_group'],
                                                          SURFACE['uv'], SURFACE['seam'])
        for value, reference in zip(result, target, strict=True):
            np.testing.assert_array_equal(value, reference, strict=True)
        np.testing.assert_array_equal(result.position, nodes[:, SURFACE['tri'].ravel()])
