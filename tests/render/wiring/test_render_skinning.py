"""render_skinning as a tool: an external bind mesh skinned to the body poses of a stepped simulation."""

import numpy as np
import pytest

from neuron_sim import ops
from tests.render.export.test_render_skinning import kernel_check
from tests.render.wiring.test_render_pose import moving


def bound_mesh(sim):
    """Bind a three-vertex mesh to bodies 1 and 2 at their current poses in environment 0."""
    poses = sim.read('xpos', 'xmat')
    bodyid = np.array([1, 2], np.int32)
    rotation = poses['xmat'][0, bodyid]
    inverse = np.zeros((2, 4, 4), np.float32)
    inverse[:, :3, :3] = rotation.swapaxes(-1, -2)
    inverse[:, :3, 3] = -(rotation.swapaxes(-1, -2) @ poses['xpos'][0, bodyid, :, None])[..., 0]
    inverse[:, 3, 3] = 1
    return {'bodyid': bodyid, 'inverse_bind': inverse,
            'position': np.array([[0, 0, .6], [.4, .1, .9], [.2, .05, .7]], np.float32),
            'normal': np.array([[0, 0, 1], [1, 0, 0], [0, 1, 1]], np.float32),
            'jointid': np.array([[0, 1], [1, 0], [0, 1]], np.int32),
            'weight': np.array([[1, 0], [1, 0], [.5, .5]], np.float32)}


def test_render_skinning_tool():
    sim = moving()
    tables = bound_mesh(sim)
    sim.step()
    result = sim.tool('render_skinning', **tables)
    poses = sim.read('xpos', 'xmat')
    expected = ops.reference('render_skinning')(poses['xpos'], poses['xmat'], **tables)
    for value, target in zip(result, expected, strict=True):
        np.testing.assert_array_equal(value, target, strict=True)


@pytest.mark.simulator
def test_render_skinning_tool_kernel():
    sim = moving(device='sim')
    tables = bound_mesh(sim)
    sim.step()
    result = sim.tool('render_skinning', **tables)
    poses = sim.read('xpos', 'xmat')
    kernel_check(result, ops.reference('render_skinning')(poses['xpos'], poses['xmat'], **tables))
