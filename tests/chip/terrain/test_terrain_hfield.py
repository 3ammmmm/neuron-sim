"""Spheres on a height-field terrain on a NeuronCore come to rest where the host simulation puts them."""

import numpy as np
import pytest

from tests.api.robotics.test_scene_terrain import RADIUS, REST, STEPS, flat_spot, stairs_scene, stairs_terrain

pytestmark = pytest.mark.chip

NENV = 128
NEAR = ((0.6, -0.4), (-0.6, 0.5), (0.1, 0.1))      # three spots on different treads


def _rest(device, nenv):
    terrain = stairs_terrain()
    spots = [flat_spot(terrain, RADIUS, near) for near in NEAR]
    scene, balls, rest = stairs_scene(spots)
    scene.build(nenv=nenv, device=device)
    scene.step(STEPS)
    return np.stack([ball.get_pos() for ball in balls], axis=1), rest


def test_spheres_rest_at_the_cpu_heights():
    expected, rest = _rest("cpu", 1)
    pos, _ = _rest("trainium", NENV)
    assert pos.shape == (NENV, len(NEAR), 3)
    np.testing.assert_allclose(pos[..., 2], np.broadcast_to(expected[0, :, 2], pos.shape[:2]), atol=REST)
    np.testing.assert_allclose(pos[..., 2], np.broadcast_to(rest, pos.shape[:2]), atol=REST)
    np.testing.assert_allclose(pos[..., :2], np.broadcast_to(expected[0, :, :2], pos[..., :2].shape), atol=1e-2)
