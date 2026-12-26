"""Cube shadow maps switched on in the shadow step for the point lights."""

import numpy as np

from neuron_sim import ops
from neuron_sim.render.wiring import shadow_maps
from tests.render.wiring.test_shadow_depth_pass import LAMP, SIZE, attached, check, frame, scene

BIAS = .01


def test_point_shadow_map():
    sim = attached(shadow_map='point', shadow_bias=(BIAS, 0., 0.))
    for _ in range(2):
        sim.step()
        ray = frame(sim)
        model, tri, points = scene(sim, ray)
        eye = ray.data.light_xpos[:, [LAMP]]
        view, projection, near, far = shadow_maps.cube_views(eye, points)
        dtype = tri.dtype
        maps = ops.reference('shadow_depth_pass')(
            tri, view.astype(dtype), projection.astype(dtype), near.astype(dtype), far.astype(dtype),
            np.ones(tri.shape[:2], bool), SIZE, SIZE)
        # The lamp hangs 2.5 above the ground, which reaches at most 2.4 to its side: every triangle lies in the
        # cone of the face looking down (-z, face 5), so the other five faces see nothing.
        faces = maps.valid.reshape(len(tri), 6, SIZE, SIZE).any(axis=(-2, -1))
        assert faces[:, 5].all() and not faces[:, :5].any()
        cube = maps.depth.reshape(len(tri), 1, 6, SIZE, SIZE)
        expected = ops.reference('point_shadow')(
            ray.position, eye.astype(dtype), np.eye(3, dtype=dtype)[None], cube, near[:, ::6], far[:, ::6], BIAS,
            ray.valid).visibility
        check(sim, ray, [LAMP], expected)
