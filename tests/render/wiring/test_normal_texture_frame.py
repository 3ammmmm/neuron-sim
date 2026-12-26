"""Decal normal maps in the lighting step: surface_decal maps them through normal_texture_frame on the decal frame."""

import numpy as np
from numpy.testing import assert_allclose as close

from neuron_sim import ops
from tests.render.wiring.test_light_profile import attached, published
from tests.render.wiring.test_surface_decal import CLAMP, DECALS, check, composite

# the normal channel reads texture 1: one colour, a normal tilted away from the surface normal
MAPPED = dict(DECALS, bindings=[[(0, (1., 1.), (0., 0.), CLAMP), (1, (1., 1.), (0., 0.), CLAMP), None]])
NORMAL_RGB = np.float32([.7, .5, .8])


def test_normal_texture_frame_step():
    sim = attached(decals=MAPPED)
    for _ in range(2):
        sim.step()
        images, hit = published(sim)
        composited = composite(images, hit, MAPPED)
        covered = (composited.source >= 0) & (composited.coverage > 1 - 1e-6)
        assert covered.any()
        count = covered.sum()
        # a world-fixed decal with identity axes: its frame triangle is the origin and the local X and Y axes
        mapped = ops.reference('normal_texture_frame')(
            np.broadcast_to(np.float32([[0, 0, 0], [1, 0, 0], [0, 1, 0]]), (count, 3, 3)),
            np.broadcast_to(np.float32([[0, 0], [1, 0], [0, 1]]), (count, 3, 2)),
            images['raster_normal'][covered], np.ones(count, bool), np.broadcast_to(NORMAL_RGB, (count, 3)),
            np.ones(count, bool))
        assert mapped.applied.all()
        assert not np.allclose(mapped.world_normal, images['raster_normal'][covered], atol=1e-3)
        close(composited.world_normal[covered], mapped.world_normal, atol=1e-5)
        check(sim, images, hit, composited)
