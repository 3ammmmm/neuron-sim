"""Reflection probe switched on as a render term: material specular times its reflection is added to the frame."""

import numpy as np

from neuron_sim import ops
from tests.render.wiring.test_area_lighting import check, lit
from tests.render.wiring.test_camera_distortion import attached

PROBE = dict(probe_xpos=np.array([[.5, -.3, 0]], np.float32), probe_xmat=np.eye(3, dtype=np.float32)[None],
             size=np.array([[2.5, 1.5, 1.5]], np.float32), capture=np.zeros((1, 3), np.float32),
             blend=np.array([.3], np.float32),
             cubemaps=np.random.default_rng(11).uniform(0, 1, (1, 6, 4, 4, 3)).astype(np.float32),
             fallback=np.array((.1, .1, .12), np.float32))


def test_reflection_probe_term():
    sim = attached(ops.Use('reflection_probe', **PROBE))
    for _ in range(2):
        sim.step()
        images, hit = lit(sim)
        result = ops.reference('reflection_probe')(
            hit.position, images['raster_normal'], hit.view, hit.valid, PROBE['probe_xpos'], PROBE['probe_xmat'],
            PROBE['size'], PROBE['capture'], PROBE['blend'], PROBE['cubemaps'], PROBE['fallback'])
        assert result.sampled.any()
        check(sim, hit.specular[..., None] * result.rgb, images)
