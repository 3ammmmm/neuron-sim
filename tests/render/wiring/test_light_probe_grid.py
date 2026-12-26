"""Probe lattice switched on as a render term: surface colour times the probe light is added to the frame."""

import numpy as np

from neuron_sim import ops
from tests.render.wiring.test_area_lighting import check, lit
from tests.render.wiring.test_camera_distortion import attached

_RNG = np.random.default_rng(7)
GRID = dict(origin=np.array((-1.5, -1.5, -1), np.float32), spacing=np.array((1.5, 1.5, 1), np.float32),
            coeff=np.concatenate((_RNG.uniform(.4, 1, (4, 3, 3, 1, 3)), _RNG.uniform(-.2, .2, (4, 3, 3, 3, 3))),
                                 axis=-2).astype(np.float32),
            probe_valid=np.ones((4, 3, 3), bool), occlusion=_RNG.uniform(0, .5, (4, 3, 3)).astype(np.float32))


def test_light_probe_grid_term():
    sim = attached(ops.Use('light_probe_grid', **GRID))
    for _ in range(2):
        sim.step()
        images, hit = lit(sim)
        light, sampled = ops.reference('light_probe_grid')(
            GRID['origin'], GRID['spacing'], GRID['coeff'], GRID['probe_valid'], GRID['occlusion'], hit.position,
            images['raster_normal'], hit.valid)
        assert sampled.any()
        check(sim, hit.base_rgb * light, images)
