"""One cascade projection per level for all cameras of an environment: shadow_map='cascade' with fit 'union'."""

import numpy as np
import pytest
from numpy.testing import assert_array_equal as equal

from neuron_sim import ops
from neuron_sim.render.solver import Options
from neuron_sim.sim import Sim
from tests.render.wiring.test_cascade_shadow import BIAS, SPLITS, cascade
from tests.render.wiring.test_raster_clip import on_host
from tests.render.wiring.test_shadow_depth_pass import SCENE, SIZE, SUN, attached, check, frame


def test_camera_union_map():
    sim = attached(shadow_map='cascade', shadow_bias=(BIAS, 0., 0.), cascade={'splits': SPLITS, 'fit': 'union'})
    for _ in range(2):
        sim.step()
        ray = frame(sim)
        camera, fitted, expected = cascade(sim, ray, 'union')
        union = ops.reference('shadow_camera_union')(fitted.corners, camera[-1], (SIZE, SIZE))
        assert union.active.all()
        equal(fitted.light_matrix, np.broadcast_to(union.light_matrix[:, None], fitted.light_matrix.shape))
        check(sim, ray, [SUN], expected.visibility[..., None])


@pytest.mark.simulator
def test_camera_union_map_on_the_simulator():
    sim = Sim(SCENE, nenv=2, device='sim')
    sim.write(qvel=np.linspace(.2, .6, 2, dtype=np.float32)[:, None])
    sim.attach(Options(shadows=True, shadow_size=SIZE, shadow_map='cascade', shadow_bias=(BIAS, 0., 0.),
                       cascade={'splits': SPLITS, 'fit': 'union'}))
    for _ in range(2):
        sim.step()
        assert on_host('step_shadow')
        ray = frame(sim)
        _, _, expected = cascade(sim, ray, 'union')
        check(sim, ray, [SUN], expected.visibility[..., None])
