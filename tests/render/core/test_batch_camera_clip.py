"""The batch camera query ignores the step's raster variants, so every device gives the same image.

Options.clip only changes the lit and textured raster passes of the step. sim.query('batch_camera') renders
the plain frame on the host, as the simulator and trainium kernels do.
"""

import numpy as np

from neuron_sim import ops
from neuron_sim.render.solver import Options
from neuron_sim.sim import Sim
from tests.render.wiring.test_shadow_depth_pass import SCENE

IMAGES = ('raster_depth', 'raster_geomid', 'raster_rgb', 'raster_normal')
# camera 'high' sees the blocker at about 2.8 and the ground behind it from about 3; 'side' keeps everything
CLIP = np.array([[3., 20.], [.1, 20.]])


def posed(**options):
    sim = Sim(SCENE, nenv=2)
    sim.write(qvel=np.array([[.2], [.5]], dtype=np.float32))
    sim.attach(Options(lighting=True, **options))
    sim.forward()
    return sim


def test_batch_camera_ignores_clip():
    clipped, plain = posed(clip=CLIP), posed()
    images = clipped.query('batch_camera')
    expected = ops.reference('raster')(plain._model.cast(plain._data.dtype), clipped._data)
    for name in IMAGES:
        np.testing.assert_array_equal(images[name], getattr(expected, name))
        np.testing.assert_array_equal(images[name], plain.query('batch_camera')[name])
    cut = ops.reference('raster_clip')(clipped._model, clipped._data, CLIP)
    assert np.any(images['raster_geomid'] != cut.raster_geomid)
