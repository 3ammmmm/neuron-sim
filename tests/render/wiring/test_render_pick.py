"""render_pick as a query on the published raster images: nearest geom and world point at given pixels."""

import numpy as np

from neuron_sim import ops, render
from neuron_sim.sim import Sim
from tests.render.wiring.test_batch_camera import BOX, XML


def test_render_pick_query():
    sim = Sim(XML, nenv=2, device='reference')
    sim.attach(render.Options(lighting=True))
    sim.step()
    queries = np.array([[[0, 3, 2], [1, 0, 0], [0, 8, 0]]] * 2, np.int32)
    picked = sim.query('render_pick', queries=queries)

    state = sim.read('raster_depth', 'raster_geomid', 'cam_xpos', 'cam_xmat')
    focal = 6 / (2 * np.tan(np.deg2rad(np.asarray(sim._model.cam_fovy, np.float64)) / 2))
    intrinsics = np.stack((focal, focal, np.full(2, 4.), np.full(2, 3.)), axis=-1).astype(np.float32)
    ids = state['raster_geomid'][..., None]
    expected = ops.reference('render_pick')(state['raster_depth'][..., None], ids, ids, True, True, 1, 1,
                                            state['cam_xpos'], state['cam_xmat'], intrinsics, queries)
    for actual, wanted in zip(picked, expected, strict=True):
        np.testing.assert_array_equal(actual, wanted)
    np.testing.assert_array_equal(picked.valid, np.broadcast_to([True, True, False], (2, 3)))
    np.testing.assert_array_equal(picked.instance_id[:, 0], BOX)
    np.testing.assert_array_equal(picked.instance_id[:, 1], state['raster_geomid'][:, 1, 0, 0])
    np.testing.assert_array_equal(picked.primitive_id, picked.instance_id)
    np.testing.assert_allclose(picked.world_pos[:, 0, 2], .4, atol=1e-4)
