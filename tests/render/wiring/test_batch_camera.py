"""batch_camera as a query: the raster images of the current poses, without stepping."""

import numpy as np

from neuron_sim import ops
from neuron_sim.sim import Sim

XML = '''<mujoco><option gravity="0 0 0"/><worldbody>
    <light pos="0 0 3" dir="0 0 -1"/>
    <camera pos="0 0 2" fovy="60" resolution="8 6"/>
    <camera pos=".3 -.2 1.8" fovy="45" resolution="8 6"/>
    <geom type="plane" size="2 2 .1" rgba=".3 .6 .3 1"/>
    <body pos="0 0 .2"><joint type="slide" axis="1 0 0"/><geom type="box" size=".2 .2 .2" rgba=".9 .2 .1 1"/></body>
    </worldbody></mujoco>'''
BOX = 1
IMAGES = ('raster_depth', 'raster_geomid', 'raster_rgb', 'raster_normal')


def test_batch_camera_query():
    sim = Sim(XML, nenv=2, device='reference')
    sim.forward()
    published = sim.read(*IMAGES)
    images = sim.query('batch_camera')
    expected = ops.reference('batch_camera')(sim._model.cast(sim._data.dtype), sim._data)
    for name in IMAGES:
        np.testing.assert_array_equal(images[name], getattr(expected, name))
        np.testing.assert_array_equal(sim.read(name)[name], published[name])
    assert images['raster_geomid'].shape == (2, 2, 6, 8)
    assert np.all(images['raster_geomid'] >= 0)
    assert np.all(images['raster_geomid'][:, 0, 2:4, 3:5] == BOX)
    np.testing.assert_allclose(images['raster_depth'][:, 0, 2:4, 3:5], 1.6, atol=1e-5)
