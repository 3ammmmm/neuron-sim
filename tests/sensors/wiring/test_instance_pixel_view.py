"""instance_pixel_view as a query: per-body pixel statistics of the segmentation and depth images of the step."""

import numpy as np
from numpy.testing import assert_array_equal

from neuron_sim import ops
from tests.sensors.wiring.test_depth_point_view import camera_sim, same


def test_instance_pixel_view_measures_bodies():
    """Objects default to the bodies that carry the imaged geoms; the counts are the pixels of each body's geom."""
    model, sim = camera_sim()
    bodies = np.array([model.body('amber').id, model.body('jade').id])
    result = sim.query('instance_pixel_view', instance_id=bodies)
    state = sim.read('raster_geomid', 'raster_depth')
    expected = ops.reference('instance_pixel_view')(state['raster_geomid'], state['raster_depth'],
                                                    np.asarray(model.geom_bodyid), bodies)
    same(result, expected)
    for slot, name in enumerate(('amber', 'jade')):
        assert_array_equal(result.pixel_count[..., slot],
                           (state['raster_geomid'] == model.geom(name).id).sum(axis=(-2, -1)))
    assert result.pixel_count.any()


def test_instance_pixel_view_with_a_label_table():
    """A caller table maps geoms to objects; without instance_id every object of the table is measured."""
    model, sim = camera_sim()
    table = np.full(model.ngeom, -1, np.int32)
    table[model.geom('jade').id] = 7
    result = sim.query('instance_pixel_view', label_to_instance=table)
    state = sim.read('raster_geomid', 'raster_depth')
    expected = ops.reference('instance_pixel_view')(state['raster_geomid'], state['raster_depth'], table,
                                                    np.array([7]))
    same(result, expected)
    assert result.pixel_count.shape == (3, model.ncam, 1)


def test_instance_pixel_view_empty_and_unsigned_selections():
    """An empty instance_id or label table selects nothing; unsigned IDs measure the same objects as signed ones."""
    model, sim = camera_sim()
    for options in (dict(instance_id=[]), dict(label_to_instance=[]), dict(label_to_instance=[], instance_id=[])):
        result = sim.query('instance_pixel_view', **options)
        assert result.pixel_count.shape == (3, model.ncam, 0)
        assert result.bbox.shape == (3, model.ncam, 0, 4) and result.centroid.shape == (3, model.ncam, 0, 2)
        assert result.depth_mean.shape == (3, model.ncam, 0)
    bodies = np.array([model.body('amber').id, model.body('jade').id])
    same(sim.query('instance_pixel_view', instance_id=bodies.astype(np.uint32)),
         sim.query('instance_pixel_view', instance_id=bodies))
    table = np.asarray(model.geom_bodyid).astype(np.uint16)
    same(sim.query('instance_pixel_view', label_to_instance=table, instance_id=bodies),
         sim.query('instance_pixel_view', instance_id=bodies))
