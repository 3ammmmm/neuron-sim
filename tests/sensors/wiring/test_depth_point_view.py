"""depth_point_view as a query: point clouds from the depth images the render topic published in the step."""

import numpy as np
import pytest
from numpy.testing import assert_array_equal

from neuron_sim import ops, render
from neuron_sim.errors import InvalidTypeError, OutOfRangeError
from neuron_sim.sim import Sim
from tests.support.cases import pose_camera


def camera_sim(nenv=3, steps=2, lighting=True):
    """Two boxes seen by the two cameras of a moving rig, each environment with its own velocities, stepped."""
    model = pose_camera.scene()
    sim = Sim(model, nenv, 'reference')
    state = pose_camera.initial_state(model, nenv)
    sim.reset(qpos=state['qpos'], qvel=state['qvel'])
    if lighting:
        sim.attach(render.Options(lighting=True))
    sim.step(steps)
    return model, sim


def lens(model, dtype=np.float32):
    """The model's pinhole intrinsics (fx, fy, cx, cy) per camera, as the raster images them."""
    width, height = model.cam_resolution[0]
    focal = height / (2 * np.tan(np.deg2rad(model.cam_fovy.astype(np.float64)) / 2))
    return np.stack((focal, focal, np.full(model.ncam, width / 2), np.full(model.ncam, height / 2)),
                    axis=-1).astype(dtype)


def same(actual, expected):
    """Every field of two result tuples is equal."""
    assert type(actual) is type(expected)
    for name, value in zip(expected._fields, expected, strict=True):
        assert_array_equal(getattr(actual, name), value, err_msg=name)


def test_depth_point_view_unprojects_the_published_depth():
    """The query unprojects every pixel the raster hit, in world axes, as the operator does on the same images."""
    model, sim = camera_sim()
    result = sim.query('depth_point_view')
    state = sim.read('raster_depth', 'raster_geomid', 'cam_xpos', 'cam_xmat')
    depth = state['raster_depth']
    hit = state['raster_geomid'] >= 0
    expected = ops.reference('depth_point_view')(depth, state['cam_xpos'], state['cam_xmat'], lens(model),
                                                 depth.shape[2] * depth.shape[3], selected=hit)
    same(result, expected)
    framed = ~result.invalid
    assert hit.any() and framed.any() and not result.overflow.any()
    assert_array_equal(result.count[framed], hit.sum(axis=(-2, -1))[framed])
    for env, cam in zip(*np.nonzero(framed), strict=True):
        pixels = np.flatnonzero(hit[env, cam])
        assert_array_equal(result.source_pixel[env, cam, :len(pixels)], pixels)


def test_depth_point_view_in_a_body_frame():
    """With a reference body the points are given in that body's current frame."""
    model, sim = camera_sim()
    rig = model.body('rig').id
    result = sim.query('depth_point_view', reference=rig, capacity=16)
    state = sim.read('raster_depth', 'raster_geomid', 'cam_xpos', 'cam_xmat', 'xpos', 'xmat')
    expected = ops.reference('depth_point_view')(state['raster_depth'], state['cam_xpos'], state['cam_xmat'],
                                                 lens(model), 16, selected=state['raster_geomid'] >= 0,
                                                 ref_xpos=state['xpos'][:, rig], ref_xmat=state['xmat'][:, rig])
    same(result, expected)


def test_depth_point_view_refuses_a_model_without_cameras():
    sim = Sim('<mujoco><worldbody><body><freejoint/><geom size=".1"/></body></worldbody></mujoco>', 1, 'reference')
    sim.step()
    with pytest.raises(ValueError, match='no camera'):
        sim.query('depth_point_view')


def test_depth_point_view_checks_the_reference_body():
    """``reference`` is range-checked (-1 is not the last body), refuses a float and takes a body name."""
    model, sim = camera_sim()
    for bad in (-1, model.nbody):
        with pytest.raises(OutOfRangeError):
            sim.query('depth_point_view', reference=bad, capacity=16)
    with pytest.raises(InvalidTypeError):
        sim.query('depth_point_view', reference=2.7, capacity=16)
    same(sim.query('depth_point_view', reference='rig', capacity=16),
         sim.query('depth_point_view', reference=model.body('rig').id, capacity=16))
