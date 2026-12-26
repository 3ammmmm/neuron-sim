"""Pixel arbitration against independent world-space C hits and the float32 NumPy reference."""

from types import SimpleNamespace

import numpy as np
import pytest

from neuron_sim.render.core.raster.static import pixels
from neuron_sim.render.core.render_mesh import make_render_mesh
from neuron_sim.render.core.raster_setup import reference as _raster_setup
from neuron_sim.render.core.raster import reference as raster
from neuron_sim.primitives.ray_prim.reference import ray_sphere
from tests.render.core.test_raster_setup import execute
from tests.render.core import test_raster_planar_sphere_occlusion as occlusion
from tests.render.core import test_raster as witness


def sample(frame, pixel, plane, sphere):
    env, cam, row, col = pixel
    model, data = frame.model, frame.data
    origin, world = witness.pixel_ray(frame, pixel)
    hits, distances = witness.candidates(frame, env, origin, world)
    mesh = make_render_mesh(model)
    primitives = np.concatenate((mesh.tri_geom, mesh.plane_geom))
    primitive = np.flatnonzero(primitives == plane)[0]
    coef, mask = _raster_setup.coefficients(_raster_setup.transform(model, data))
    tiles, directions = pixels(model)
    tile, lane = np.argwhere(tiles.indices == row * frame.mjm.cam_resolution[cam, 0] + col)[0]
    rotation = data.geom_xmat[env, sphere]
    point = np.einsum('i,ij->j', origin - data.geom_xpos[env, sphere], rotation)
    direction = np.einsum('i,ij->j', world, rotation)
    inputs = (directions[cam, tile, lane], coef[env, cam, primitive], plane if mask[env, cam, primitive] else -1,
              point, direction)
    reference_root = ray_sphere(model.geom_size[sphere], point, direction)
    winner = min((gid for gid in (plane, sphere) if hits[gid]), key=distances.__getitem__, default=-1)
    assert frame.image.raster_geomid[pixel] == winner
    assert hits[sphere] == (reference_root >= 0)
    return inputs, (winner, distances[winner] if winner >= 0 else -1., frame.image.raster_depth[pixel],
                    distances[sphere], reference_root)


def synthetic_sample(position, plane, *, ball_first=False):
    sphere = f'<geom name="ball" type="sphere" size="1" pos="{position}"/>'
    world = occlusion.CAMERA + (sphere + plane if ball_first else plane + sphere)
    mjm, _, model, data = occlusion.scene(world, np.float32)
    frame = SimpleNamespace(mjm=mjm, model=model, data=data, image=raster.run(model, data))
    ball = mjm.geom('ball').id
    return model, ball, sample(frame, occlusion.PIXEL, mjm.geom('flat').id, ball)


@pytest.fixture(scope='module')
def scenes(tmp_path_factory):
    miss = '1.0625 1.0625 -4'
    small = '<geom name="flat" type="plane" size=".1 .1 .1" pos="0 0 -5"/>'
    samples = [synthetic_sample(pos, plane) for pos, plane in (
        ('.25 .25 -4', occlusion.PLANE), ('.5 .5 -8', occlusion.PLANE), (miss, occlusion.PLANE),
        ('0 0 1', occlusion.PLANE), (miss, small))]
    model, ball, _ = samples[0]
    simple = [item for _, _, item in samples]
    assert [item[1][0] for item in simple] == [1, 0, 0, 1, -1]
    synthetic = model, ball, simple
    tilted = '<geom name="flat" type="plane" size="0 0 .1" pos="0 0 -5" euler="20 35 0"/>'
    model, ball, item = synthetic_sample(miss, tilted, ball_first=True)
    slope = model, ball, [item]
    path = tmp_path_factory.mktemp('poses') / 'poses.npz'
    witness.freeze(path)
    frame = witness.restore(path, np.float32)
    head, cam = frame.mjm.geom('head').id, frame.mjm.camera('egocentric').id
    recorded = [sample(frame, (0, cam, row, col), frame.mjm.geom('floor').id, head) for row, col in ((3, 11), (21, 15))]
    return synthetic, (frame.model, head, recorded), slope


@pytest.fixture(scope='module', params=[pytest.param('nki', marks=pytest.mark.simulator),
                                        pytest.param('trn2', marks=pytest.mark.compiled)])
def results(request, scenes, tmp_path_factory):
    from neuron_sim.render.core import raster_plane_sphere_pixel as kernel
    from tests.support import kernel_contract_checks as _testing

    runs = []
    for (model, sphere, cases), count in zip(scenes, (129, 7, 1), strict=True):
        built = kernel.build(model, G=(count + 127) // 128, sphere_id=sphere)
        inputs = [np.zeros(shape, dtype) for shape, dtype in zip(built.shapes, built.dtypes, strict=True)]
        for env in range(count):
            for arg, value in zip(inputs, cases[env % len(cases)][0], strict=True):
                arg.reshape(-1, *arg.shape[2:])[env] = np.asarray(value).reshape(arg.shape[2:])
        compiled = request.param == 'trn2'
        folder = tmp_path_factory.mktemp(request.param)
        if compiled:
            output = execute(built, inputs, True, folder)
        else:
            with _testing.simulator_only():
                output = execute(built, inputs, False, folder)
        runs.append(([field.reshape(-1)[:count] for field in output], cases))
    return runs


@pytest.mark.parametrize(('group', 'case'), [(0, idx) for idx in range(5)] + [(1, 0), (1, 1), (2, 0)],
                         ids=['sphere-first', 'plane-first', 'sphere-miss', 'surface-zero', 'both-miss',
                              'state1005', 'state1005-floor', 'tilted-plane'])
def test_pixel(results, group, case):
    from tests.support import kernel_contract_checks as _testing

    fields, cases = results[group]
    root_hit, root, hit, geomid, depth = (field[case::len(cases)] for field in fields)
    winner, c_depth, reference_depth, c_root, reference_root = cases[case][1]
    assert geomid.dtype == np.int32
    np.testing.assert_array_equal(root_hit, c_root >= 0)
    np.testing.assert_array_equal(hit, winner >= 0)
    np.testing.assert_array_equal(geomid, winner)
    model = 'humanoid' if group == 1 else 'ray'
    for expected in (c_depth, reference_depth):
        _testing.assert_kernel_fields('raster', model, {'raster_depth': depth},
                                      {'raster_depth': np.full_like(depth, expected)})
    if c_root >= 0:
        np.testing.assert_array_equal(root > 0, c_root > 0)
        for expected in (c_root, reference_root):
            _testing.assert_kernel_fields('ray', model, {'ray_dist': root}, {'ray_dist': np.full_like(root, expected)})
    if group == 0 and case == 3:
        assert c_root == 0 and winner >= 0
        np.testing.assert_array_equal(root, 0.)
        np.testing.assert_array_equal(depth, 0.)
    if winner < 0:
        np.testing.assert_array_equal(depth, -1.)
