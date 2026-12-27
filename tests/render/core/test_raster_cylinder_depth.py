"""One camera ray arbitrated between a posed cylinder and a retained plane, against MuJoCo and the raster reference.

Each case is one scene of a camera, a plane and a cylinder. The kernel takes the pixel's camera-space ray, the poses
and the plane's raster-setup coefficients; the expected winner and axial depth are the nearer of ``mju_rayGeom`` for
the two geoms, and the raster reference's image at that pixel agrees.
"""

from types import SimpleNamespace

import numpy as np
import pytest

from neuron_sim.render.core.raster import reference as raster
from neuron_sim.render.core.raster.static import pixels
from neuron_sim.render.core.raster_setup import reference as _raster_setup
from neuron_sim.render.core.render_mesh import make_render_mesh
from tests.render.core import test_raster as witness
from tests.render.core.test_raster_setup import execute

SMALL = '<geom name="flat" type="plane" size=".1 .1 .1" pos="0 0 -5"/>'
TILTED = '<geom name="flat" type="plane" size="0 0 .1" pos="0 0 -5" euler="20 35 0"/>'

# (plane, cylinder attributes, expected winner)
CASES = (
    (witness.PLANE, 'size=".5 .5" pos="0 0 -3"', 'cylinder'),
    (witness.PLANE, 'size=".5 .5" pos="0 0 -8"', 'flat'),
    (witness.PLANE, 'size=".5 .5" pos="3 3 -4"', 'flat'),
    (witness.PLANE, 'size=".5 2" pos="0 0 -4" euler="90 0 0"', 'cylinder'),
    (SMALL, 'size=".5 .5" pos="3 3 -4"', None),
    (SMALL, 'size=".5 2" pos=".2 0 -3" euler="0 90 0"', 'cylinder'),
    (TILTED, 'size=".5 .5" pos="0 0 -9"', 'flat'),
)


def sample(case):
    """The kernel inputs of one scene and its expected (geom ID, depth)."""
    plane, cylinder, visible = case
    world = witness.OCCLUSION_CAMERA + plane + f'<geom name="cylinder" type="cylinder" {cylinder}/>'
    mjm, _, model, data = witness.scene(world, np.float32)
    frame = SimpleNamespace(mjm=mjm, model=model, data=data)
    env, cam, row, col = pixel = witness.PIXEL
    origin, direction = witness.pixel_ray(frame, pixel)
    hits, distances = witness.candidates(frame, env, origin, direction)
    flat, body = mjm.geom('flat').id, mjm.geom('cylinder').id
    winner = min((gid for gid in (flat, body) if hits[gid]), key=distances.__getitem__, default=-1)
    assert winner == (mjm.geom(visible).id if visible else -1)
    if hits.all():
        assert abs(distances[flat] - distances[body]) > .01
    image = raster.run(model, data)
    assert image.raster_geomid[pixel] == winner
    mesh = make_render_mesh(model)
    primitive = np.flatnonzero(np.concatenate((mesh.tri_geom, mesh.plane_geom)) == flat)[0]
    coef, mask = _raster_setup.coefficients(_raster_setup.transform(model, data))
    tiles, rays = pixels(model)
    tile, lane = np.argwhere(tiles.indices == row * mjm.cam_resolution[cam, 0] + col)[0]
    inputs = (rays[cam, tile, lane], data.cam_xpos[env, cam], data.cam_xmat[env, cam].ravel(),
              data.geom_xpos[env, body], data.geom_xmat[env, body].ravel(), coef[env, cam, primitive],
              flat if mask[env, cam, primitive] else -1)
    expected = (winner, distances[winner] if winner >= 0 else -1., image.raster_depth[pixel])
    return model, body, inputs, expected


@pytest.fixture(scope='module')
def samples():
    return [sample(case) for case in CASES]


@pytest.fixture(scope='module', params=[pytest.param('nki', marks=pytest.mark.simulator),
                                        pytest.param('trn2', marks=pytest.mark.compiled)])
def results(request, samples, tmp_path_factory):
    from neuron_sim.render.core import raster_cylinder_depth as kernel
    from tests.support import kernel_contract_checks as _testing

    runs = []
    for index, (model, body, inputs, _) in enumerate(samples):
        for count in (129, 7, 1) if index == 0 else (7,):
            built = kernel.build(model, (count + 127) // 128, cylinder_id=body)
            args = [np.broadcast_to(np.asarray(value, dtype).reshape(shape[2:]), shape).copy()
                    for value, shape, dtype in zip(inputs, built.shapes, built.dtypes, strict=True)]
            folder = tmp_path_factory.mktemp(request.param)
            if request.param == 'nki':
                with _testing.simulator_only():
                    geomid, depth = execute(built, args, False, folder)
            else:
                geomid, depth = execute(built, args, True, folder)
            runs.append((index, geomid.reshape(-1)[:count], depth.reshape(-1)[:count]))
    return runs


@pytest.mark.parametrize('case', range(len(CASES)), ids=['cap-first', 'plane-first', 'cylinder-miss', 'side-first',
                                                         'both-miss', 'small-plane', 'tilted-plane'])
def test_depth(results, samples, case):
    from tests.support import kernel_contract_checks as _testing

    winner, c_depth, reference_depth = samples[case][3]
    runs = [(geomid, depth) for index, geomid, depth in results if index == case]
    assert runs
    for geomid, depth in runs:
        assert geomid.dtype == np.int32 and depth.dtype == np.float32
        np.testing.assert_array_equal(geomid, winner)
        if winner < 0:
            np.testing.assert_array_equal(depth, -1.)
            continue
        for expected in (c_depth, reference_depth):
            _testing.assert_kernel_fields('raster', 'ray', {'raster_depth': depth},
                                          {'raster_depth': np.full_like(depth, expected)})
