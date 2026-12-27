"""Nearest planar primitive per pixel of one retained tile, against the raster reference image.

A camera sees a floor plane and two posed boxes, whose faces are render-mesh triangles. Each lane holds one screen
tile of that camera with every front-facing primitive in its bucket. With the full bucket the winner of each pixel
is the raster reference's geom and depth. Shorter and reordered buckets follow the rule the full bucket was checked
against: the largest positive inverse depth among the first ``length`` slots whose three edges are non-negative,
with the lower primitive ID on a tie.
"""

import numpy as np
import pytest

from neuron_sim.render.core.raster import reference as raster
from neuron_sim.render.core.raster.static import pixels
from neuron_sim.render.core.raster_setup import reference as _raster_setup
from neuron_sim.render.core.render_mesh import make_render_mesh
from neuron_sim.runtime.layout_render import BIN_CAPACITY
from tests.render.core import test_raster as witness
from tests.render.core.test_raster_setup import execute

WORLD = (witness.OCCLUSION_CAMERA + witness.PLANE
         + '<geom name="near" type="box" size=".6 .4 .3" pos=".7 .4 -3" euler="10 25 40"/>'
         + '<geom name="far" type="box" size="1 .8 .5" pos="-.9 -.6 -4.2" euler="-30 15 5"/>')


def rule(coef, ids, length, xy):
    """Winner per pixel by the documented rule: (hit, depth, primitive ID) as the kernel writes them."""
    ray = np.concatenate((xy.astype(np.float64), -np.ones((len(xy), 1))), axis=1)
    best, winner = np.zeros(len(xy)), np.full(len(xy), -1)
    for slot in range(length):
        rows = coef[slot].astype(np.float64).reshape(4, 3)
        values = ray @ rows.T
        inverse = values[:, 3]
        valid = (values[:, :3] >= 0).all(axis=1) & (inverse > 0)
        choose = valid & ((inverse > best) | ((inverse == best) & (ids[slot] < winner)))
        best[choose], winner[choose] = inverse[choose], ids[slot]
    hit = winner >= 0
    depth = np.where(hit, 1 / np.where(hit, best, 1), -1.)
    return hit.astype(np.int32), depth, winner.astype(np.int32)


@pytest.fixture(scope='module')
def scene():
    mjm, _, model, data = witness.scene(WORLD, np.float32)
    mesh = make_render_mesh(model)
    owner = np.concatenate((mesh.tri_geom, mesh.plane_geom))
    coef, mask = _raster_setup.coefficients(_raster_setup.transform(model, data))
    coef = coef[0, 0].reshape(len(owner), 12)
    front = np.flatnonzero(mask[0, 0])
    assert 0 < len(front) <= BIN_CAPACITY and {int(owner[index]) for index in front} == set(range(model.ngeom))
    tiles, rays = pixels(model)
    image = raster.run(model, data)
    width = mjm.cam_resolution[0, 0]
    return model, owner, coef, front, tiles.indices, rays[0], image, width


def lanes(scene):
    """(bucket IDs, length, tile) of each case: the full bucket in two orders, two prefixes and an empty one."""
    _, _, _, front, indices, _, _, _ = scene
    rng = np.random.default_rng(31)
    shuffled = rng.permutation(front)
    cases = []
    for tile in range(len(indices)):
        cases += [(front, len(front), tile), (shuffled, len(front), tile), (shuffled, len(front) // 2, tile),
                  (front[::-1], 3, tile), (front, 0, tile)]
    return cases


@pytest.fixture(scope='module', params=[pytest.param('nki', marks=pytest.mark.simulator),
                                        pytest.param('trn2', marks=pytest.mark.compiled)])
def results(request, scene, tmp_path_factory):
    from neuron_sim.render.core import raster_planar_tile_depth as kernel
    from tests.support import kernel_contract_checks as _testing

    model, _, coef, _, _, rays, _, _ = scene
    cases = lanes(scene)
    runs = []
    for count in (129, 7, 1):
        built = kernel.build(model, (count + 127) // 128)
        rows = []
        for ids, length, tile in (cases[index % len(cases)] for index in range(count)):
            bucket = np.zeros((BIN_CAPACITY, 1), np.int32)
            weights = np.zeros((BIN_CAPACITY, 12), np.float32)
            bucket[:len(ids), 0], weights[:len(ids)] = ids, coef[ids]
            rows.append((bucket, weights, np.array([[length]], np.int32), rays[tile, :, :2]))
        args = []
        for index, (shape, dtype) in enumerate(zip(built.shapes, built.dtypes, strict=True)):
            values = np.asarray([row[index] for row in rows], dtype=dtype)
            packed = np.broadcast_to(values[0], (shape[0] * shape[1], *shape[2:])).copy()
            packed[:count] = values
            args.append(packed.reshape(shape))
        folder = tmp_path_factory.mktemp(request.param)
        if request.param == 'nki':
            with _testing.simulator_only():
                outputs = execute(built, args, False, folder)
        else:
            outputs = execute(built, args, True, folder)
        runs.append([field.reshape(-1, field.shape[-2])[:count] for field in outputs])
    return runs


def test_rule_matches_reference_image(scene):
    """The rule, on the full bucket in either order, gives the raster reference's geom and depth at every pixel."""
    _, owner, coef, front, indices, rays, image, width = scene
    for ids in (front, front[::-1]):
        for tile, pixel in enumerate(indices):
            hit, depth, winner = rule(coef[ids], ids, len(ids), rays[tile, :, :2])
            row, col = divmod(pixel, width)
            expected = image.raster_geomid[0, 0, row, col]
            np.testing.assert_array_equal(np.where(hit == 1, owner[winner], -1), expected)
            witness.check(depth[hit == 1].astype(np.float32), image.raster_depth[0, 0, row, col][hit == 1], np.float32)


@pytest.mark.parametrize('count', [0, 1, 2])
def test_tile(results, scene, count):
    from tests.support import kernel_contract_checks as _testing

    _, owner, coef, _, indices, rays, image, width = scene
    hit, depth, primitive = results[count]
    cases = lanes(scene)
    for lane in range(len(hit)):
        ids, length, tile = cases[lane % len(cases)]
        want_hit, want_depth, want_id = rule(coef[ids], ids, length, rays[tile, :, :2])
        np.testing.assert_array_equal(hit[lane], want_hit)
        np.testing.assert_array_equal(primitive[lane], want_id)
        np.testing.assert_array_equal(depth[lane][want_hit == 0], -1.)
        _testing.assert_kernel_fields('raster', 'ray', {'raster_depth': depth[lane]},
                                      {'raster_depth': want_depth.astype(np.float32)})
        if length == len(ids) == len(set(ids)) and length:
            row, col = divmod(indices[tile], width)
            np.testing.assert_array_equal(np.where(hit[lane] == 1, owner[primitive[lane]], -1),
                                          image.raster_geomid[0, 0, row, col])
