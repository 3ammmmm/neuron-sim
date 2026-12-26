"""Strict nearest surfaces, using C candidates before any output rounding.
"""

import mujoco as mj
import numpy as np
import pytest

from neuron_sim.render.core.ray import reference as ray
from neuron_sim.runtime import loader
from tests.render.core import test_ray_direction_scale as gate
from tests.render.core import test_ray_family_reduction as mixed
from tests.support import fixtures as testing

XML = """<mujoco>
  <asset><hfield name="s" size="2 2 1 .25" nrow="2" ncol="2"/></asset>
  <worldbody>
    <geom type="hfield" hfield="s"/>
    <geom type="sphere" pos="-.125 .125 -.49999904632568359375" size=".5" group="1"/>
  </worldbody>
</mujoco>"""
SCALES = (*gate.SCALES, 1.5)
SWEEP = np.r_[np.arange(2, 24) / 8, 4., 8.]
HEIGHTS = (1., 4., 16., 32.)
OFFSETS = np.r_[2.**-20 + np.arange(-34, 35) * 2.**-21, -2.**-28, 2.**-28, np.arange(-8, 9) * 2.**-25]
CASES = ('minimal', 'probes', 'scan')


def scene(case, dtype):
    if case == 'probes':
        mjm, model, data, slots = gate._scene(len(gate.POSES), 9, dtype)
        points = np.tile(data.ray_pnt[:, slots[0]], (1, len(SCALES), 1))
        vectors = np.concatenate([data.ray_vec[:, slots[0]] * scale for scale in SCALES], axis=1)
        return mjm, model, data.replace(ray_pnt=points, ray_vec=vectors)
    mjm = mj.MjModel.from_xml_string(XML)
    mjm.hfield_data[1] = 1
    source = mj.MjData(mjm)
    mj.mj_forward(mjm, source)
    model = loader.put_model(mjm).cast(dtype)
    if case == 'minimal':
        data = loader.put_data(mjm, [source], model, dtype)
        return mjm, model, data.replace(ray_pnt=np.array([[[-.125, .125, 16]]], dtype),
                                        ray_vec=np.array([[[0, 0, -2]]], dtype))
    assert case == 'scan'
    nenv = len(OFFSETS) + 64
    data = loader.put_data(mjm, [source] * nenv, model, dtype)
    matrices = np.tile(np.eye(3), (nenv, 1, 1))
    quats = np.random.default_rng(2773).normal(size=(nenv - len(OFFSETS), 4))
    quats /= np.linalg.norm(quats, axis=1, keepdims=True)
    for matrix, quat in zip(matrices[len(OFFSETS):], quats, strict=True):
        mj.mju_quat2Mat(matrix.ravel(), quat)
    positions = np.tile(source.geom_xpos, (nenv, 1, 1))
    positions[:len(OFFSETS), 1, 2] = -.5 + OFFSETS
    positions[len(OFFSETS):, 1, 2] = -.5 + np.resize([-1., 1.], len(quats)) * 2.**-20
    points = np.tile([-.125, .125, 0.], (len(SWEEP) * len(HEIGHTS), 1))
    points[:, 2] = np.repeat(HEIGHTS, len(SWEEP))
    vectors = np.zeros_like(points)
    vectors[:, 2] = -np.tile(SWEEP, len(HEIGHTS))
    transpose = matrices.transpose(0, 2, 1)
    return mjm, model, data.replace(geom_xpos=(positions @ transpose).astype(dtype),
                                    geom_xmat=(matrices[:, None] @ data.geom_xmat).astype(dtype),
                                    ray_pnt=(points @ transpose).astype(dtype),
                                    ray_vec=(vectors @ transpose).astype(dtype))


def check(data, result, reference):
    distance, chosen = result
    depth, ids, candidates = reference
    hit = depth >= 0
    assert chosen.dtype == np.int32 and chosen.shape == depth.shape
    np.testing.assert_array_equal(distance >= 0, hit)
    np.testing.assert_array_equal(distance[~hit], -1)
    np.testing.assert_array_equal(chosen[~hit], -1)
    if data.dtype == np.float64:
        np.testing.assert_array_equal(chosen, ids)
    else:
        assert np.all((chosen[hit] >= 0) & (chosen[hit] < candidates.shape[-1]))
        np.testing.assert_array_equal(candidates[hit, chosen[hit]], depth[hit], err_msg='strict nearest')
    origin = data.ray_pnt[hit].astype(np.float64)
    direction = data.ray_vec[hit].astype(np.float64)
    world = origin + distance[hit, None] * direction
    expected = origin + depth[hit, None] * direction
    for actual, target in ((distance, depth), (world.astype(data.dtype), expected)):
        testing.assert_fields({'ray_dist': actual}, {'ray_dist': target}, 'ray', dtype=data.dtype)


def evaluate(case, dtype):
    mjm, model, data = scene(case, dtype)
    reference = mixed._reference(mjm, data, None)
    output = ray.run(model, data)
    check(data, (output.ray_dist, output.ray_geomid), reference)
    if case == 'probes':
        check_scales(data, output.ray_dist, reference)
    return model, data, reference, output.ray_dist


def check_scales(data, distance, reference):
    base = reference[0][:, :9]
    hit = base >= 0
    expected = data.ray_pnt[:, :9][hit] + base[hit, None] * data.ray_vec[:, :9][hit]
    for index, scale in enumerate(SCALES):
        lanes = slice(9 * index, 9 * (index + 1))
        values = distance[:, lanes][hit]
        gate._close(values * scale, base[hit])
        gate._close(data.ray_pnt[:, lanes][hit] + values[:, None] * data.ray_vec[:, lanes][hit], expected)


@pytest.fixture(scope='module', params=[np.float32, np.float64])
def results(request):
    return {case: evaluate(case, request.param) for case in CASES}


def test_minimal(results):
    _, _, (depth, ids, _), _ = results['minimal']
    assert (depth.item(), ids.item()) == (7.999999523162842, 1)


@pytest.mark.parametrize('index', range(len(SCALES)))
def test_probes(results, index):
    _, data, (depth, ids, candidates), _ = results['probes']
    lane = 9 * index
    assert candidates[3, lane, 2] == depth[3, lane] == candidates[3, lane, 0]
    assert ids[4, lane + 6] == 2
    if data.dtype == np.float32 and SCALES[index] == 2:
        np.testing.assert_array_equal(candidates[4, lane + 6], [8, 8.500000003021631, 7.999999523162842])


@pytest.mark.parametrize('index', range(len(HEIGHTS)))
def test_crossings(results, index):
    _, data, (_, _, candidates), _ = results['scan']
    block = candidates[:len(OFFSETS), index * len(SWEEP):(index + 1) * len(SWEEP)]
    rounded = (-.5 + OFFSETS).astype(data.dtype) + .5
    np.testing.assert_array_equal(np.sign(block[..., 0] - block[..., 1]),
                                  np.broadcast_to(np.sign(rounded[:, None]), block.shape[:2]))


def test_reject_farther_even_when_output_rounds_equal():
    _, data, reference, dist = evaluate('scan', np.float32)
    depth, ids, candidates = reference
    wrong = ids.copy()
    lane = 3 * len(SWEEP)
    env = int(np.flatnonzero(OFFSETS == 2.**-20)[0])
    assert candidates[env, lane, 0] > depth[env, lane]
    assert np.float32(candidates[env, lane, 0]) == np.float32(depth[env, lane])
    wrong[env, lane] = 0
    with pytest.raises(AssertionError, match='strict nearest'):
        check(data, (dist, wrong), reference)
