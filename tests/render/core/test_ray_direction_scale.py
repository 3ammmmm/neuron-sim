"""Positive direction scales preserve world hits, not ray parameters."""

import mujoco as mj
import numpy as np
import pytest

from neuron_sim.runtime import loader
from tests.support import fixtures as testing
from neuron_sim.render.core.ray import reference as numpy_ref
from tests.render.core import test_ray_family_reduction as mixed

XML = """<mujoco>
  <asset>
    <hfield name="slope" size="2 2 1 .25" nrow="2" ncol="2"/>
    <mesh name="roof" vertex="-1 -1 0  1 -1 0  0 1 0  0 0 -1"/>
  </asset>
  <worldbody>
    <geom type="hfield" hfield="slope" group="0"/>
    <body><joint type="slide" axis="0 0 1"/><geom type="mesh" mesh="roof" group="1"/></body>
    <body pos="-.125 .125 0"><joint type="slide" axis="0 0 1"/>
      <geom type="sphere" size=".5" group="2"/></body>
  </worldbody>
</mujoco>"""
TERRAIN, MESH, SPHERE = range(3)
POSES = ((1.125, 2.25), (2.25, .75), (-1.125, -2.25),
         (-1., -.5), (-1., -.5 + 2**-20), (-1., -.5 + 2**-28))
SCALES = (1., .25, 2., 8.)


def _scene(nenv, count, dtype):
    mjm = mj.MjModel.from_xml_string(XML)
    mjm.hfield_data[1] = 1
    model = loader.put_model(mjm).cast(dtype)
    sources = []
    for env in range(nenv):
        source = mj.MjData(mjm)
        source.qpos[:] = POSES[env % len(POSES)]
        mj.mj_kinematics(mjm, source)
        sources.append(source)
    data = loader.put_data(mjm, sources, model, dtype)
    points = np.tile(np.array([
        [-.125, .125, 4], [3, .25, 4], [0, 0, 0], [-.25, .25, 5],
        [1.5, .125, 4], [-.125, .125, 2.8125], [-.125, .125, 16], [-.125, .125, 4],
        [-.125, .125, 1.5],
    ][:count], dtype), (nenv, 1, 1))
    points[:, 2] = data.geom_xpos[:, SPHERE]
    points[:, 0, 2] += np.arange(nenv) / 256
    vectors = np.zeros_like(points)
    vectors[..., 2] = -1
    vectors[:, 2] = (1, .75, 0)
    vectors[:, 3] = (1/32, -1/64, -1.25)
    vectors[:, 7:, 2] = 1
    scale, probe = np.indices((len(SCALES), count))
    slots = ((scale - probe) % len(SCALES)) * count + probe
    factors = np.asarray(SCALES, dtype)[(scale + probe) % len(SCALES)]
    return mjm, model, data.replace(ray_pnt=np.tile(points, (1, len(SCALES), 1)),
                                    ray_vec=(vectors[:, None] * factors[..., None]).reshape(nenv, -1, 3)), slots


def _close(actual, expected):
    testing.assert_fields({'ray_dist': actual}, {'ray_dist': expected}, 'ray', dtype=actual.dtype)


def _check_scale(data, slots, distance, reference):
    base = slots[0]
    depth = reference[0][:, base]
    hit = depth >= 0
    origin = data.ray_pnt[:, base][hit].astype(np.float64)
    direction = data.ray_vec[:, base][hit].astype(np.float64)
    world = origin + depth[hit, None] * direction
    for factor, lanes in zip(SCALES, slots, strict=True):
        values = distance[:, lanes]
        np.testing.assert_array_equal(values >= 0, hit)
        _close(values[hit] * factor, depth[hit])
        position = data.ray_pnt[:, lanes][hit] + values[hit, None] * data.ray_vec[:, lanes][hit]
        _close(position, world)


def _run(backend, folder, nenv, count, groups=None):
    from tests.support import kernel_contract_checks as _testing
    from neuron_sim.render.core.ray import kernel as ray

    results = {}
    for dtype in (np.float64, np.float32):
        mjm, model, data, slots = _scene(nenv, count, dtype)
        reference = mixed._reference(mjm, data, groups)
        cpu = numpy_ref.ray(model, data, data.ray_pnt, data.ray_vec, geomgroup=groups)
        mixed._check(cpu, reference, dtype)
        _check_scale(data, slots, cpu[0], reference)
        actual = cpu
        if dtype == np.float32:
            kernel = ray.build(model, G=min(nenv, 32), nenv=nenv, nray=slots.size, geomgroup=groups)
            actual = mixed._execute(kernel, data, backend, folder)
            mixed._check(actual, reference, dtype)
            _check_scale(data, slots, actual[0], reference)
            _testing.assert_kernel_fields('ray', '*', {'ray_dist': actual[0]}, {'ray_dist': cpu[0]})
        results[dtype] = data, slots, actual, reference
    return results


@pytest.fixture(scope='module', params=[pytest.param('nki', marks=pytest.mark.simulator),
                                        pytest.param('trn2', marks=pytest.mark.compiled)])
def backend(request):
    return request.param


@pytest.fixture(scope='module')
def scene(backend, tmp_path_factory):
    return _run(backend, tmp_path_factory.mktemp(backend), len(POSES), 9)


@pytest.mark.parametrize('env,winner', [(0, SPHERE), (1, MESH), (2, TERRAIN)])
def test_three_candidates(scene, env, winner):
    for _, slots, (_, chosen), (_, _, candidates) in scene.values():
        for probe in (0, 3, 6):
            lanes = slots[:, probe]
            assert np.all(candidates[env, lanes] > 0)
            np.testing.assert_array_equal(chosen[env, lanes], winner)


@pytest.mark.parametrize('probe,travel', [(2, .4), (5, .0625), (6, 13.25)])
def test_sphere_exit_near_far(scene, probe, travel):
    for _, slots, (distance, chosen), _ in scene.values():
        lanes = slots[:, probe]
        np.testing.assert_array_equal(chosen[0, lanes], SPHERE)
        _close(distance[0, lanes], travel / np.asarray(SCALES))


@pytest.mark.parametrize('probe', [1, 7])
def test_miss_guards(scene, probe):
    for _, slots, (distance, chosen), _ in scene.values():
        np.testing.assert_array_equal(distance[:, slots[:, probe]], -1)
        np.testing.assert_array_equal(chosen[:, slots[:, probe]], -1)


def test_pose_dependent_mask(scene):
    for _, slots, (_, chosen), (_, _, candidates) in scene.values():
        for lane in slots[:, 8]:
            np.testing.assert_array_equal(chosen[:, lane], [SPHERE, MESH, -1, -1, -1, -1])
            np.testing.assert_array_equal((candidates[:, lane] >= 0).sum(axis=1), [1, 1, 0, 0, 0, 0])


def test_slope(scene):
    for _, slots, (distance, chosen), _ in scene.values():
        lanes = slots[:, 4]
        np.testing.assert_array_equal(chosen[:, lanes], TERRAIN)
        _close(distance[0, lanes], (4 - (1.5 - .125) / 4) / np.asarray(SCALES))


@pytest.mark.parametrize('env', [3, 4, 5])
def test_tie_identity(scene, env):
    for dtype, (_, slots, (distance, chosen), reference) in scene.items():
        lanes = slots[:, 0]
        ids = reference[1][env, lanes]
        expected = TERRAIN if env == 3 or (env == 5 and dtype == np.float32) else SPHERE
        np.testing.assert_array_equal(ids, expected)
        alternate = chosen.copy()
        alternate[env, lanes] = np.where(ids == SPHERE, TERRAIN, SPHERE)
        if dtype == np.float32:
            mixed._check((distance, alternate), reference, dtype)
        else:
            with pytest.raises(AssertionError, match='C identity'):
                mixed._check((distance, alternate), reference, dtype)


@pytest.mark.parametrize('nenv,count,groups,winner', [
    (1, 6, (1, 1, 0, 0, 0, 0), MESH), (129, 4, (0, 0, 1, 0, 0, 0), SPHERE),
])
def test_masked_winner(backend, tmp_path, nenv, count, groups, winner):
    for _, slots, (_, chosen), (_, _, candidates) in _run(backend, tmp_path, nenv, count, groups).values():
        np.testing.assert_array_equal(candidates[..., np.logical_not(groups[:3])], -1)
        np.testing.assert_array_equal(chosen[0, slots[:, 0]], winner)
        np.testing.assert_array_equal(chosen[-1, slots[:, 2]], -1 if winner == MESH else SPHERE)


@pytest.mark.parametrize('fault', ['normalize', 'unscaled', 'farther'])
def test_reject_bad_conversion(scene, fault):
    data, slots, (distance, chosen), reference = scene[np.float32]
    wrong, ids = distance.copy(), chosen.copy()
    if fault == 'farther':
        ids[0, slots[-1, 0]] = MESH
        with pytest.raises(AssertionError, match='not nearest'):
            mixed._check((wrong, ids), reference, np.float32)
    else:
        lane = slots[-1, 3]
        wrong[0, lane] = (distance[0, lane] * np.linalg.norm(data.ray_vec[0, lane])
                          if fault == 'normalize' else distance[0, slots[0, 3]])
        with pytest.raises(AssertionError, match='ray_dist'):
            _check_scale(data, slots, wrong, reference)
