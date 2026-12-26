"""Check mixed ray reductions against isolated and combined MuJoCo queries."""

from pathlib import Path

import mujoco as mj
import numpy as np
import pytest

from neuron_sim.runtime import loader
from tests.support import fixtures as testing
from neuron_sim.render.core.ray import reference as numpy_ref
from tests.support import compiled

XML = """<mujoco>
  <asset>
    <hfield name="ramp" size="2 2 1 .25" nrow="2" ncol="2"/>
    <mesh name="cap" vertex="-1 -1 0  1 -1 0  0 1 0  0 0 -1"/>
  </asset>
  <worldbody>
    <geom type="hfield" hfield="ramp" group="0"/>
    <body><joint type="slide" axis="0 0 1"/><geom type="mesh" mesh="cap" group="1"/></body>
    <body><joint type="slide" axis="0 0 1"/><geom type="box" size=".75 .75 .5" group="2"/></body>
  </worldbody>
</mujoco>"""
TERRAIN, MESH, BOX = range(3)
POSES = ((1.123456789, 2.25), (2.234567891, .75), (-1.125, -2.25),
         (-1., -.5), (-1., -.5 + 2**-20), (-1., -.5 + 2**-28))


def _scene(nenv, dtype):
    mjm = mj.MjModel.from_xml_string(XML)
    mjm.hfield_data[1] = 1
    np.testing.assert_array_equal(mjm.geom_group, np.arange(3))
    model = loader.put_model(mjm).cast(dtype)
    sources = []
    for env in range(nenv):
        source = mj.MjData(mjm)
        source.qpos[:] = POSES[env % len(POSES)]
        mj.mj_kinematics(mjm, source)
        sources.append(source)
    data = loader.put_data(mjm, sources, model, dtype)
    points = np.tile(np.array([
        [-.25, .125, 4], [3, .2, 4], [0, 0, 0], [1.5, .125, 4], [.625, .5, 4],
        [-.123456789, .112345678, 5.123456789], [-.25, .125, 4], [.1875, .0625, -4],
    ], dtype), (nenv, 1, 1))
    points[:, 2] = data.geom_xpos[:, BOX]
    points[:, 5, 2] += np.arange(nenv) / 256
    vectors = np.zeros_like(points)
    vectors[..., 2] = -1
    vectors[:, 2] = (1, 0, 0)
    vectors[:, 5] = (.013456789, -.021234567, -1.23456789)
    vectors[:, 6:, 2] = 1
    return mjm, model, data.replace(ray_pnt=points, ray_vec=vectors)


def _reference(mjm, data, groups):
    source = mj.MjData(mjm)
    masks = np.eye(6, dtype=np.uint8)
    enabled = None if groups is None else np.asarray(groups, np.uint8)
    selected = np.empty(1, np.int32)
    depth = np.empty(data.ray_pnt.shape[:2])
    ids = np.empty(depth.shape, np.int32)
    candidates = np.full((*depth.shape, mjm.ngeom), -1.)
    for env in range(data.nenv):
        source.geom_xpos[:] = data.geom_xpos[env]
        source.geom_xmat[:] = data.geom_xmat[env].reshape(-1, 9)
        for lane in range(depth.shape[1]):
            point = data.ray_pnt[env, lane].astype(np.float64)
            vector = data.ray_vec[env, lane].astype(np.float64)
            for geom, group in enumerate(mjm.geom_group):
                if enabled is not None and not enabled[group]:
                    continue
                value = mj.mj_ray(mjm, source, point, vector, masks[group], True, -1, selected)
                assert selected[0] == (geom if value >= 0 else -1)
                candidates[env, lane, geom] = value
            depth[env, lane] = mj.mj_ray(mjm, source, point, vector, enabled, True, -1, selected)
            ids[env, lane] = selected[0]
    valid = np.where(candidates >= 0, candidates, np.inf)
    nearest = valid.min(axis=-1)
    np.testing.assert_array_equal(depth, np.where(np.isfinite(nearest), nearest, -1))
    np.testing.assert_array_equal(ids, np.where(depth >= 0, valid.argmin(axis=-1), -1))
    return depth, ids, candidates


def _check(result, reference, dtype):
    distance, chosen = result
    depth, ids, candidates = reference
    assert chosen.shape == distance.shape == depth.shape
    assert chosen.dtype == np.int32
    hit = depth >= 0
    np.testing.assert_array_equal(distance >= 0, hit, err_msg='hit mask')
    np.testing.assert_array_equal(distance[~hit], -1)
    np.testing.assert_array_equal(chosen[~hit], -1)
    testing.assert_fields({'ray_dist': distance}, {'ray_dist': depth}, 'ray', dtype=dtype)
    if dtype == np.float64:
        np.testing.assert_array_equal(chosen, ids, err_msg='C identity')
    else:
        assert np.all((chosen[hit] >= 0) & (chosen[hit] < candidates.shape[-1]))
        selected = candidates[hit, chosen[hit]]
        band = 16 * np.finfo(dtype).eps * np.maximum(selected, depth[hit])
        assert np.all((selected >= 0) & (abs(selected - depth[hit]) <= band)), 'not nearest'


def _execute(kernel, data, backend, folder):
    from tests.support import kernel_contract_checks as _testing

    if backend == 'nki':
        with _testing.simulator_only():
            result = kernel.simulate(data)
        return result.ray_dist, result.ray_geomid
    assert backend == 'trn2'
    compiler = compiled.fresh()
    width = data.ray_pnt.shape[1]
    assert 0 < width <= 128
    chunks = ([], [])
    for batch, ports in enumerate(kernel.batches(data)):
        neff, outputs = compiler.compile_trn2(kernel.function, *ports, simulate_compiled=True,
                                              artifacts_dir=str(folder / str(batch)))
        assert Path(neff).stat().st_size > 0
        for parts, tile in zip(chunks, outputs, strict=True):
            assert tile.shape == (128, kernel.G, 1, 1)
            parts.append(tile[:width, :, 0, 0].T)
    return tuple(np.concatenate(parts)[:data.nenv] for parts in chunks)


@pytest.fixture(scope='module', params=[pytest.param('nki', marks=pytest.mark.simulator),
                                        pytest.param('trn2', marks=pytest.mark.compiled)])
def backend(request):
    return request.param


def _run_precision(backend, folder, nenv, groups, dtype):
    from tests.support import kernel_contract_checks as _testing
    from neuron_sim.render.core.ray import kernel as ray

    mjm, model, data = _scene(nenv, dtype)
    reference = _reference(mjm, data, groups)
    if groups is None:
        state = numpy_ref.run(model, data)
        cpu = state.ray_dist, state.ray_geomid
    else:
        cpu = numpy_ref.ray(model, data, data.ray_pnt, data.ray_vec, geomgroup=groups)
    _check(cpu, reference, dtype)
    if dtype == np.float64:
        return cpu, reference
    kernel = ray.build(model, G=min(nenv, 32), nenv=nenv, nray=data.ray_pnt.shape[1], geomgroup=groups)
    actual = _execute(kernel, data, backend, folder)
    _check(actual, reference, np.float32)
    _testing.assert_kernel_fields('ray', '*', {'ray_dist': actual[0]}, {'ray_dist': cpu[0]})
    return actual, reference


def _run(backend, folder, nenv, groups=None):
    return {dtype: _run_precision(backend, folder, nenv, groups, dtype) for dtype in (np.float64, np.float32)}


@pytest.fixture(scope='module')
def mixed(backend, tmp_path_factory):
    return _run(backend, tmp_path_factory.mktemp(backend), len(POSES))


@pytest.mark.parametrize('env,winner', [(0, BOX), (1, MESH), (2, TERRAIN)])
def test_pose_switch(mixed, env, winner):
    for (_, chosen), (_, _, candidates) in mixed.values():
        depths = candidates[env, 0]
        assert np.all(depths > 0) and np.count_nonzero(depths == depths.min()) == 1
        assert chosen[env, 0] == winner == depths.argmin()


@pytest.mark.parametrize('lane,count', [(1, 0), (3, 1), (4, 2), (5, 3), (6, 0), (7, 3)])
def test_candidate_count(mixed, lane, count):
    for (_, chosen), (_, _, candidates) in mixed.values():
        np.testing.assert_array_equal((candidates[:, lane] >= 0).sum(axis=1), count)
        if count == 1:
            np.testing.assert_array_equal(chosen[:, lane], TERRAIN)


def test_rounded_pose_changes_c_winner(mixed):
    _, (depth64, ids64, _) = mixed[np.float64]
    _, (depth32, ids32, candidates) = mixed[np.float32]
    assert ids64[5, 0] == BOX and ids32[5, 0] == TERRAIN
    assert depth32[5, 0] - depth64[5, 0] == 2**-28
    assert candidates[5, 0, BOX] == candidates[5, 0, TERRAIN]


def test_inside_box(mixed):
    for (distance, chosen), (_, _, candidates) in mixed.values():
        np.testing.assert_array_equal(candidates[:, 2, BOX], .75)
        assert chosen[0, 2] == BOX and distance[0, 2] > 0


@pytest.mark.parametrize('env', [3, 4])
def test_cross_family_tie(mixed, env):
    for dtype, ((distance, chosen), reference) in mixed.items():
        _, ids, candidates = reference
        gap = candidates[env, 0, TERRAIN] - candidates[env, 0, BOX]
        assert gap == (0 if env == 3 else 2**-20)
        alternate = chosen.copy()
        alternate[env, 0] = BOX if ids[env, 0] == TERRAIN else TERRAIN
        if dtype == np.float32:
            _check((distance, alternate), reference, dtype)
        else:
            with pytest.raises(AssertionError, match='C identity'):
                _check((distance, alternate), reference, dtype)


@pytest.mark.parametrize('nenv,groups,winner', [(1, (1, 1, 0, 0, 0, 0), MESH), (129, (0, 0, 1, 0, 0, 0), BOX)])
def test_group_filter(backend, tmp_path, nenv, groups, winner):
    for (_, chosen), (_, _, candidates) in _run(backend, tmp_path, nenv, groups).values():
        np.testing.assert_array_equal(chosen[:, 0], winner)
        np.testing.assert_array_equal(candidates[..., np.array(groups[:3]) == 0], -1)
        assert chosen[0, 2 if winner == MESH else 3] == -1


@pytest.mark.parametrize('omit', [BOX, MESH, TERRAIN])
def test_reject_missing_family(mixed, omit):
    (distance, chosen), reference = mixed[np.float32]
    candidates = reference[2][:3, 0].copy()
    candidates[:, omit] = np.inf
    wrong, ids = distance.copy(), chosen.copy()
    wrong[:3, 0], ids[:3, 0] = candidates.min(axis=1), candidates.argmin(axis=1)
    with pytest.raises(AssertionError, match='ray_dist'):
        _check((wrong, ids), reference, np.float32)


def test_reject_unmasked_minimum(mixed):
    (distance, chosen), reference = mixed[np.float32]
    wrong, ids = distance.copy(), chosen.copy()
    wrong[:, 4] = reference[2][:, 4].min(axis=1)
    ids[:, 4] = -1
    with pytest.raises(AssertionError, match='hit mask'):
        _check((wrong, ids), reference, np.float32)


@pytest.mark.parametrize('field', ['distance', 'identity'])
def test_reject_split_pair(mixed, field):
    (distance, chosen), reference = mixed[np.float32]
    wrong, ids = distance.copy(), chosen.copy()
    if field == 'identity':
        ids[0, 0] = MESH
    else:
        wrong[0, 0] = reference[2][0, 0, MESH]
    with pytest.raises(AssertionError, match='not nearest' if field == 'identity' else 'ray_dist'):
        _check((wrong, ids), reference, np.float32)
