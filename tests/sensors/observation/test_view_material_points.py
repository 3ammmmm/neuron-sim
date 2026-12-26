"""Check rigid point transport against body-origin derivatives and MuJoCo sites.

Check runtime point requests against the reference on both instruction paths.
"""

import subprocess
from importlib.util import find_spec
from pathlib import Path

import mujoco
import numpy as np
import pytest
from numpy.testing import assert_array_equal

from neuron_sim.runtime import loader
from neuron_sim.sensors.observation.view_material_points.reference import view_material_points
from neuron_sim.sensors.observation.view_material_points.reference import view_material_points as reference
from tests.support import compiled
from tests.support.chip_probe import resources


@pytest.fixture(params=[np.float64, np.float32])
def dtype(request):
    return request.param


@pytest.fixture(scope="module")
def mjm():
    return mujoco.MjModel.from_xml_string("""
    <mujoco><worldbody>
      <site pos="1 2 3"/>
      <body pos="1 -1 2"><freejoint/>
        <inertial mass="2" pos=".25 -.5 .125" diaginertia="1 1 1"/>
        <site pos=".25 .125 -.5"/><site pos="-.5 .25 .125"/>
        <body pos=".25 .5 -.25" euler="10 30 40"><site pos=".1 .2 .3"/></body>
      </body>
      <body pos="-1 3 2"><site pos=".5 .25 -.25"/></body>
    </worldbody></mujoco>""")


def _skew(vector):
    first, second, third = vector
    return np.array([[0, -third, second], [third, 0, -first], [-second, first, 0]])


@pytest.mark.parametrize("linear, angular, alpha", [
    ((2, -1, 3), (0, 0, 0), (0, 0, 0)),
    ((0, 0, 0), (0, 0, 2), (0, 0, 0)),
    ((0, 0, 0), (0, 0, 0), (-1, 3, 2)),
    ((2, -1, 3), (1, 2, -1), (-1, 3, 2)),
], ids=["translation", "rotation", "angular_acceleration", "combined"])
def test_origin_derivatives(mjm, dtype, linear, angular, alpha):
    model = loader.put_model(mjm).cast(dtype)
    data = loader.make_data(model, 1, dtype)
    origin = np.array([2, -3, 1])
    rotation = np.array([[0, -1, 0], [1, 0, 0], [0, 0, 1]])
    shift = np.array([.25, -.5, .125])
    spin = _skew(angular)
    second = _skew(alpha) + spin @ spin
    accel = np.array([1, -2, 3]) if any(linear) else np.zeros(3)
    data.xpos[0, 1] = origin
    data.xmat[0, 1] = rotation
    data.subtree_com[0, 1] = origin + shift
    com_velocity = linear + spin @ shift
    data.cvel[0, 1] = np.r_[angular, com_velocity]
    data.cacc[0, 1] = np.r_[alpha, accel + second @ shift - spin @ com_velocity]
    offsets = np.array([[1, 0, 2], [0, 0, 0], [-2, 1, 0], [1, 0, 2]], dtype=dtype)
    points = view_material_points(model, data, [[1, 1, 1, 1]], offsets[None])
    arms = offsets @ rotation.T
    np.testing.assert_array_equal(points.valid, [[True] * 4])
    for actual, expected in zip(points[:3], (origin + arms, linear + arms @ spin.T, accel + arms @ second.T),
                                strict=True):
        np.testing.assert_array_equal(actual, expected[None].astype(dtype), strict=True)


@pytest.mark.parametrize("nenv", [1, 7, 129])
def test_mixed_sites(mjm, dtype, nenv):
    model = loader.put_model(mjm).cast(dtype)
    rng = np.random.default_rng(24)
    sites = np.array([rng.permutation([0, 1, 2, 3, 4, 3]) for _ in range(nenv)])
    ids = mjm.site_bodyid[sites]
    mask = rng.random(ids.shape) > .2
    mask[0] = True
    expected = np.zeros((3, nenv, sites.shape[1], 3))
    sources = []
    for env, row in enumerate(sites):
        source = mujoco.MjData(mjm)
        source.qvel[:] = rng.uniform(-1, 1, mjm.nv)
        mujoco.mj_integratePos(mjm, source.qpos, source.qvel, .75)
        mujoco.mj_forward(mjm, source)
        source.qacc[:] = rng.uniform(-1, 1, mjm.nv)
        mujoco.mj_rnePostConstraint(mjm, source)
        sources.append(source)
        for slot, site in enumerate(row):
            if mask[env, slot]:
                expected[0, env, slot] = source.site_xpos[site]
                for field, query in enumerate((mujoco.mj_objectVelocity, mujoco.mj_objectAcceleration), 1):
                    result = np.empty(6)
                    query(mjm, source, mujoco.mjtObj.mjOBJ_SITE, site, result, 0)
                    expected[field, env, slot] = result[3:]
    data = loader.put_data(mjm, sources, model, dtype)
    data.cvel[:, [0, 3]] = 17
    offsets = mjm.site_pos[sites].astype(dtype)
    for array in (ids, offsets, mask, data.xpos, data.xmat, data.subtree_com, data.cvel, data.cacc):
        array.flags.writeable = False
    points = view_material_points(model, data, ids, offsets, mask)
    np.testing.assert_array_equal(points.valid, mask, strict=True)
    for actual, ref in zip(points[:3], expected, strict=True):
        assert actual.dtype == dtype
        np.testing.assert_array_equal(actual[~mask], 0)
        ratio = np.abs(actual - ref) / (16 * np.finfo(dtype).eps * (1 + np.abs(ref)))
        assert ratio.max() <= 1


@pytest.mark.parametrize("id_type", [np.int32, np.uint64])
def test_dynamic_validity(mjm, dtype, id_type):
    model = loader.put_model(mjm).cast(dtype)
    data = loader.make_data(model, 1, dtype)
    data.xpos[0, 1] = [1, 2, 3]
    ids = np.array([[1, model.nbody, np.iinfo(id_type).max, 1, -1 if id_type == np.int32 else 0]], dtype=id_type)
    offsets = np.full((1, 5, 3), np.nan, dtype=dtype)
    offsets[0, [0, 3]] = 0
    mask = np.array([[True, True, True, False, id_type == np.int32]])
    for selected in (0, 3):
        mask[0, [0, 3]] = [selected == 0, selected == 3]
        points = view_material_points(model, data, ids, offsets, mask)
        np.testing.assert_array_equal(points.valid, np.arange(5)[None] == selected)
        np.testing.assert_array_equal(points.position[0, selected], [1, 2, 3])
        for value in points[:3]:
            np.testing.assert_array_equal(value[~points.valid], 0)


@pytest.mark.parametrize("shape", [(0, 3), (7, 0)])
def test_empty(mjm, dtype, shape):
    model = loader.put_model(mjm).cast(dtype)
    data = loader.make_data(model, shape[0], dtype)
    points = view_material_points(model, data, np.empty(shape, int), np.empty((*shape, 3), dtype))
    assert points.valid.shape == shape
    for value in points[:3]:
        assert value.shape == (*shape, 3) and value.dtype == dtype


def test_reject_malformed_requests(mjm):
    model = loader.put_model(mjm)
    data = loader.make_data(model, 2)
    ids = np.ones((2, 3), int)
    offsets = np.zeros((2, 3, 3))
    with pytest.raises(TypeError, match="integers"):
        view_material_points(model, data, ids.astype(float), offsets)
    with pytest.raises(ValueError, match="nenv"):
        view_material_points(model, data, ids[:1], offsets[:1])
    with pytest.raises(ValueError, match="local_offsets"):
        view_material_points(model, data, ids, offsets[..., :2])
    with pytest.raises(ValueError, match="valid"):
        view_material_points(model, data, ids, offsets, np.ones(3, bool))


@pytest.fixture(scope='module')
def model():
    source = mujoco.MjModel.from_xml_string('''
    <mujoco><worldbody>
      <body><freejoint/><geom size=".2"/>
        <body pos="1 0 0"><geom size=".1"/></body>
        <body pos="0 1 0"><joint/><geom size=".1"/></body>
      </body>
      <body pos="0 0 1"><geom size=".1"/></body>
      <body pos="0 0 2"><joint type="slide"/><geom size=".1"/></body>
    </worldbody></mujoco>''')
    return loader.put_model(source).cast(np.float32)


def _compile(program, args, folder):
    from nki import _config

    from neuron_sim.runtime import conv as _conv

    compiler = compiled.namespace()
    with _config.neuron_cc_flags('--internal-print-after=coloring_allocator_sb,hbm_usage'):
        neff, result = compiler['compile_trn2'](program.function, *args, artifacts_dir=str(folder),
                                                simulate_compiled=True)
    stats = resources(folder)
    assert Path(neff).stat().st_size == stats['neff_bytes'] > 0
    assert '--target trn2' in (folder / 'log-neuron-cc.txt').read_text()
    assert 0 < stats['sbuf_bytes_per_partition'] <= program.sbuf_peak <= _conv.CAPACITY
    assert stats['instructions'] == program.instructions
    assert compiler['instruction_counts'](folder)['GATHER'] == 7 * program.G
    work = folder / 'sg00'
    scheduled, = work.glob('bir_debug.*after-hbm_usage*.json')
    package = Path(find_spec('neuronxcc').origin).parent
    driver = package / 'starfish/bin/walrus_driver'
    tables = package / 'pwp/pwp_bin_trainium/act_info.json'
    paths = [work / f'value_output_{index}-birsim.npy' for index in range(len(program.writes))]

    def replay(*batch):
        for name, value in zip(program.reads, batch, strict=True):
            np.save(work / f'{name}.npy', value)
        for path in paths:
            path.unlink()
        subprocess.run([driver, '-i', scheduled, '--pass=bir_sim', '--enable-birsim=true', '--mem-mode=physical',
                        '--enable-check-outputs=false', f'--program-dir={folder}', f'--act-root-json={tables}'],
                       cwd=work, check=True)
        return tuple(np.load(path) for path in paths)

    return result, replay


def _compare(actual, expected):
    assert_array_equal(actual.valid, expected.valid, strict=True)
    for name in ('position', 'velocity', 'acceleration'):
        value, target = getattr(actual, name), getattr(expected, name)
        assert value.dtype == target.dtype == np.float32 and value.shape == target.shape
        assert_array_equal(value[~expected.valid].view(np.uint32), 0)
        finite = np.isfinite(target)
        assert_array_equal(value[~finite], target[~finite])
        baseline = target[finite].astype(np.float64)
        error = abs(value[finite] - baseline)
        ratio = error / (16 * np.finfo(np.float32).eps * (1 + abs(baseline)))
        assert ratio.max(initial=0) <= 1, name


@pytest.fixture(scope='module', params=['nki', pytest.param('trn2', marks=pytest.mark.compiled)])
def run(request, model, tmp_path_factory):
    from neuron_sim.runtime import conv as _conv
    from neuron_sim.sensors.observation.view_material_points import kernel as points

    programs = {}

    def execute(data, ids, offsets, mask=None, group=1):
        expected = reference(model, data, ids, offsets, mask)
        batch = points.bind(data, ids, offsets, mask)
        program = points.build(model, ids.shape[1], G=group)
        assert program is points.build(model, ids.shape[1], G=group)
        assert 0 < program.sbuf_peak <= _conv.CAPACITY
        outputs = []
        for args in program.batches(batch):
            if request.param == 'nki':
                result = program.simulate_batch(*args)
            elif id(program) not in programs:
                result, programs[id(program)] = _compile(program, args, tmp_path_factory.mktemp('points'))
            else:
                result = programs[id(program)](*args)
            for field, width in zip(result, (3, 3, 3, 1), strict=True):
                assert field.shape == (128, group, ids.shape[1], width)
                assert field.dtype == (np.int32 if width == 1 else np.float32)
            assert np.isin(result[-1], (0, 1)).all()
            outputs.append(result)
        arrays = [np.concatenate(parts).reshape(-1, *target.shape[1:])[:data.nenv].astype(target.dtype, copy=False)
                  for parts, target in zip(zip(*outputs, strict=True), expected, strict=True)]
        actual = points.MaterialPoints(*arrays)
        _compare(actual, expected)
        return actual

    return execute


def _frame(model, count, seed=124):
    rng = np.random.default_rng(seed)
    data = loader.make_data(model, count, np.float32)
    for field in (data.xpos, data.subtree_com, data.cvel, data.cacc):
        field[:] = rng.uniform(-2, 2, field.shape)
    angles = rng.uniform(-np.pi, np.pi, data.xpos.shape[:2])
    data.xmat[..., 0, 0] = data.xmat[..., 1, 1] = np.cos(angles)
    data.xmat[..., 1, 0] = np.sin(angles)
    data.xmat[..., 0, 1] = -np.sin(angles)
    data.xmat[..., 2, 2] = 1
    ids = np.array([rng.permutation([0, 1, 2, 3, 4, 5, 2]) for _ in range(count)])
    offsets = rng.uniform(-1, 1, (*ids.shape, 3)).astype(np.float32)
    return data, ids, offsets


@pytest.mark.simulator
@pytest.mark.parametrize('count,group', [(1, 1), (7, 1), (129, 1), (129, 2)])
def test_mixed_roots(run, model, count, group):
    data, ids, offsets = _frame(model, count)
    mask = (np.arange(count)[:, None] + np.arange(7)) % 5 != 2
    run(data, ids, offsets, mask, group)


@pytest.mark.simulator
def test_centripetal(run, model):
    data = loader.make_data(model, 1, np.float32)
    data.xmat[0, 1] = [[0, 0, 1], [1, 0, 0], [0, 1, 0]]
    data.cvel[0, 1, 2] = 3
    offsets = np.array([[[1, 0, 0], [0, 1, 0], [0, 0, -2], [1, 0, 0]]], np.float32)
    result = run(data, np.ones((1, 4), np.int32), offsets)
    assert_array_equal(result.acceleration, [[[0, -9, 0], [0, 0, 0], [18, 0, 0], [0, -9, 0]]])


@pytest.mark.simulator
def test_single_point(run, model):
    data, ids, offsets = _frame(model, 7)
    ids[:, 0] = [0, 1, 2, 3, 4, 5, 1]
    ids = ids[:, :1].astype(np.uint64)
    ids[-1] = 2**63 + 1
    result = run(data, ids, offsets[:, :1])
    assert_array_equal(result.valid[:, 0], [True] * 6 + [False])


@pytest.mark.simulator
def test_reorder_and_change_motion(run, model):
    data, ids, offsets = _frame(model, 7)
    first = run(data, ids, offsets)
    order = [5, 6, 4, 3, 0, 2, 1]
    second = run(data, ids[:, order], offsets[:, order])
    for before, after in zip(first, second, strict=True):
        assert_array_equal(before[:, order], after)
    data.cvel[:] *= -2
    data.cacc[:] += 1
    third = run(data, ids[:, order], offsets[:, order])
    assert not np.array_equal(second.velocity, third.velocity)
    assert not np.array_equal(second.acceleration, third.acceleration)


@pytest.mark.simulator
def test_invalid_and_masked(run, model):
    data, ids, offsets = _frame(model, 1)
    ids[0] = [-1, model.nbody, 2**32 + 1, -(2**31), 2**31 - 1, 1, 0]
    offsets[:, :6] = np.nan
    data.xpos[:, 1] = np.inf
    result = run(data, ids, offsets, np.array([[True] * 5 + [False, True]]))
    assert_array_equal(result.valid, [[False] * 6 + [True]])


@pytest.mark.simulator
def test_bad_environment(run, model):
    data, ids, offsets = _frame(model, 129)
    data.xpos[127, 2, 1] = np.nan
    data.cvel[127, 4] = np.nan
    data.cacc[127, 3, 5] = np.inf
    result = run(data, ids, offsets)
    assert np.isfinite(result.acceleration[np.arange(129) != 127]).all()
    assert np.isfinite(result.velocity[127, ids[127] == 4]).all()


@pytest.mark.simulator
def test_fixed_and_welded(run, model):
    data, ids, offsets = _frame(model, 7)
    data.cvel[:, [0, 4]] = np.nan
    result = run(data, ids, offsets)
    assert_array_equal(result.velocity[np.isin(ids, [0, 4])], 0)
    assert np.any(result.velocity[ids == 2])
    assert np.any(result.acceleration[ids == 4])


@pytest.mark.simulator
def test_nki_public_entry(model, monkeypatch):
    from neuron_sim.runtime import conv as _conv
    from neuron_sim.sensors.observation.view_material_points import kernel as points
    from tests.support import kernel_contract_checks as _testing

    data, ids, offsets = _frame(model, 129)
    expected = reference(model, data, ids, offsets)
    for field in (ids, offsets, data.xpos, data.xmat, data.cvel, data.cacc, data.subtree_com):
        field.flags.writeable = False
    launches = []
    simulate = _conv.Kernel.simulate_batch

    def record(program, *args):
        launches.append(program)
        return simulate(program, *args)

    monkeypatch.setattr(_conv.Kernel, 'simulate_batch', record)
    with _testing.simulator_only():
        actual = points.view_material_points(model, data, ids, offsets)
    _compare(actual, expected)
    assert len(launches) == 2 and launches[0] is launches[1]
    assert points.view_material_points(model, data, ids[:, :0], offsets[:, :0]).valid.shape == (129, 0)
