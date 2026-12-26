"""Analytic loads, independent MuJoCo spatial transforms and virtual work.

Run changing group-wrench loads through cached kernels and scheduled physical BIR.
"""

import subprocess
from importlib.util import find_spec
from pathlib import Path
from unittest.mock import patch

import mujoco
import numpy as np
import pytest

from neuron_sim import ops
from neuron_sim.runtime import launcher
from neuron_sim.sensors.observation.group_wrench_view.reference import group_wrench_view
from neuron_sim.sensors.observation.group_wrench_view.reference import group_wrench_view as reference
from tests.constraint.core.test_efc_jac import compile_program
from tests.support.chip_probe import resources


@pytest.fixture(params=[np.float32, np.float64])
def dtype(request):
    return request.param


def _reference_check(actual, expected, dtype):
    assert actual.shape == expected.shape and actual.dtype == dtype
    ratio = abs(actual.astype(float) - expected) / (16 * np.finfo(dtype).eps * (1 + abs(expected)))
    assert np.all(ratio <= 1), ratio.max()


def _batch(dtype, nenv=7, count=9, local=False):
    rng = np.random.default_rng(404)

    def vectors(width):
        return rng.uniform(-1, 1, (nenv, width, 3)).astype(dtype)

    groups = np.array([[0, 1, 1, 0], [0, 0, 1, 1], [1, 1, 1, 1], [0, 0, 0, 0]], bool)
    case = dict(body_id=rng.integers(0, 4, (nenv, count)), source_id=rng.integers(0, 3, (nenv, count)),
                point=vectors(count), force=vectors(count), torque=vectors(count), groups=groups,
                ref_pos=vectors(len(groups)))
    if local:
        matrices = np.empty((nenv, len(groups), 9))
        for matrix in matrices.reshape(-1, 9):
            quat = rng.normal(size=4)
            mujoco.mju_quat2Mat(matrix, quat / np.linalg.norm(quat))
        case['ref_mat'] = matrices.reshape(nenv, len(groups), 3, 3).astype(dtype)
    return case


def _reference(case):
    result = np.zeros((*case['ref_pos'].shape[:2], 6))
    transformed = np.empty(6)
    for row, group in np.ndindex(result.shape[:2]):
        members = set(np.flatnonzero(case['groups'][group]))
        rotation = case['ref_mat'][row, group] if 'ref_mat' in case else np.eye(3)
        for slot, body in enumerate(case['body_id'][row]):
            if body not in members:
                continue
            load = np.concatenate((case['torque'][row, slot], case['force'][row, slot])).astype(float)
            mujoco.mju_transformSpatial(transformed, load, 1, case['ref_pos'][row, group].astype(float),
                                        case['point'][row, slot].astype(float), rotation.astype(float).ravel())
            result[row, group, :3] += transformed[3:]
            result[row, group, 3:] += transformed[:3]
    return result


@pytest.mark.parametrize('nenv', [1, 7, 129])
@pytest.mark.parametrize('local', [False, True])
def test_independent_sum(dtype, nenv, local):
    case = _batch(dtype, nenv, local=local)
    for field in case.values():
        field.flags.writeable = False
    actual = group_wrench_view(**case)
    _reference_check(actual, _reference(case), dtype)
    assert not actual[:, -1].any()


def test_single_point_and_free_moment(dtype):
    case = _batch(dtype, 1, 1)
    case['body_id'][:] = 2
    case['point'][:] = [3, 1, 2]
    case['force'][:] = [0, 4, 0]
    case['torque'][:] = [1, 2, 3]
    case['ref_pos'][:] = [1, 1, 1]
    case['ref_pos'][0, 1] = case['point'][0, 0]
    case['ref_mat'] = np.tile(np.eye(3, dtype=dtype), (1, 4, 1, 1))
    case['ref_mat'][0, 2] = [[0, -1, 0], [1, 0, 0], [0, 0, 1]]
    expected = np.array([[[0, 4, 0, -3, 2, 11], [0, 4, 0, 1, 2, 3],
                          [4, 0, 0, 2, 3, 11], [0] * 6]], dtype)
    np.testing.assert_array_equal(group_wrench_view(**case), expected, strict=True)


def test_couple_repeated_source_and_overlap(dtype):
    case = _batch(dtype, 1, 2)
    case['body_id'][:] = [1, 3]
    case['source_id'][:] = 17
    case['point'][:] = [[2, 0, 0], [-2, 0, 0]]
    case['force'][:] = [[0, 3, 0], [0, -3, 0]]
    case['torque'][:] = [[1, 0, 0], [-1, 0, 0]]
    case['ref_pos'][:] = 0
    case['ref_pos'][0, 2] = [7, -8, 5]
    expected = np.array([[[0, 3, 0, 1, 0, 6], [0, -3, 0, -1, 0, 6],
                          [0, 0, 0, 0, 0, 12], [0] * 6]], dtype)
    np.testing.assert_array_equal(group_wrench_view(**case), expected, strict=True)


def test_repeated_target_reaction(dtype):
    case = _batch(dtype, count=2)
    case['body_id'][:] = 2
    case['source_id'][:] = 42
    case['point'][:, 1] = case['point'][:, 0]
    for name in ('force', 'torque'):
        case[name][:, 1] = -case[name][:, 0]
    np.testing.assert_array_equal(group_wrench_view(**case), np.zeros((7, 4, 6), dtype), strict=True)


def test_transport(dtype):
    case = _batch(dtype)
    original = _reference(case)
    old = case['ref_pos'].astype(float)
    case['ref_pos'] = case['ref_pos'] + np.array([0.5, -1, 0.25], dtype)
    original[..., 3:] += np.cross(old - case['ref_pos'], original[..., :3])
    _reference_check(group_wrench_view(**case), original, dtype)


@pytest.mark.parametrize('local', [False, True])
def test_virtual_work(dtype, local):
    case = _batch(dtype, local=local)
    wrench = group_wrench_view(**case)
    twist = np.random.default_rng(318).uniform(-0.5, 0.5, wrench.shape)
    power = np.zeros(wrench.shape[:2])
    for row, group in np.ndindex(power.shape):
        frame = case['ref_mat'][row, group].astype(float) if local else np.eye(3)
        velocity = frame @ twist[row, group, :3]
        omega = frame @ twist[row, group, 3:]
        for slot, body in enumerate(case['body_id'][row]):
            if case['groups'][group, body]:
                arm = case['point'][row, slot].astype(float) - case['ref_pos'][row, group]
                speed = velocity + np.cross(omega, arm)
                power[row, group] += speed @ case['force'][row, slot] + omega @ case['torque'][row, slot]
    _reference_check((wrench * twist).sum(axis=-1).astype(dtype), power, dtype)


def test_last_environment_only(dtype):
    case = _batch(dtype, 129, 1)
    case['body_id'][:] = 1
    case['force'][:] = 0
    case['torque'][:] = 0
    case['torque'][-1] = [3, -5, 7]
    expected = np.zeros((129, 4, 6), dtype)
    expected[-1, [0, 2], 3:] = [3, -5, 7]
    np.testing.assert_array_equal(group_wrench_view(**case), expected, strict=True)


def test_padding_and_unselected(dtype):
    case = _batch(dtype, count=4)
    case['body_id'][:] = [-1, 4, 3, 2]
    case['groups'][:, 3] = False
    for field in ('force', 'point', 'torque'):
        case[field][:, :3] = np.nan
    del case['source_id']
    _reference_check(group_wrench_view(**case), _reference(case), dtype)


@pytest.mark.parametrize(('nenv', 'count', 'ngroup'), [(0, 5, 4), (7, 0, 4), (7, 5, 0)])
def test_empty_axes(dtype, nenv, count, ngroup):
    case = _batch(dtype, nenv, count, local=True)
    case['groups'] = case['groups'][:ngroup]
    for name in ('ref_mat', 'ref_pos'):
        case[name] = case[name][:, :ngroup]
    np.testing.assert_array_equal(group_wrench_view(**case), np.zeros((nenv, ngroup, 6), dtype), strict=True)


def _compile(program, initial, folder):
    from nki import _config
    from neuron_sim.runtime import conv as _conv
    with _config.neuron_cc_flags('--internal-print-after=coloring_allocator_sb,hbm_usage'):
        first, seconds, _ = compile_program(program, initial, folder)
    assert '--target trn2' in (folder / 'log-neuron-cc.txt').read_text()
    report = resources(folder)
    assert 0 < report['sbuf_bytes_per_partition'] <= _conv.CAPACITY
    assert report['instructions']['DMA'] == program.instructions['DMA']
    work = folder / 'sg00'
    graph, = work.glob('bir_debug.*after-hbm_usage*.json')
    driver = Path(find_spec('neuronxcc').origin).parent / 'starfish/bin/walrus_driver'
    output = work / 'value_output_0-birsim.npy'

    def replay(batch):
        for name, array in zip(program.reads, batch, strict=True):
            np.save(work / f'{name}.npy', array)
        output.unlink()
        subprocess.run([driver, '-i', graph, '--pass=bir_sim', '--enable-birsim=true', '--mem-mode=physical',
                        '--enable-check-outputs=false', f'--program-dir={folder}',
                        f'--act-root-json={(work / "act_info.json").resolve()}'], cwd=work, check=True, timeout=30)
        return np.load(output)

    np.testing.assert_array_equal(replay(initial), first, strict=True)
    return replay


def _kernel_check(actual, case):
    expected = reference(**case)
    assert actual.dtype == expected.dtype == np.float32 and actual.shape == expected.shape
    for source, target in (('reference', expected), ('MuJoCo', _reference(case))):
        for name, columns in (('force', slice(3)), ('moment', slice(3, 6))):
            wanted = target[..., columns].astype(float)
            error = abs(actual[..., columns].astype(float) - wanted)
            ratio = error / (16 * np.finfo(np.float32).eps * (1 + abs(wanted)))
            assert (ratio <= 1).all(), (source, name, ratio.max())
    np.testing.assert_array_equal(actual[:, ~case['groups'].any(axis=1)], 0.)


@pytest.fixture(scope='module', params=['nki', 'trn2'])
def run(request, tmp_path_factory):
    builds = {}

    def execute(case):
        from neuron_sim.runtime import conv as _conv
        from neuron_sim.sensors.observation.group_wrench_view import kernel
        spec, data = kernel.bind(**case)
        if spec not in builds:
            program = kernel.build(spec)
            assert 0 < program.sbuf_peak <= _conv.CAPACITY
            replay = None
            if request.param == 'trn2':
                replay = _compile(program, next(program.batches(data)), tmp_path_factory.mktemp('wrench'))
            builds[spec] = spec, program, replay
        model, program, replay = builds[spec]
        assert kernel.build(model) is program
        if request.param == 'nki':
            with patch('neuron_sim.sensors.observation.group_wrench_view.reference.group_wrench_view',
                       side_effect=AssertionError('reference')):
                actual = launcher.run_segment(model, data, program.segment, device='sim').wrench
            record = launcher.last_run()
            assert record['executed'] == 'simulator' and record['kernel_module'] == ops.label('group_wrench_view', 'kernel')
            assert record['instructions']['DMA'] == program.instructions['DMA'] * ((data.nenv + 127) // 128)
        else:
            batches = [replay(batch) for batch in program.batches(data)]
            assert all(batch.shape == (128, 1, spec.groups, 6) for batch in batches)
            actual = np.concatenate(batches)[:data.nenv, 0]
        _kernel_check(actual, case)
        return actual

    return execute


@pytest.mark.simulator
@pytest.mark.compiled
@pytest.mark.parametrize('nenv', [1, 7, 129])
@pytest.mark.parametrize('local', [False, True])
@pytest.mark.parametrize('change', ['origin', 'membership', 'ragged', 'isolation'])
def test_runtime_changes(run, nenv, local, change):
    case = _batch(np.float32, nenv, local=local)
    ids = case['body_id']
    if change == 'isolation':
        ids[:, :4] = [-1, 4, 3, 2**32]
        case['groups'][:, 3] = False
    before = run(case)
    if change == 'origin':
        case['ref_pos'] += np.array([.5, -1, .25], np.float32)
    elif change == 'membership':
        case['groups'][:] = [[1, 0, 0, 0], [0, 0, 0, 0], [1, 0, 1, 0], [0, 1, 1, 1]]
    elif change == 'ragged':
        ids[:] = (ids + 1) % 4
        ids[np.arange(ids.shape[1]) >= (np.arange(nenv)[:, None] + 3) % 10] = -1
        case['source_id'][:] = 17
    else:
        for name in ('force', 'point', 'torque'):
            case[name][:, :4] = [np.nan, np.inf, -np.inf]
        del case['source_id']
    after = run(case)
    if change == 'isolation':
        np.testing.assert_array_equal(after, before, strict=True)
    elif change == 'origin':
        np.testing.assert_array_equal(after[..., :3], before[..., :3], strict=True)
        assert np.any(after[..., 3:] != before[..., 3:])
    else:
        assert np.any(after != before)


@pytest.mark.simulator
@pytest.mark.compiled
def test_point_transport(run):
    case = _batch(np.float32, 1, 1, local=True)
    case['body_id'][:] = 2
    case['point'][:] = [3, 1, 2]
    case['force'][:] = [0, 4, 0]
    case['torque'][:] = [1, 2, 3]
    case['ref_pos'][:] = [1, 1, 1]
    case['ref_mat'][:] = np.eye(3)
    np.testing.assert_array_equal(run(case)[0, 0], [0, 4, 0, -3, 2, 11])
    case['ref_mat'][:] = [[0, -1, 0], [1, 0, 0], [0, 0, 1]]
    np.testing.assert_array_equal(run(case)[0, 0], [4, 0, 0, 2, 3, 11])
    case['point'][:] = case['ref_pos'][:, :1]
    np.testing.assert_array_equal(run(case)[0, 0], [4, 0, 0, 2, -1, 3])


@pytest.mark.simulator
@pytest.mark.compiled
def test_couple_and_cancel(run):
    case = _batch(np.float32, 7, 2)
    case['source_id'][:] = 0
    case['body_id'][:] = [1, 3]
    case['point'][:] = [[2, 0, 0], [-2, 0, 0]]
    case['force'][:] = [[0, 3, 0], [0, -3, 0]]
    case['torque'][:] = [[1, 0, 0], [-1, 0, 0]]
    case['ref_pos'][:] = [7, -8, 5]
    np.testing.assert_array_equal(run(case)[:, 2], np.tile([0, 0, 0, 0, 0, 12], (7, 1)))
    case['point'][:, 1] = case['point'][:, 0]
    case['body_id'][:] = 2
    np.testing.assert_array_equal(run(case), 0.)


@pytest.mark.simulator
@pytest.mark.compiled
def test_only_tail_active(run):
    case = _batch(np.float32, 129)
    case['body_id'][:] = -1
    case['body_id'][-1, -1] = 0
    case['force'][-1, -1] = 0
    case['torque'][-1, -1] = [3, -5, 7]
    actual = run(case)
    np.testing.assert_array_equal(actual[:-1], 0.)
    np.testing.assert_array_equal(actual[-1, 2], [0, 0, 0, 3, -5, 7])
    case['groups'][:] = False
    np.testing.assert_array_equal(run(case), 0.)


@pytest.mark.simulator
@pytest.mark.compiled
def test_no_sources(run):
    np.testing.assert_array_equal(run(_batch(np.float32, 7, 0, local=True)), 0.)


@pytest.mark.simulator
@pytest.mark.compiled
def test_empty_group_ignores_origin(run):
    case = _batch(np.float32, 7, 5)
    case['groups'] = np.array([[1, 0, 0, 0, 1], [0, 0, 0, 0, 0]], bool)
    case['ref_pos'] = case['ref_pos'][:, :2]
    case['ref_pos'][:, 1] = np.nan
    case['body_id'] = np.tile(np.array([0, 4, 2**32, 5, 2**64 - 1], np.uint64), (7, 1))
    run(case)


@pytest.mark.simulator
@pytest.mark.parametrize('nenv,count,size', [(0, 2, 4), (7, 4, 0), (7, 0, 4), (129, 5, 4)])
def test_nki_public_entry(nenv, count, size):
    from neuron_sim.sensors.observation.group_wrench_view import kernel
    case = _batch(np.float32, nenv, count)
    case['groups'] = case['groups'][:size]
    case['ref_pos'] = case['ref_pos'][:, :size]
    actual = kernel.group_wrench_view(**case)
    if actual.size:
        _kernel_check(actual, case)
    else:
        np.testing.assert_array_equal(actual, reference(**case), strict=True)
