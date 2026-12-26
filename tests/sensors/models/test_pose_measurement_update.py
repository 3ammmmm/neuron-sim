"""Independent information-form and constant-motion checks for pose fusion.

Compare every committed field, including feedback to the next launch.
"""

import subprocess
from importlib.util import find_spec
from pathlib import Path

import mujoco
import numpy as np
import pytest

from neuron_sim.sensors.models.pose_measurement_update.reference import pose_measurement_update
from neuron_sim.sensors.models.pose_measurement_update.reference import pose_measurement_update as reference
from tests.support import compiled as compiled_support
from tests.support.chip_probe import resources


@pytest.fixture(params=[np.float64, np.float32])
def dtype(request):
    return request.param


def _reference_check(actual, expected):
    expected = np.asarray(expected, np.float64)
    if actual.dtype == np.float32:
        ratio = np.abs(actual.astype(np.float64) - expected) / ((1 + np.abs(expected)) * 16 * np.finfo(np.float32).eps)
        assert ratio.max() <= 1
    else:
        np.testing.assert_allclose(actual, expected, rtol=0, atol=1e-12)


def _batch(dtype, envs=1, sources=3):
    rng = np.random.default_rng(971)

    def samples(width):
        return rng.normal(size=(envs, sources, width)).astype(dtype)

    def spd(width):
        root = rng.normal(size=(envs, width, width)) / np.sqrt(width)
        return (np.eye(width) + root @ root.swapaxes(1, 2)).astype(dtype)

    time = np.arange(envs, dtype=dtype) + 3
    return dict(
        pos=samples(3)[:, 0].copy(), quat=samples(4)[:, 0].copy(), covariance=spd(6), time=time,
        meas_pos=samples(3), meas_quat=samples(4), linvel=samples(3), angvel=samples(3),
        meas_time=time[:, None] - np.linspace(0.125, 0.75, sources, dtype=dtype), noise=spd(6 * sources),
        valid=np.ones((envs, sources, 2), bool), max_age=1.0,
        history_time=np.full((envs, sources), -1, dtype=dtype),
    )


def _reference(data, env, parts):
    prior = data['covariance'][env].astype(float)
    base = data['quat'][env].astype(float)
    base /= np.linalg.norm(base)
    pos = data['pos'][env].astype(float)
    rows, values = [], []
    for source, (translation, rotation) in enumerate(parts):
        key = env, source
        age = float(data['time'][env]) - float(data['meas_time'][key])
        start = source * 6
        if translation:
            moved = data['meas_pos'][key].astype(float) + age * data['linvel'][key].astype(float)
            rows.extend(range(start, start + 3))
            values.extend(moved - pos)
        if rotation:
            moved = data['meas_quat'][key].astype(float)
            mujoco.mju_quatIntegrate(moved, data['angvel'][key].astype(float), age)
            error = np.empty(3)
            mujoco.mju_subQuat(error, moved, base)
            rows.extend(range(start + 3, start + 6))
            values.extend(error)
    design = np.eye(6)[np.array(rows) % 6]
    noise = data['noise'][env][np.ix_(rows, rows)].astype(float)
    weighted = design.T @ np.linalg.inv(noise)
    precision = np.linalg.inv(prior) + weighted @ design
    delta = np.linalg.solve(precision, weighted @ values)
    mujoco.mju_quatIntegrate(base, delta[3:], 1.0)
    return pos + delta[:3], base, np.linalg.inv(precision)


def _verify(data, parts):
    before = {key: array.copy() for key, array in data.items() if isinstance(array, np.ndarray)}
    result = pose_measurement_update(**data)
    for key, array in before.items():
        np.testing.assert_array_equal(data[key], array)
    used = parts.any(axis=-1)
    assert not result.failed.any()
    assert result.used.dtype == result.failed.dtype == bool
    np.testing.assert_array_equal(result.used, used)
    history = np.where(used, data['meas_time'], data['history_time'])
    np.testing.assert_array_equal(result.history_time, history)
    assert result.history_time.dtype == data['pos'].dtype
    expected = [_reference(data, env, row) for env, row in enumerate(parts)]
    for actual, target in zip(result[:3], zip(*expected, strict=True), strict=True):
        assert actual.dtype == data['pos'].dtype
        _reference_check(actual, target)
    np.testing.assert_array_equal(result.covariance, result.covariance.swapaxes(1, 2))
    assert (np.linalg.eigvalsh(result.covariance) > 0).all()
    return result


@pytest.mark.parametrize('envs', [1, 7, 129])
def test_joint_asynchronous(dtype, envs):
    data = _batch(dtype, envs)
    data['valid'][1::3, 0, 0] = False
    data['valid'][2::3, 1, 1] = False
    data['valid'][::4, 2] = False
    first = _verify(data, data['valid'])
    data['meas_quat'][:, ::2] *= -1
    second = _verify(data, data['valid'])
    for actual, expected in zip(first, second, strict=True):
        np.testing.assert_array_equal(actual, expected)


def test_constant_motion(dtype):
    data = _batch(dtype)
    data['pos'][:] = [1, 2, 3]
    data['quat'][:] = [1, 1, 0, 0]
    data['covariance'][:] = np.eye(6)
    data['noise'][:] = np.eye(18)
    data['linvel'][:] = [2, -3, 1]
    data['angvel'][:] = [0, 0, 2]
    age = 3 - data['meas_time'][0].astype(float)
    data['meas_pos'][:] = [3, 1, 4] - age[:, None] * [2, -3, 1]
    cosine, sine = np.cos(0.4 - age), np.sin(0.4 - age)
    data['meas_quat'][:] = np.stack([cosine, cosine, -sine, sine], axis=-1)
    result = pose_measurement_update(**data)
    _reference_check(result.pos[0], [2.5, 1.25, 3.75])
    cosine, sine = np.cos(0.3), np.sin(0.3)
    _reference_check(result.quat[0], np.array([cosine, cosine, -sine, sine]) / np.sqrt(2))
    _reference_check(result.covariance[0], np.eye(6) / 4)


@pytest.mark.parametrize('part', [0, 1])
def test_partial_marginal(dtype, part):
    data = _batch(dtype, 7, 1)
    data['valid'][..., part] = False
    data[('meas_pos', 'meas_quat')[part]][:] = np.nan
    data[('linvel', 'angvel')[part]][:] = np.inf
    missing = slice(3 * part, 3 * part + 3)
    data['noise'][:, missing, :] = np.nan
    data['noise'][:, :, missing] = np.nan
    _verify(data, data['valid'])


def test_missing_components(dtype):
    data = _batch(dtype)
    data['meas_quat'][0, 0] = 0
    data['linvel'][0, 1] = np.nan
    data['angvel'][0, 2] = np.inf
    data['meas_pos'][0, 2] = np.inf
    _verify(data, np.array([[[True, False], [False, True], [False, False]]]))


def test_history_isolation(dtype):
    data = _batch(dtype, 129)
    indices = np.arange(129) % 3
    data['history_time'][np.arange(129), indices] = data['meas_time'][np.arange(129), indices] + 0.0625
    parts = data['valid'].copy()
    parts[np.arange(129), indices] = False
    first = _verify(data, parts)
    data.update(pos=first.pos, quat=first.quat, covariance=first.covariance, history_time=first.history_time)
    replay = pose_measurement_update(**data)
    assert not replay.used.any() and not replay.failed.any()
    for field in ('pos', 'quat', 'covariance', 'history_time'):
        np.testing.assert_array_equal(getattr(replay, field), data[field])
    data['meas_time'][np.arange(129), indices] += 0.09375
    _verify(data, ~parts)


def test_time_window(dtype):
    data = _batch(dtype, sources=5)
    data['meas_time'][:] = [3.25, 1.75, np.nan, 2.25, 2.875]
    parts = data['valid'].copy()
    parts[:, :3] = False
    _verify(data, parts)


def test_inclusive_time_endpoints():
    data = _batch(np.float64, sources=4)
    data['meas_time'][:] = [3, 2, np.nextafter(2.0, 0), np.nextafter(3.0, 4)]
    parts = data['valid'].copy()
    parts[:, 2:] = False
    _verify(data, parts)


@pytest.mark.parametrize('key,value', [
    ('max_age', -1), ('max_age', np.nan), ('noise', np.eye(6)),
    ('valid', np.ones((1, 3, 2))), ('history_time', np.ones((1, 3), np.float32)),
])
def test_invalid_input(key, value):
    data = _batch(np.float64)
    data[key] = value
    with pytest.raises(ValueError):
        pose_measurement_update(**data)


def test_unsolvable_atomic_rollback(dtype):
    data = _batch(dtype, 7)
    data['noise'][0] = 0
    data['covariance'][1, 2, 2] = -1
    data['noise'][2, 0, 5] = np.nan
    data['noise'][3, 1, 2] += 1
    data['quat'][4] = 0
    data['valid'][5] = False
    result = pose_measurement_update(**data)
    np.testing.assert_array_equal(result.failed, [True] * 5 + [False, False])
    assert not result.used[:6].any() and result.used[6].all()
    for field in ('pos', 'quat', 'covariance', 'history_time'):
        np.testing.assert_array_equal(getattr(result, field)[:6], data[field][:6])
    for actual, expected in zip(result[:3], _reference(data, 6, data['valid'][6]), strict=True):
        _reference_check(actual[6], expected)


def test_half_turn_and_defaults(dtype):
    data = _batch(dtype, 2, 1)
    del data['valid'], data['history_time']
    data['quat'][:] = [1, 0, 0, 0]
    data['meas_quat'][:, 0] = [[0, 0, 1, 0], [0, 0, -1, 0]]
    data['angvel'][:] = 0
    data['covariance'][:] = data['noise'][:] = np.eye(6)
    result = pose_measurement_update(**data)
    _reference_check(result.quat, np.tile([1, 0, 1, 0], (2, 1)) / np.sqrt(2))
    np.testing.assert_array_equal(result.history_time, data['meas_time'])


def test_empty_sources(dtype):
    data = _batch(dtype)
    for key in ('valid', 'meas_time', 'history_time', 'meas_pos', 'meas_quat', 'linvel', 'angvel'):
        data[key] = data[key][:, :0]
    data['noise'] = data['noise'][:, :0, :0]
    result = pose_measurement_update(**data)
    assert result.used.shape == (1, 0) and not result.failed.any()
    for field in ('pos', 'quat', 'covariance', 'history_time'):
        np.testing.assert_array_equal(getattr(result, field), data[field])


def _compile(kernel, args, folder):
    from nki import _config

    from neuron_sim.runtime import conv as _conv

    compiler = compiled_support.namespace()
    with _config.neuron_cc_flags('--internal-print-after=coloring_allocator_sb,hbm_usage'):
        neff, outputs = compiler['compile_trn2'](kernel.function, *args, artifacts_dir=str(folder),
                                                simulate_compiled=True)
    assert neff and Path(neff).stat().st_size > 0
    assert '--target trn2' in (folder / 'log-neuron-cc.txt').read_text()
    stats = resources(folder)
    assert 0 < stats['sbuf_bytes_per_partition'] <= kernel.sbuf_peak <= _conv.CAPACITY
    assert stats['instructions']['DMA'] == kernel.instructions['DMA']
    work = folder / 'sg00'
    graph, = work.glob('bir_debug.*after-hbm_usage*.json')
    package = Path(find_spec('neuronxcc').origin).parent
    tables = package / 'pwp/pwp_bin_trainium/act_info.json'
    command = [package / 'starfish/bin/walrus_driver', '-i', graph, '--pass=bir_sim', '--enable-birsim=true',
               '--mem-mode=physical', '--enable-check-outputs=false', f'--program-dir={folder}',
               f'--act-root-json={tables}']
    paths = [work / f'value_output_{index}-birsim.npy' for index in range(len(kernel.writes))]

    def replay(ports):
        for name, value in zip(kernel.reads, ports, strict=True):
            np.save(work / f'{name}.npy', value)
        for path in paths:
            path.unlink()
        subprocess.run(command, cwd=work, check=True)
        return tuple(np.load(path) for path in paths)

    return outputs, replay


@pytest.fixture(scope='module')
def programs():
    return {}


def _compiled(kernel, data, programs, tmp_path_factory):
    chunks = {name: [] for name in kernel.writes}
    for args in kernel.batches(data):
        if kernel.shapes not in programs:
            outputs, programs[kernel.shapes] = _compile(kernel, args, tmp_path_factory.mktemp('pose'))
        else:
            outputs = programs[kernel.shapes](args)
        for name, tile in zip(kernel.writes, outputs, strict=True):
            field = getattr(data, name)
            assert tile.dtype == (np.int32 if field.dtype == bool else np.float32)
            if field.dtype == bool:
                assert np.isin(tile, [0., 1.]).all()
            chunks[name].append(tile.reshape(128 * kernel.G, *field.shape[1:]).astype(field.dtype))
    return data.replace(**{name: np.concatenate(parts)[:data.nenv] for name, parts in chunks.items()})


def _kernel_check(actual, expected):
    for name in ('used', 'failed', 'history_time'):
        got, want = getattr(actual, name), getattr(expected, name)
        if name == 'history_time':
            got, want = got.view('u4'), want.view('u4')
        np.testing.assert_array_equal(got, want, strict=True, err_msg=name)
    unchanged = ~expected.used.any(axis=1)
    for name in ('pos', 'quat', 'covariance'):
        got, want = getattr(actual, name), getattr(expected, name)
        assert got.shape == want.shape and got.dtype == want.dtype == np.float32
        np.testing.assert_array_equal(got[unchanged].view('u4'), want[unchanged].view('u4'), err_msg=name)
        target = want[~unchanged].astype(np.float64)
        error = abs(got[~unchanged] - target)
        ratio = error / (16 * np.finfo(np.float32).eps * (1 + abs(target)))
        assert ratio.max(initial=0) <= 1, name


def _case(case):
    envs = {'single': 1, 'tail': 129}.get(case, 7)
    values = _batch(np.float32, envs, {'single': 1, 'joint': 3}.get(case, 2))
    if case == 'single':
        del values['history_time'], values['valid']
    elif case == 'antipodal':
        values['quat'][:] = [1, 0, 0, 0]
        values['angvel'][:] = 0
        values['meas_quat'][:] = [[0, 0, -1, 0], [0, 0, 1, 0]]
    elif case == 'stale':
        values['time'][0] = np.nan
        values['meas_time'][1] += 2
        values['meas_time'][2] -= 2
        values['history_time'][3] = values['meas_time'][3]
        values['meas_time'][4, 0] = values['time'][4]
        values['meas_time'][5, 1] = values['time'][5] - 1
    elif case == 'missing':
        values['valid'][0] = False
        values['valid'][1:, 0, 0] = False
        values['noise'][:, :3, :] = np.nan
        values['meas_quat'][2, 0] = 0
        values['linvel'][3, 1, 2] = np.inf
        values['angvel'][4, 0, 1] = np.nan
        values['meas_pos'][5, 1, 0] = np.nan
    elif case == 'rollback':
        values['noise'][0] = 0
        values['covariance'][1, 2, 2] = -1
        values['noise'][2, 0, 5] = np.nan
        values['noise'][3, 1, 2] += 1
        values['quat'][4] = 0
        values['valid'][5] = False
        values['covariance'][5, 0, 0] = np.nan
    elif case == 'tail':
        values['valid'][::3, 0, 1] = False
        values['valid'][1::3, 1, 0] = False
        values['history_time'][-1, 0] = values['time'][-1]
    elif case == 'feedback':
        values['max_age'] = .5
    elif case == 'translation':
        values['valid'][:, :, 1] = False
    elif case == 'rotation':
        values['valid'][:, :, 0] = False
    elif case == 'defaults':
        del values['history_time'], values['valid']
        values['meas_time'][:, 0] += 3
    return values


@pytest.mark.parametrize('level', [pytest.param('nki', marks=pytest.mark.simulator),
                                   pytest.param('trn2', marks=pytest.mark.compiled)])
@pytest.mark.parametrize('case', ['single', 'antipodal', 'stale', 'missing', 'rollback', 'tail', 'feedback', 'sign',
                                  'translation', 'rotation', 'defaults', 'joint'])
def test_update(case, level, programs, tmp_path_factory):
    from neuron_sim.runtime import conv as _conv
    from neuron_sim.sensors.models.pose_measurement_update import kernel as pose
    from tests.support import kernel_contract_checks as _testing

    values = _case(case)
    model, data = pose.prepare(**values)
    for frame in range(2 if case in ('feedback', 'sign') else 1):
        expected = reference(**values)
        if level == 'nki':
            with _testing.simulator_only():
                actual, info = _conv.run_segment(model, data, pose.BINDING.segment)
            assert info['executed'] == 'simulator'
        else:
            kernel = model.cache(('compiled',), lambda: pose.build(model))
            actual = _compiled(kernel, data, programs, tmp_path_factory)
        _kernel_check(actual, expected)
        if case == 'joint':
            for env in range(data.nenv):
                independent = _reference(values, env, data.valid[env])
                for name, target in zip(('pos', 'quat', 'covariance'), independent, strict=True):
                    error = abs(getattr(actual, name)[env] - target)
                    assert np.all(error <= 16 * np.finfo(np.float32).eps * (1 + abs(target)))
        assert len(model._kernels) == 1
        if case == 'feedback':
            np.testing.assert_array_equal(actual.used, np.tile([frame == 0, frame == 1], (data.nenv, 1)))
            if not frame:
                changes = dict(time=data.time + .25, noise=data.noise * .3,
                               max_age=np.full_like(data.time, 1.25), valid=data.valid.copy())
                changes['valid'][:, 1, 0] = False
                data = actual.replace(**changes)
                values.update(changes, **{name: getattr(expected, name) for name in
                                         ('pos', 'quat', 'covariance', 'history_time')})
                values['max_age'] = 1.25
        elif case == 'sign' and not frame:
            values['meas_quat'] = -values['meas_quat']
            data = data.replace(meas_quat=values['meas_quat'])


@pytest.mark.simulator
@pytest.mark.parametrize('fault', ['time', 'covariance'])
def test_nki_detects_bad_commit(monkeypatch, fault):
    from neuron_sim.sensors.models.pose_measurement_update import kernel as pose
    from tests.support import kernel_contract_checks as _testing

    original = pose.emit

    def faulty(cx, model):
        prior = cx.fields['covariance']
        if fault == 'time':
            cx.fields['time'] = cx.binary('fill', cx.fields['time'], 0.)
        original(cx, model)
        if fault == 'covariance':
            cx.fields['covariance'] = prior

    monkeypatch.setattr(pose, 'emit', faulty)
    values = _case('feedback')
    with _testing.simulator_only():
        actual = pose.pose_measurement_update(**values)
    expected = reference(**values)
    with pytest.raises(AssertionError, match='used' if fault == 'time' else 'covariance'):
        _kernel_check(actual, expected)
