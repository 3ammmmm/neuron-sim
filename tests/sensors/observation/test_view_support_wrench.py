"""Compare the standalone view on real NKI and trn2 compiler simulation paths."""

from pathlib import Path

import mujoco
import numpy as np
import pytest
from numpy.testing import assert_array_equal

from neuron_sim.sensors.observation.view_support_wrench.reference import view_support_wrench
from neuron_sim.sensors.observation.view_support_wrench.reference import view_support_wrench as reference
from tests.support import compiled
from tests.support.chip_probe import resources


@pytest.fixture(params=[np.float32, np.float64])
def dtype(request):
    return request.param


def inputs(dtype, nenv=1, channels=1):
    pos = np.zeros((nenv, channels, 3), dtype=dtype)
    return dict(
        pos=pos, force=pos.copy(), torque=pos.copy(), group=np.zeros(channels, int),
        origin=np.zeros((nenv, 3), dtype=dtype), quat=np.tile(np.array([1, 0, 0, 0], dtype), (nenv, 1)), ngroup=1,
    )


def test_offset_direction(dtype):
    data = inputs(dtype)
    data['origin'][:] = [3, 5, -2]
    data['pos'][:] = [5, 4, 1]
    data['force'][:] = [2, 4, 8]
    data['torque'][:] = [4, 2, 3]
    result = view_support_wrench(**data)
    assert_array_equal(result.moment, [[[-16, -8, 13]]])
    assert_array_equal(result.center, [[[1, -2, 0]]])
    assert_array_equal(result.tangent, [[[2, 4, 0]]])
    assert_array_equal(result.residual, [[[0, 0, 5]]])


@pytest.mark.parametrize('right,expected', [(2, 0), (6, 1), (-6, 4)])
def test_two_supports(dtype, right, expected):
    data = inputs(dtype, channels=2)
    data['pos'][0] = [[-2, 0, 0], [2, 0, 0]]
    data['force'][0, :, 2] = [2, right]
    result = view_support_wrench(**data)
    assert_array_equal(result.center, [[[expected, 0, 0]]])
    assert_array_equal(result.normal_load, [[2 + right]])
    assert_array_equal(result.residual, 0)
    assert_array_equal(result.center_valid, True)
    assert_array_equal(result.count, [[2]])


def test_couple_shear_and_empty(dtype):
    data = inputs(dtype, channels=3)
    data.update(group=[1, 0, 1], ngroup=3)
    data['pos'][0] = [[1, 0, 0], [0, 0, 2], [-1, 0, 0]]
    data['force'][0] = [[0, 0, 3], [1, 2, 0], [0, 0, -3]]
    with np.errstate(all='raise'):
        result = view_support_wrench(**data)
    assert_array_equal(result.count, [[1, 2, 0]])
    assert_array_equal(result.center_valid, False)
    assert_array_equal(result.center, 0)
    assert_array_equal(result.normal_load, 0)
    assert_array_equal(result.tangent, [[[1, 2, 0], [0, 0, 0], [0, 0, 0]]])
    assert_array_equal(result.force, result.tangent)
    assert_array_equal(result.moment, [[[-4, 2, 0], [0, -6, 0], [0, 0, 0]]])
    assert_array_equal(result.residual, result.moment)


def test_rotated_axes(dtype):
    data = inputs(dtype, 2, 2)
    data['quat'][:] = [0.5, 0.5, 0.5, 0.5]
    data['pos'][:, 0] = [0, 2, -1]
    data['force'][:, 0] = [[4, 1, 2], [0, 1, 2]]
    data['force'][:, 1] = [8, 9, 10]
    result = view_support_wrench(**data, valid=[True, False])
    assert_array_equal(result.normal_load, [[4], [0]])
    assert_array_equal(result.center_valid, [[True], [False]])
    assert_array_equal(result.center, [[[2, -1, 0]], [[0, 0, 0]]])
    assert_array_equal(result.tangent, [[[1, 2, 0]], [[1, 2, 0]]])
    assert_array_equal(result.residual, [[[0, 0, 0]], [[0, 0, 5]]])


def test_failed_channels(dtype):
    data = inputs(dtype, 2, 5)
    data.update(group=[0, 0, 0, -1, 0], valid=[[True, True, True, False, True], [False] * 5])
    data['force'][:] = [1, 0, 2]
    data['pos'][0, 0, 1] = np.inf
    data['force'][0, 1, 2] = np.nan
    data['torque'][0, 2, 0] = -np.inf
    data['pos'][0, 4] = [0, 3, 0]
    with np.errstate(all='raise'):
        result = view_support_wrench(**data)
    assert_array_equal(result.count, [[1], [0]])
    assert_array_equal(result.center_valid, [[True], [False]])
    assert_array_equal(result.force, [[[1, 0, 2]], [[0, 0, 0]]])
    assert_array_equal(result.center, [[[0, 3, 0]], [[0, 0, 0]]])
    assert_array_equal(result.residual, 0)


@pytest.mark.parametrize('nenv,channels,groups', [(0, 2, 3), (7, 0, 2), (1, 0, 0)])
def test_empty_axes(dtype, nenv, channels, groups):
    data = inputs(dtype, nenv, channels)
    data['ngroup'] = groups
    result = view_support_wrench(**data)
    for field in result:
        assert field.shape[:2] == (nenv, groups)
        assert_array_equal(field, 0)


@pytest.mark.parametrize('nenv', [1, 7, 129])
def test_rotated_balance(dtype, nenv):
    rng = np.random.default_rng(44)
    data = inputs(dtype, nenv, 6)
    data.update(ngroup=3, group=(np.arange(nenv)[:, None] + np.arange(6)) % 3)
    for name in ('pos', 'origin', 'force', 'torque'):
        data[name][:] = rng.uniform(-0.5, 0.5, data[name].shape)
    data['force'][..., 2] += 2
    quat = rng.uniform(-0.25, 0.25, (nenv, 4))
    quat[:, 0] = 1
    data['quat'][:] = quat / np.linalg.norm(quat, axis=1, keepdims=True)
    for array in data.values():
        if isinstance(array, np.ndarray):
            array.flags.writeable = False
    result = view_support_wrench(**data)
    assert_array_equal(result.count, np.full((nenv, 3), 2))
    assert_array_equal(result.center_valid, True)
    assert result.center_valid.dtype == np.bool_
    assert result.count.dtype.kind in 'iu'
    reference = np.zeros((nenv, 3, 6))
    for env in range(nenv):
        rotation = np.empty(9)
        mujoco.mju_quat2Mat(rotation, data['quat'][env].astype(float))
        for channel, group in enumerate(data['group'][env]):
            wrench = np.concatenate((data['torque'][env, channel], data['force'][env, channel])).astype(float)
            transformed = np.empty(6)
            mujoco.mju_transformSpatial(
                transformed, wrench, 1, data['origin'][env].astype(float),
                data['pos'][env, channel].astype(float), rotation,
            )
            reference[env, group] += transformed

    moment, force = np.split(reference, 2, axis=-1)
    normal = force[..., 2]
    axis = np.array([0., 0., 1.])
    center = np.cross(axis, moment) / normal[..., None]
    twist = np.sum(moment * force, axis=-1) / normal
    expected = (force, moment, normal, center, force - normal[..., None] * axis, twist[..., None] * axis)
    worst = 0.0
    for actual, target in zip(result[:6], expected, strict=True):
        assert actual.shape == target.shape and actual.dtype == dtype
        ratio = np.abs(actual.astype(float) - target) / (16 * np.finfo(dtype).eps * (1 + np.abs(target)))
        assert np.all(ratio <= 1), ratio.max()
        worst = max(worst, ratio.max())


@pytest.mark.parametrize('change,error', [
    ({'group': [-1]}, IndexError), ({'group': [1]}, IndexError), ({'group': [0.0]}, TypeError),
    ({'valid': [1]}, TypeError), ({'valid': [True, False]}, ValueError), ({'ngroup': -1}, ValueError),
    ({'quat': np.zeros((1, 4))}, ValueError), ({'origin': np.full((1, 3), np.nan)}, ValueError),
    ({'force': np.zeros((1, 3))}, ValueError), ({'torque': np.zeros((1, 1, 3), np.float32)}, TypeError),
])
def test_reject_bad_input(change, error):
    with pytest.raises(error):
        view_support_wrench(**(inputs(np.float64) | change))


def _closed_form(actual, expected):
    expected = np.asarray(expected, np.float64)
    assert (abs(actual - expected) <= 16 * np.finfo(np.float32).eps * (1 + abs(expected))).all()


def _compare(actual, expected):
    assert actual._fields == expected._fields
    peak = 0.
    for name, got, want in zip(expected._fields, actual, expected, strict=True):
        assert got.shape == want.shape and got.dtype == want.dtype
        if want.dtype != np.float32:
            assert_array_equal(got, want)
            continue
        assert np.isfinite(got).all() and np.isfinite(want).all()
        scale = abs(want.astype(np.float64))
        if name == 'residual':
            center = expected.center.astype(np.float64)
            force = expected.force.astype(np.float64)
            scale = abs(expected.moment.astype(np.float64))
            for first, second in ((1, 2), (2, 1)):
                scale += abs(np.roll(center, -first, axis=-1) * np.roll(force, -second, axis=-1))
        ratio = abs(got.astype(np.float64) - want) / (16 * np.finfo(np.float32).eps * (1 + scale))
        index = np.unravel_index(ratio.argmax(), ratio.shape)
        assert ratio[index] <= 1, (name, index, got[index], want[index], ratio[index])
        if ratio[index] > peak:
            peak = ratio[index]
    assert_array_equal(actual.center[..., 2], 0)
    assert_array_equal(actual.tangent[..., 2], 0)
    assert_array_equal(actual.normal_load, actual.force[..., 2])
    unsupported = ~expected.center_valid
    assert_array_equal(actual.center[unsupported], 0)
    assert_array_equal(actual.residual[unsupported], actual.moment[unsupported])
    for value in actual:
        assert_array_equal(value[expected.count == 0], 0)


@pytest.fixture(params=['nki', pytest.param('trn2', marks=pytest.mark.compiled)])
def check(request, monkeypatch, tmp_path):
    from nki import _config

    from neuron_sim.runtime import conv as _conv
    from neuron_sim.sensors.observation.view_support_wrench import kernel as device

    launches = []
    simulate = _conv.Kernel.simulate_batch

    def launch(program, *args):
        launches.append(program)
        assert program.segment == 'view_support_wrench'
        if request.param == 'nki':
            return simulate(program, *args)
        folder = tmp_path / str(len(launches))
        folder.mkdir()
        compile_trn2 = compiled.namespace()['compile_trn2']
        with _config.neuron_cc_flags('--internal-print-after=coloring_allocator_sb'):
            neff, outputs = compile_trn2(program.function, *args, artifacts_dir=str(folder), simulate_compiled=True)
        assert Path(neff).stat().st_size and '--target trn2' in (folder / 'log-neuron-cc.txt').read_text()
        stats = resources(folder)
        assert 0 < stats['sbuf_bytes_per_partition'] <= _conv.CAPACITY
        assert stats['instructions']['DMA'] == program.instructions['DMA']
        return outputs

    monkeypatch.setattr(_conv.Kernel, 'simulate_batch', launch)

    def checked(**data):
        expected = reference(**data)
        result = device.view_support_wrench(**data)
        assert len(launches) == (len(data['pos']) + 127) // 128
        _compare(result, expected)
        return result

    return checked


def _inputs(nenv, channels, groups):
    pos = np.zeros((nenv, channels, 3), np.float32)
    return dict(pos=pos, force=pos.copy(), torque=pos.copy(), group=np.zeros(channels, int),
                origin=np.zeros((nenv, 3), np.float32), quat=np.tile(np.array([1, 0, 0, 0], np.float32), (nenv, 1)),
                ngroup=groups)


@pytest.mark.simulator
def test_offset(check):
    data = _inputs(1, 1, 1)
    data['origin'][:] = [1, -2, 3]
    data['pos'][:] = [4, -1, 5]
    data['force'][:] = [2, -1, 4]
    data['torque'][:] = [2, 4, 1]
    result = check(**data)
    assert_array_equal(result.moment, [[[8, -4, -4]]])
    _closed_form(result.center, [[[1, 2, 0]]])
    _closed_form(result.residual, [[[0, 0, 1]]])


@pytest.mark.simulator
@pytest.mark.parametrize('right,center', [(6, 1), (-6, 4)])
def test_signed_support(check, right, center):
    data = _inputs(1, 2, 1)
    data['pos'][0, :, 0] = [-2, 2]
    data['force'][0, :, 2] = [2, right]
    result = check(**data)
    _closed_form(result.center, [[[center, 0, 0]]])
    assert_array_equal(result.center_valid, True)


@pytest.mark.simulator
def test_couple_shear_empty(check):
    data = _inputs(7, 3, 3)
    data['group'] = [1, 0, 1]
    data['pos'][:] = [[1, 0, 0], [0, 0, 2], [-1, 0, 0]]
    data['force'][:] = [[0, 0, 3], [1, 2, 0], [0, 0, -3]]
    result = check(**data)
    assert_array_equal(result.count[0], [1, 2, 0])
    assert_array_equal(result.center_valid, False)
    assert_array_equal(result.residual[0], [[-4, 2, 0], [0, -6, 0], [0, 0, 0]])


@pytest.mark.simulator
def test_bad_channels(check):
    data = _inputs(7, 6, 3)
    data['group'] = [0, 1, -1, 99, 2, 1]
    data['valid'] = [True, True, True, False, True, True]
    data['force'][:] = [1, 2, 4]
    data['pos'][::2, 0, 1] = np.nan
    data['force'][1::2, 1, 0] = np.inf
    data['torque'][:, 2, 2] = -np.inf
    data['torque'][::3, 4, 0] = np.nan
    result = check(**data)
    assert_array_equal(result.count[0], [0, 2, 0])
    assert_array_equal(result.count[1], [1, 1, 1])


@pytest.mark.simulator
def test_tilted_plane(check):
    data = _inputs(2, 1, 1)
    data['quat'][1] = [.5, .5, .5, .5]
    data['force'][:] = [8, 2, 0]
    data['torque'][:] = [3, 4, -8]
    result = check(**data)
    assert_array_equal(result.center_valid[:, 0], [False, True])
    assert_array_equal(result.force[1, 0], [2, 0, 8])
    _closed_form(result.center[1, 0], [1, .5, 0])


@pytest.mark.simulator
@pytest.mark.parametrize('nenv', [1, 7, 129])
def test_dynamic_planes(check, nenv):
    data = _inputs(nenv, 6, 3)
    rng = np.random.default_rng(144 + nenv)
    for name in ('pos', 'origin', 'force', 'torque'):
        data[name][:] = rng.uniform(-.5, .5, data[name].shape)
    data['force'][..., 2] += 2
    quat = rng.uniform(-.25, .25, (nenv, 4))
    quat[:, 0] = 1
    data['quat'][:] = quat / np.linalg.norm(quat, axis=1, keepdims=True)
    data['group'] = (np.arange(nenv)[:, None] + np.arange(6)) % 3
    data['valid'] = rng.random((nenv, 6)) > .2
    data['valid'][-1] = True
    result = check(**data)
    assert_array_equal(result.count[-1], [2, 2, 2])


@pytest.mark.simulator
def test_no_channels(check):
    check(**_inputs(3, 0, 2))


@pytest.mark.simulator
@pytest.mark.parametrize('normal', [2.**-45, -2.**-20, 2.**42])
def test_nonzero_normal(check, normal):
    data = _inputs(1, 1, 1)
    data['pos'][:] = [2, -3, 0]
    data['force'][:] = [0, 0, normal]
    result = check(**data)
    assert_array_equal(result.center_valid, True)
    _closed_form(result.center, [[[2, -3, 0]]])


@pytest.mark.simulator
@pytest.mark.parametrize('enabled', [False, True])
def test_pure_torque(check, enabled):
    data = _inputs(7, 3, 3)
    data['valid'] = np.full((7, 3), enabled)
    data['torque'][:] = [[1, 2, 3], [4, 5, 6], [-1, 2, -3]]
    result = check(**data)
    assert_array_equal(result.center_valid, False)
    assert_array_equal(result.count[:, 0], 3 if enabled else 0)
    assert_array_equal(result.residual[0, 0], [4, 9, 6] if enabled else [0, 0, 0])


@pytest.mark.simulator
def test_translation_invariance(check):
    data = _inputs(2, 2, 1)
    data['origin'][1] = [16, -8, 32]
    data['pos'][:] = data['origin'][:, None] + [[2, 1, 0], [-1, 2, 3]]
    data['force'][:] = [[1, 0, 4], [0, 2, 3]]
    data['torque'][:] = [[-1, 2, 3], [2, -3, 1]]
    for field in check(**data):
        assert_array_equal(field[0], field[1])
