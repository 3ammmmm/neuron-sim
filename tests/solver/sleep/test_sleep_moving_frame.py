"""The same runtime inputs through NKI and trn2 instruction simulation.

Then closed-form and MuJoCo C checks of moving-frame sleep recovery.
"""

from dataclasses import replace
from pathlib import Path

import mujoco
import numpy as np
import pytest

from neuron_sim.solver.sleep.sleep_commit import reference as sleep_commit
from neuron_sim.solver.sleep.sleep_moving_frame import reference as frame
from neuron_sim.solver.sleep.sleep_moving_frame import reference as numpy_ref
from tests.support import compiled
from tests.support.chip_probe import resources


def _compiled(folder):
    compiler = compiled.fresh()
    compile_bir = compiler._compile_bir_to_neff

    def observe(graph, options, inputs):
        args = (*options.neuronx_cc_args, '--internal-print-after=coloring_allocator_sb')
        return compile_bir(graph, replace(options, neuronx_cc_args=args), inputs)

    compiler._compile_bir_to_neff = observe

    def launch(leaf, *args):
        path = folder / f'batch{len(list(folder.iterdir()))}'
        path.mkdir()
        neff, outputs = compiler.compile_trn2(leaf.function, *args, artifacts_dir=str(path), simulate_compiled=True)
        assert Path(neff).stat().st_size > 0
        stats = resources(path)
        assert 0 < stats['sbuf_bytes_per_partition'] <= 212984
        return outputs

    return launch


def _inputs(case):
    size = {'translation': 1, 'tail': 129}.get(case, 7)
    data = _case(np.float32, size)
    state = data['state']
    index = np.arange(size)
    data['xpos'][:, 0, 1] = [1, -2, .5]
    data['previous_qvel'][:, 0, :3] = [2, -4, 1]
    data['local_pos'][:, 0] = [1, 0, 0]
    data['local_pos'][:, 1] = [0, 2, -1]
    state.qacc_warmstart[:] = np.arange(state.qacc_warmstart.size).reshape(state.qvel.shape) + 1
    if case == 'rotation':
        data['xquat'][:, 0, 1] = [0, 0, 0, 1]
        data['local_quat'][:, 1] = [0, 1, 0, 0]
        data['local_qvel'][:, 0] = [.25, 0, 0, 0, .5, 0]
        data['angular_acceleration_limit'] = 20
    elif case == 'switch':
        data['support'][:, :2] = [[1, 1], [1, 0], [-1, 0], [2, 1], [0, 1], [0, 0], [1, 1]]
        data['previous_support'][4, 1] = 1
        data['previous_support'][6, :2] = 1
        data['xfrc_applied'][3, 0, 5] = 1
        data['local_pos'][:5] = np.nan
    elif case == 'acceleration':
        data['previous_qvel'][:, 0, 1] += index
        data['previous_qvel'][:, 0, 5] = index[::-1]
        data['angular_acceleration_limit'] = 7
    elif case == 'relative':
        data['local_qvel'][:, 1, 1] = index / 4
        data['local_qvel'][:, 0, 4] = -index[::-1] / 2
        data['local_qvel'][5, 1, :3] = [3e25, -4e25, 0]
        data['local_qvel'][2, 1, :3] = [3e-25, 4e-25, 0]
        data['linear_limit'] = np.linspace(1.05, 1.2, size, dtype=np.float32)
        data['angular_limit'] = 2.75
    elif case == 'mixed':
        state.sleeping[:, 1] = False
        state.sleeping[0, :2] = False
        state.sleeping[6, 1] = True
        data['xfrc_applied'][::2, 1, 4] = -1
        data['xfrc_applied'][:, 3, 0] = 2
        data['support'][:, 2:] = -1
        data['selected'][1::2, 0] = False
    elif case == 'empty':
        for key in ('xpos', 'xquat', 'previous_qvel'):
            data[key] = data[key][:, :0]
    elif case == 'tail':
        rng = np.random.default_rng(141)
        data['dt'] = np.linspace(.75, 1.25, size, dtype=np.float32)
        data['selected'][:, 1] = index % 3 != 0
        data['members'][1::2] = data['members'][1::2, ::-1].copy()
        data['support'][:] = (index[:, None] + np.arange(4) // 2) % 2
        data['previous_support'][:] = data['support']
        for name in ('local_qvel', 'local_pos', 'previous_qvel', 'xpos'):
            data[name][:] = rng.uniform(-.5, .5, data[name].shape)
        data['xquat'][:, :, 0] = [.5, -.5, .5, .5]
        data['xquat'][:, :, 1] = [.5, .5, .5, .5]
        data['xquat'][::2, :, 1] *= -1
        data['local_quat'][:] = [0, 0, 1, 0]
        data['angular_acceleration_limit'] = 4.125
        data['previous_support'][-1, 3] = -1
    return data


def _compare(got, expected, data):
    near = 0
    for field, names in ((expected.activity, ('linear_limit', 'angular_limit')),
                         (expected.acceleration, ('acceleration_limit', 'angular_acceleration_limit'))):
        for index, key in enumerate(names):
            limit = np.broadcast_to(data[key], (len(field),))[:, None]
            near += np.count_nonzero(abs(field[..., index] - limit) < 16 * np.finfo(np.float32).eps * (1 + limit))
    assert near == 0
    ratios = []
    for value, ref in zip((*got.state, *got[1:]), (*expected.state, *expected[1:]), strict=True):
        assert value.shape == ref.shape and value.dtype == ref.dtype
        if ref.dtype == np.float32:
            assert np.isfinite(value).all()
            ratio = abs(value.astype(float) - ref) / (16 * np.finfo(np.float32).eps * (1 + abs(ref.astype(float))))
            ratios.append((float(ratio.max()), int(np.unravel_index(ratio.argmax(), ratio.shape)[0])))
            assert ratio.max() <= 1, ratios
        else:
            np.testing.assert_array_equal(value, ref)
    retained = ~np.any(data['selected'][..., None] & data['members'], axis=1)
    for value, old in zip(got.state, data['state'], strict=True):
        np.testing.assert_array_equal(value[retained], old[retained])
    np.testing.assert_array_equal(got.state.qacc_warmstart, expected.state.qacc_warmstart)


@pytest.mark.parametrize('level', [pytest.param('nki', marks=pytest.mark.simulator),
                                   pytest.param('trn2', marks=pytest.mark.compiled)])
@pytest.mark.parametrize('case', ['translation', 'rotation', 'switch', 'acceleration', 'relative', 'mixed',
                                  'empty', 'tail'])
def test_recovery(level, case, tmp_path):
    from neuron_sim.solver.sleep.sleep_moving_frame import kernel

    data = _inputs(case)
    expected = numpy_ref.run(**data)
    got = kernel.run(**data, launch=_compiled(tmp_path) if level == 'trn2' else None)
    _compare(got, expected, data)
    if case == 'translation':
        np.testing.assert_array_equal(got.state.xpos[0, 0], [2, -2, .5])
        np.testing.assert_array_equal(got.state.qvel[0, 0], [2, -4, 1, 0, 0, 0])
        assert not got.wake.any()
    elif case == 'rotation':
        target = np.array([1.75, -4 - 2 * np.pi, 1, 0, -.5, 2 * np.pi])
        assert np.all(abs(got.state.qvel[:, 0] - target) <= 16 * np.finfo(np.float32).eps * (1 + abs(target)))
    elif case == 'switch':
        np.testing.assert_array_equal(got.reason[:, 0], [4, 20, 8, 44, 16, 0, 0])
        for value, old in zip(got.state[:3], data['state'][:3], strict=True):
            np.testing.assert_array_equal(value[:5], old[:5])
    elif case == 'relative':
        np.testing.assert_array_equal(got.wake[:, 0], [1, 0, 0, 0, 0, 1, 1])
        assert got.activity[2, 1, 0] > 0
    elif case == 'mixed':
        np.testing.assert_array_equal(got.reason[:, 0], [0, 0, 96, 0, 96, 0, 32])
        assert not got.first_awake[:6, 1].any()
        assert got.first_awake[6, :2].all()
    elif case == 'tail':
        assert got.reason[-1, 1] == numpy_ref.SWITCH


@pytest.fixture(params=[np.float32, np.float64])
def dtype(request):
    return request.param


def _case(dtype, nenv=1):
    shape = (nenv, 4)
    quat = np.zeros((*shape, 4), dtype)
    quat[..., 0] = 1
    state = sleep_commit.SleepState(np.full((*shape, 3), -3, dtype), quat, np.full((*shape, 6), 7, dtype),
                                    np.full((*shape, 6), 8, dtype), np.ones(shape, bool))
    return dict(state=state, members=np.tile([[1, 1, 0, 0], [0, 0, 1, 1]], (nenv, 1, 1)).astype(bool),
                selected=np.tile([True, False], (nenv, 1)), support=np.zeros(shape, np.int32),
                previous_support=np.zeros(shape, np.int32), xpos=np.zeros((nenv, 2, 2, 3), dtype),
                xquat=quat.copy().reshape(nenv, 2, 2, 4), previous_qvel=np.zeros((nenv, 2, 6), dtype),
                local_pos=np.zeros((*shape, 3), dtype), local_quat=quat.copy(), local_qvel=np.zeros_like(state.qvel),
                xfrc_applied=np.zeros_like(state.qvel), dt=0.5, linear_limit=1, angular_limit=2,
                acceleration_limit=3, angular_acceleration_limit=4)


def _check(actual, expected):
    expected = np.asarray(expected, np.float64)
    ratio = np.abs(actual.astype(np.float64) - expected) / ((1 + np.abs(expected)) * 16 * np.finfo(actual.dtype).eps)
    assert np.max(ratio) <= 1
    return np.max(ratio)


@pytest.mark.parametrize('speed', [0, -12, 32])
def test_constant_motion(dtype, speed):
    data = _case(dtype)
    data['local_pos'][0, :2] = [[1, 2, 3], [-1, 0, 4]]
    data['previous_qvel'][0, 0, 0] = speed
    for index in range(3):
        data['xpos'][0, 0, :, 0] = [index * speed / 2, (index + 1) * speed / 2]
        result = frame.run(**data)
        assert not result.reason.any() and not result.wake.any() and result.state.sleeping.all()
        assert not result.activity.any() and not result.acceleration.any()
        expected = data['local_pos'][0, :2] + [(index + 1) * speed / 2, 0, 0]
        np.testing.assert_array_equal(result.state.xpos[0, :2], expected)
        np.testing.assert_array_equal(result.state.qvel[0, :2], [[speed, 0, 0, 0, 0, 0]] * 2)
        data['state'] = result.state


@pytest.mark.parametrize('sign', [-1, 1])
def test_eccentric_spin(dtype, sign):
    data = _case(dtype)
    data['xquat'][0, 0, 1] = sign * np.array([1, 0, 0, 1]) / np.sqrt(2)
    data['local_pos'][0, 0] = [2, 0, 1]
    data['previous_qvel'][0, 0, 5] = np.pi
    result = frame.run(**data)
    assert not result.wake.any()
    _check(result.state.xpos[0, 0], [0, 2, 1])
    _check(result.state.qvel[0, 0], [-2 * np.pi, 0, 0, 0, 0, np.pi])
    _check(result.state.qvel[0, 1], [0, 0, 0, 0, 0, np.pi])


def test_pose_and_twist_c_reference(dtype):
    data = _case(dtype, 129)
    rng = np.random.default_rng(410)
    data['dt'] = np.linspace(0.75, 1.25, 129, dtype=dtype)
    data['selected'][:] = True
    for key in ('support', 'previous_support'):
        data[key][:, 2:] = 1
    for key in ('xpos', 'local_pos', 'local_qvel', 'previous_qvel'):
        data[key][:] = rng.uniform(-0.5, 0.5, data[key].shape)
    data['xquat'][:, :, 0] = [0.5, -0.5, 0.5, 0.5]
    data['xquat'][:, :, 1] = [0.5, 0.5, 0.5, 0.5]
    data['xquat'][::2, :, 1] *= -1
    data['local_quat'][:] = [0, 1, 0, 0]
    data.update(acceleration_limit=10, angular_acceleration_limit=10)
    result = frame.run(**data)
    assert not result.wake.any()
    assert all(field.dtype == dtype for field in (*result.state[:4], result.activity, result.acceleration))
    for env, body in np.ndindex(129, 4):
        ref = body // 2
        step = float(data['dt'][env])
        start, end = data['xpos'][env, ref].astype(float)
        before, current = data['xquat'][env, ref].astype(float)
        offset = data['local_pos'][env, body].astype(float)
        local = data['local_qvel'][env, body].astype(float).reshape(2, 3)
        pos, quat, rotvec = np.empty(3), np.empty(4), np.empty(3)
        mujoco.mju_mulPose(pos, quat, end, current, offset, data['local_quat'][env, body].astype(float))
        mujoco.mju_subQuat(rotvec, current, before)
        rotation = np.empty(9)
        mujoco.mju_quat2Mat(rotation, before)
        omega = rotation.reshape(3, 3) @ rotvec / step
        velocity = (end - start) / step
        mujoco.mju_quat2Mat(rotation, current)
        linear, angular = local @ rotation.reshape(3, 3).T
        twist = np.r_[velocity + np.cross(omega, pos - end) + linear, omega + angular]
        change = (np.r_[velocity, omega] - data['previous_qvel'][env, ref]) / step
        for field, expected in ((result.state.xpos, pos), (result.state.xquat, quat), (result.state.qvel, twist),
                                (result.activity, np.linalg.norm(local, axis=1)),
                                (result.acceleration, np.linalg.norm(change.reshape(2, 3), axis=1))):
            _check(field[env, body], expected)


def test_independent_island_selection(dtype):
    data = _case(dtype, 129)
    index = np.arange(129)
    data['selected'][:] = np.stack((index % 2 == 0, index % 3 == 0), axis=1)
    data['local_qvel'][:, 0, :2] = [0.75, 0.75]
    data['linear_limit'] = np.where(index % 5 == 0, 1.25, 1)
    data['xfrc_applied'][::4, 3, 4] = 1
    expected = np.zeros((129, 2), np.uint8)
    expected[(index % 2 == 0) & (index % 5 != 0), 0] = frame.RELATIVE
    expected[::12, 1] = frame.EXTERNAL
    result = frame.run(**data)
    np.testing.assert_array_equal(result.reason, expected)
    np.testing.assert_array_equal(result.wake, np.repeat(expected != 0, 2, axis=1))
    np.testing.assert_array_equal(result.state.sleeping, ~result.wake)
    untouched = np.repeat(~data['selected'], 2, axis=1)
    for actual, original in zip(result.state, data['state'], strict=True):
        np.testing.assert_array_equal(actual[untouched], original[untouched])


@pytest.mark.parametrize('angular', [False, True])
def test_support_acceleration(dtype, angular):
    data = _case(dtype)
    data['previous_qvel'][0, 0, 5 if angular else 0] = -3
    result = frame.run(**data)
    np.testing.assert_array_equal(result.acceleration[0, :2], [[0, 6] if angular else [6, 0]] * 2)
    np.testing.assert_array_equal(result.reason, [[frame.ACCELERATION, 0]])
    np.testing.assert_array_equal(result.first_awake, [[True, True, False, False]])
    assert not result.state.qvel[0, :2].any()


@pytest.mark.parametrize('slot, speed, wakes', [(0, 0.5, False), (0, 1.5, True), (3, 1.5, False), (3, 3, True)])
def test_relative_activity(dtype, slot, speed, wakes):
    data = _case(dtype)
    data['local_qvel'][0, 1, slot] = speed
    result = frame.run(**data)
    assert result.activity[0, 1, slot // 3] == speed
    assert result.state.qvel[0, 1, slot] == speed
    np.testing.assert_array_equal(result.reason, [[frame.RELATIVE if wakes else 0, 0]])
    np.testing.assert_array_equal(result.wake, [[wakes, wakes, False, False]])


@pytest.mark.parametrize('old, new, reason', [([0, 0], [1, 1], frame.SWITCH), ([0, 0], [-1, 0], frame.MISSING),
                                             ([0, 0], [0, 2], frame.MISSING), ([0, 1], [0, 1], frame.CONFLICT)])
def test_lost_reference_or_merge(dtype, old, new, reason):
    data = _case(dtype)
    data['previous_support'][0, :2] = old
    data['support'][0, :2] = new
    data['local_pos'].fill(np.nan)
    result = frame.run(**data)
    np.testing.assert_array_equal(result.reason, [[reason, 0]])
    np.testing.assert_array_equal(result.state.sleeping, [[False, False, True, True]])
    for actual, saved in zip(result.state[:3], data['state'][:3], strict=True):
        np.testing.assert_array_equal(actual, saved)
    assert not result.state.qacc_warmstart[0, :2].any()


def test_empty_support_table(dtype):
    data = _case(dtype)
    for key in ('xpos', 'xquat', 'previous_qvel'):
        data[key] = data[key][:, :0]
    np.testing.assert_array_equal(frame.run(**data).reason, [[frame.MISSING, 0]])


def test_mixed_merge(dtype):
    data = _case(dtype)
    data['state'].sleeping[0, 1] = False
    data['support'][0, 1] = -1
    result = frame.run(**data)
    np.testing.assert_array_equal(result.reason, [[frame.MIXED, 0]])
    np.testing.assert_array_equal(result.first_awake, [[True, False, False, False]])
    np.testing.assert_array_equal(result.wake, [[True, True, False, False]])
    np.testing.assert_array_equal(result.state.qvel[0, 1], [7] * 6)
    assert not result.state.qvel[0, 0].any()
    assert not result.state.qacc_warmstart[0, :2].any()


@pytest.mark.parametrize('slot', [0, 5])
def test_force_then_single_commit(dtype, slot):
    data = _case(dtype)
    data['xpos'][0, 0, 1, 0] = 2
    data['previous_qvel'][0, 0, 0] = 4
    data['xfrc_applied'][0, [1, 2], slot] = 8
    original = tuple(field.copy() for field in data['state'])
    result = frame.run(**data)
    np.testing.assert_array_equal(result.reason, [[frame.EXTERNAL, 0]])
    np.testing.assert_array_equal(result.first_awake, [[True, True, False, False]])
    for field, saved, actual in zip(data['state'], original, result.state, strict=True):
        np.testing.assert_array_equal(field, saved)
        np.testing.assert_array_equal(actual[:, 2:], saved[:, 2:])
    np.testing.assert_array_equal(result.state.xpos[0, :2], [[2, 0, 0]] * 2)
    np.testing.assert_array_equal(result.state.qvel[0, :2], [[4, 0, 0, 0, 0, 0]] * 2)
    committed = sleep_commit.run(result.state, np.zeros_like(result.state.qvel), data['xfrc_applied'],
                                 np.ones((1, 4), dtype), np.tile(np.eye(3, dtype=dtype), (1, 4, 1, 1)),
                                 data['dt'], wake=result.wake, active=result.wake, fixed=~result.wake,
                                 flags=np.zeros(1, np.int32))
    np.testing.assert_array_equal(committed.xpos[0, :2, 0], [4, 6 if slot == 0 else 4])
    assert committed.qvel[0, 1, slot] == (8 if slot == 0 else 4)
    if slot == 5:
        _check(committed.xquat[0, 1], [np.cos(1), 0, 0, np.sin(1)])
