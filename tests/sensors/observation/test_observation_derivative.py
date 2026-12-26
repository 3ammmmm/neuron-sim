"""Device updates versus independent float32 pose histories."""

from pathlib import Path

import numpy as np
import pytest
from numpy.testing import assert_array_equal

from neuron_sim.sensors.observation.observation_derivative.reference import observation_derivative
from neuron_sim.sensors.observation.observation_derivative.reference import observation_derivative as reference
from tests.support import compiled as compiled_support

CASES = ('initial', 'one', 'uneven', 'flip', 'half_x', 'half_y', 'half_z', 'world', 'gap', 'reset',
         'reset_missing', 'duplicate', 'backwards', 'nonfinite', 'scales', 'tiny_dt', 'tail')


def frames(case):
    count = 129 if case == 'tail' else 1 if case.startswith('half') else 7
    env = np.arange(count)
    episode = env - 2**48
    for step, stamp in enumerate((0., .5, 2., 2.75, 4.5)):
        time = (stamp * (1 + env % 5 / 8) - 1).astype('f')
        position = np.stack((time**2, -time + env.astype('f'), time / 4), axis=1)
        half = time * .35
        quat = np.stack((np.cos(half), np.sin(half), np.zeros_like(time), np.zeros_like(time)), axis=1)
        ids = 2**60 + env * 65537 + (20, 13, 17, 2, 3)[step]
        valid = np.ones(count, bool)
        if case == 'tiny_dt':
            time *= np.float32(2.**-140)
            position[:] = time[:, None]
            quat[:] = [1, 0, 0, 0]
        if case.startswith('half'):
            quat.fill(0)
            quat[:, 'wxyz'.index(case[-1]) if step else 0] = -1 if step else 1
        if case in ('flip', 'tail'):
            quat[(env + step) % 2 == 0] *= -3
        if case == 'world':
            quat[:] = ([1, 0, 0, 0], [0, 1, 0, 0], [0, 1, 0, -1], [1, -2, 3, 4], [3, 0, 1, -2])[step]
        if case == 'scales':
            quat[:] = np.array([1, -1, 1, 0], 'f') * np.array(
                [2.**-149, 2.**-126, 2.**-60, 0., 2.**60, 2.**125, np.finfo('f').max], 'f')[:, None]
        if step == 2:
            if case in ('reset', 'reset_missing', 'tail'):
                episode[::2] += 1
                time[::2] -= 10
            if case in ('gap', 'reset_missing', 'tail'):
                valid[::3] = False
            if case in ('duplicate', 'backwards'):
                time[::2] = (.5 * (1 + env[::2] % 5 / 8) - 1) - (case == 'backwards')
            if case in ('nonfinite', 'tail'):
                position[0, 2], position[1, 0] = np.nan, -np.inf
                quat[2, 3], quat[3, 0], quat[4] = np.inf, np.nan, 0
                time[5:7] = [np.nan, np.inf]
        yield (position, quat, time, ids, episode.copy()), valid
        if case == 'initial' or (step == 1 and (case == 'one' or case.startswith('half'))):
            break


def check(actual, expected, previous=None):
    for got, want in zip((*actual[:-1], *actual.state), (*expected[:-1], *expected.state), strict=True):
        assert got.shape == want.shape and got.dtype == want.dtype
        if want.dtype != np.float32:
            np.testing.assert_array_equal(got, want)
            continue
        error = abs(got.astype(np.float64) - want)
        ratio = error / ((1 + abs(want.astype(np.float64))) * 16 * np.finfo('f').eps)
        assert ratio.max() <= 1, 'float32 error bound exceeded'
    inactive = expected.order == 0
    for velocity in actual[:2]:
        np.testing.assert_array_equal(velocity[inactive].view('u4'), 0)
    for got, want in ((actual.state.pos, expected.state.pos), (actual.state.time, expected.state.time)):
        np.testing.assert_array_equal(got.view('u4'), want.view('u4'))
    if previous is not None:
        held = ~actual.accepted & (previous.episode_id == expected.state.episode_id)
        for current, old in zip(actual.state, previous, strict=True):
            assert current[held].tobytes() == old[held].tobytes()


def exercise(case, kernel):
    from neuron_sim.sensors.observation.observation_derivative import kernel as device
    from tests.support.kernel_contract_checks import simulator_only
    state = baseline = None
    for inputs, valid in frames(case):
        expected = reference(*inputs, baseline, valid=valid)
        arrays = (*inputs, valid, *(state or ()))
        saved = [array.copy() for array in arrays]
        with simulator_only():
            actual = device.observation_derivative(*inputs, state, valid=valid, kernel=kernel)
        check(actual, expected, state)
        for array, before in zip(arrays, saved, strict=True):
            np.testing.assert_array_equal(array, before, strict=True)
        state, baseline = actual.state, expected.state


@pytest.mark.simulator
@pytest.mark.parametrize('case', CASES)
def test_simulated(case):
    from neuron_sim.sensors.observation.observation_derivative import kernel as device
    exercise(case, device.build())


@pytest.mark.simulator
def test_wrong_extrapolation(monkeypatch):
    from neuron_sim.sensors.observation.observation_derivative import kernel as device
    original = device._math.emit_scale_add

    def wrong(cx, base, scalar, direction):
        if base.shape == (1, 3):
            scalar = cx.binary('neg', scalar)
        return original(cx, base, scalar, direction)

    monkeypatch.setattr(device._math, 'emit_scale_add', wrong)
    with pytest.raises(AssertionError, match='float32 error bound exceeded'):
        exercise('uneven', device.build())


@pytest.fixture(scope='module')
def compiled(tmp_path_factory):
    from neuron_sim.sensors.observation.observation_derivative import kernel as device
    compiler = compiled_support.fresh()
    kernel = device.build()

    def launch(*args):
        folder = str(tmp_path_factory.mktemp('derivative'))
        path, outputs = compiler.compile_trn2(kernel.function, *args, artifacts_dir=folder, simulate_compiled=True)
        size = Path(path).stat().st_size
        counts = compiler.instruction_counts(folder)
        assert size > 0 and counts['UNKNOWN(0xd4)'] == kernel.instructions['DMA']
        return outputs

    kernel.simulate_batch = launch
    return kernel


def _stack(records):
    return tuple(np.concatenate(fields) for fields in zip(*records, strict=True))


@pytest.fixture(scope='module')
def trajectories(compiled):
    """Co-batch independent short histories, keeping the 129-environment launch separate."""
    from neuron_sim.sensors.observation.observation_derivative import kernel as device
    results = {case: [] for case in CASES}
    separate = ('initial', 'half_x', 'tail')
    for cases in (('initial',), ('half_x',), tuple(case for case in CASES if case not in separate), ('tail',)):
        streams = {case: frames(case) for case in cases}
        states, baselines = {}, {}
        while True:
            current = {case: frame for case, stream in streams.items() if (frame := next(stream, None)) is not None}
            if not current:
                break
            inputs = _stack(frame[0] for frame in current.values())
            valid = np.concatenate([frame[1] for frame in current.values()])
            state = device.DerivativeState(*_stack(states[case] for case in current)) if states else None
            actual = device.observation_derivative(*inputs, state, valid=valid, kernel=compiled)
            start = 0
            for case, (args, mask) in current.items():
                region = slice(start, start + len(mask))
                expected = reference(*args, baselines.get(case), valid=mask)
                states[case] = device.DerivativeState(*(field[region] for field in actual.state))
                got = device.DerivativeResult(*(field[region] for field in actual[:-1]), states[case])
                results[case].append((got, expected))
                baselines[case] = expected.state
                start = region.stop
    return results


@pytest.mark.compiled
@pytest.mark.parametrize('case', CASES)
def test_compiled(case, trajectories):
    assert len(trajectories[case]) == len(list(frames(case)))
    previous = None
    for actual, expected in trajectories[case]:
        check(actual, expected, previous)
        previous = actual.state


@pytest.fixture(params=[np.float32, np.float64])
def dtype(request):
    return request.param


def _check(actual, expected, dtype):
    assert actual.dtype == dtype
    expected = np.asarray(expected, np.float64)
    assert actual.shape == expected.shape
    ratio = np.abs(actual.astype(np.float64) - expected) / ((1 + np.abs(expected)) * 16 * np.finfo(dtype).eps)
    assert np.all(ratio <= 1), ratio.max()


@pytest.mark.parametrize("accel", [0, 0.125])
@pytest.mark.parametrize("axis", [(0, 0, 1), (2, -3, 1)])
@pytest.mark.parametrize("flip", [False, True])
@pytest.mark.parametrize("last", [4, 4.5])
def test_trajectory(dtype, accel, axis, flip, last):
    axis = np.asarray(axis) / np.linalg.norm(axis)
    velocity = np.array([1, -2, 0.25])
    acceleration = accel * np.array([-2, 1, 3])
    state = None
    stamps = [0, 0.5, 1.75, 2.5, last]
    ids = [91, 8, 37, 22, 60]
    for step, stamp in enumerate(stamps):
        pos = velocity * stamp + acceleration * stamp**2 / 2
        half = (1.25 * stamp + accel * stamp**2 / 2) / 2
        quat = np.r_[np.cos(half), np.sin(half) * axis]
        if flip and step % 2:
            quat *= -3
        result = observation_derivative(pos[None].astype(dtype), quat[None].astype(dtype), np.array([stamp], dtype),
                                        np.array([ids[step]]), np.array([4]), state)
        state = result.state
        assert_array_equal(result.accepted, [True])
        assert_array_equal(result.order, [min(step, 2)])
        assert_array_equal(result.used_ids, [(ids[:step][::-1] + [-1, -1])[:2]])
        assert_array_equal(state.sample_id, [(ids[:step + 1][::-1] + [-1])[:2]])
        if not step:
            assert_array_equal(result.linvel, np.zeros((1, 3), dtype), strict=True)
            assert_array_equal(result.angvel, np.zeros((1, 3), dtype), strict=True)
        else:
            at = stamp / 2 if step == 1 else stamp
            _check(result.linvel, [velocity + acceleration * at], dtype)
            speed = 1.25 + accel * at
            if stamp == 4.5 and accel:
                speed -= np.pi * (1 + 2 / 2.75)
            _check(result.angvel, [axis * speed], dtype)


def test_resume_after_gap(dtype):
    state = None
    for step, stamp in enumerate([0, 1, 1, -1, 2, 4, 6]):
        pos = np.array([[stamp**2, -stamp, 0]], dtype)
        angle = stamp / 4
        quat = np.array([[np.cos(angle), 0, np.sin(angle), 0]], dtype)
        result = observation_derivative(pos, quat, np.array([stamp], dtype), np.array([step]),
                                        np.array([0]), state, valid=[step != 4])
        state = result.state
        if step in (2, 3, 4):
            assert_array_equal(result.accepted, [False])
            assert_array_equal(state.sample_id, [[1, 0]])
        if step >= 5:
            assert_array_equal(result.used_ids, [[1, 0]] if step == 5 else [[5, 1]])
            assert_array_equal(result.order, [2])
            _check(result.linvel, [[2 * stamp, -1, 0]], dtype)
            _check(result.angvel, [[0, 0.5, 0]], dtype)


@pytest.mark.parametrize("sign", [-1, 1])
def test_world_axes_and_half_turn(dtype, sign):
    state = None
    for step, quat in enumerate([[1, 0, 0, 0], [0, sign, 0, 0], [0, 1, 0, -1]]):
        result = observation_derivative(np.zeros((1, 3), dtype), np.array([quat], dtype),
                                        np.array([0 if step == 0 else 2 * step - 1], dtype),
                                        np.array([step]), np.array([0]), state)
        state = result.state
        assert_array_equal(result.linvel, np.zeros((1, 3), dtype), strict=True)
        target = [[0, 0, 0], [np.pi, 0, 0], [-2 * np.pi / 3, 5 * np.pi / 12, 0]][step]
        _check(result.angvel, [target], dtype)


@pytest.mark.parametrize("nenv", [1, 7, 129])
def test_async_history(dtype, nenv):
    envs = np.arange(nenv)
    episodes = np.zeros(nenv, np.int32)
    past = [[] for _ in envs]
    state = None
    for step in range(14):
        event = (envs + step) % 11
        reset = (event == 7) | (event == 10)
        episodes[reset] += 1
        time = (step - 20 * episodes + envs / 4).astype(dtype)
        ids = 10**10 + 200 * step + envs
        valid = (event != 3) & (event != 10)
        pos = np.column_stack([envs + step**2, -envs * step, 3 * step + envs]).astype(dtype)
        quat = np.tile(np.array([0.5, -0.5, 0.5, 0.5], dtype), (nenv, 1))
        quat[event == 4] = 0
        pos[(event == 5) & (envs % 2 == 0)] = np.nan
        time[event == 6] = np.inf
        quat[(event == 5) & (envs % 2 == 1)] = np.nan
        for env, samples in enumerate(past):
            if reset[env]:
                samples.clear()
            if samples and event[env] in (1, 2):
                time[env] = samples[-1][0] - (event[env] - 1)

        used = np.full((nenv, 2), -1, np.int64)
        stored = used.copy()
        times = np.zeros((nenv, 2), dtype)
        positions = np.zeros((nenv, 2, 3), dtype)
        rotations = np.zeros((nenv, 2, 4), dtype)
        accepted = np.zeros(nenv, bool)
        velocity = np.zeros((nenv, 3))
        for env, samples in enumerate(past):
            if event[env] in (0, 7, 8, 9) or (not samples and event[env] in (1, 2)):
                accepted[env] = True
                prior = samples[-2:][::-1]
                for slot, (_, identity, _) in enumerate(prior):
                    used[env, slot] = identity
                samples.append((time[env], ids[env], pos[env].copy()))
                if prior:
                    velocity[env] = [step + prior[0][0] - env / 4 + 20 * episodes[env], -env, 3]
                if len(prior) == 2:
                    velocity[env, 0] = 2 * step
            for slot, (stamp, identity, point) in enumerate(samples[-2:][::-1]):
                times[env, slot] = stamp
                stored[env, slot] = identity
                positions[env, slot] = point
                rotations[env, slot] = [0.5, -0.5, 0.5, 0.5]

        inputs = (pos, quat, time, ids, episodes, valid, *(state or ()))
        before = [field.copy() for field in inputs]
        with np.errstate(all="raise"):
            result = observation_derivative(pos, quat, time, ids, episodes, state, valid=valid)
        for field, original in zip(inputs, before, strict=True):
            assert_array_equal(field, original, strict=True)
        state = result.state
        assert_array_equal(result.accepted, accepted, strict=True)
        assert_array_equal(result.order, (used >= 0).sum(axis=1), strict=True)
        assert_array_equal(result.used_ids, used, strict=True)
        assert_array_equal(result.linvel, velocity.astype(dtype), strict=True)
        assert_array_equal(result.angvel, np.zeros_like(pos), strict=True)
        for field, expected in zip(state, (positions, rotations, times, stored, episodes), strict=True):
            assert_array_equal(field, expected, strict=True)
