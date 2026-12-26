from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from neuron_sim.io.randomization.env_random_stream.reference import env_random_stream
from neuron_sim.sensors.models.sensor_availability.reference import AvailabilityState, sensor_availability
from tests.support import compiled


@pytest.fixture(params=[np.float32, np.float64])
def dtype(request):
    return request.param


def _config(nenv):
    return dict(groups=[1, 0, 1, 2, 3], priority=[[2, 4, 1], [0, 3, 4], [3, 1, 2]],
                probability=[0.375, 0.625, 0.25, 0.5], bounds=[[2, 5], [1, 3], [1, 1], [3, 7]],
                recovery=[0, 2, 1, 3], seed=731, channel=91, env_ids=np.arange(nenv) * 17 + 5,
                episodes=np.arange(nenv) % 5)


def _reference_check(actual, expected):
    for field, reference in zip((*actual[:-1], *actual.state), expected, strict=True):
        np.testing.assert_array_equal(field, reference, strict=True)


@pytest.mark.parametrize('nenv', [1, 7, 129])
def test_deadlines(dtype, nenv):
    config = _config(nenv)
    frames = 23
    identities = config['env_ids']
    episodes = config['episodes']
    tape = np.empty((nenv, frames, 4, 2), np.uint32)
    order = np.arange(nenv)
    age = np.zeros(nenv, int)
    end = np.full((nenv, 4), -10)
    last = np.tile(np.array(config['priority'])[:, 0], (nenv, 1))
    state = None
    near = trials = 0
    for frame in range(frames):
        permutation = np.random.default_rng(42 + frame).permutation(nenv)
        order = order[permutation]
        if state is not None:
            state = AvailabilityState(*(field[permutation] for field in state))
        reset = (np.arange(nenv) + frame) % 11 == 0
        if frame in (5, 6):
            reset[-1] = True
        episodes[reset] += 1
        refresh = reset | (frame == 0)
        age[refresh] = 0
        end[refresh] = -10
        last[refresh] = np.array(config['priority'])[:, 0]
        words, _, _ = env_random_stream(731, identities[refresh], episodes[refresh], 91,
                                        np.zeros(refresh.sum(), np.uint64), size=frames * 8)
        tape[refresh] = words.reshape(refresh.sum(), frames, 4, 2)
        obs = (np.arange(nenv * 5).reshape(nenv, 5) / 7 - frame).astype(dtype)
        obs[frame % nenv, frame % 5] = np.nan
        phase = np.zeros((nenv, 4), np.int8)
        remaining = np.zeros((nenv, 4), np.int64)
        duration = np.zeros_like(remaining)
        source = np.full_like(last, -1)
        reading = np.zeros(last.shape, dtype)
        for row in range(nenv):
            for group, wait in enumerate(config['recovery']):
                trial, length = map(int, tape[row, age[row], group])
                eligible = frame > end[row, group] + wait
                threshold = config['probability'][group]
                if eligible and dtype == np.float32:
                    trials += 1
                    near += int(abs((trial >> 8) / 2**24 - threshold) < 16 * 2**-23 * (threshold + 1))
                if eligible and trial < threshold * 2**32:
                    low, high = config['bounds'][group]
                    duration[row, group] = low + length * (high - low + 1) // 2**32
                    end[row, group] = frame + duration[row, group]
                left = end[row, group] - frame
                if left > 0:
                    phase[row, group] = 1
                    remaining[row, group] = left
                elif left + wait > 0:
                    phase[row, group] = 2
                    remaining[row, group] = left + wait
            for output, route in enumerate(config['priority']):
                for index in route:
                    if not phase[row, config['groups'][index]] and np.isfinite(obs[row, index]):
                        source[row, output] = index
                        reading[row, output] = obs[row, index]
                        break
        age += 1
        expected = (reading, source, source >= 0, source != last, duration, phase, remaining,
                    (age * 8).astype(np.uint64), source)
        args = dict(config, env_ids=identities[order], episodes=episodes[order])
        actual = sensor_availability(obs[order], state=state, reset=reset[order], **args)
        _reference_check(actual, [field[order] for field in expected])
        last = source
        state = actual.state
    if dtype == np.float32:
        assert near * 100 <= trials


@pytest.mark.parametrize('length,wait', [(1, 0), (1, 3), (4, 0), (3, 2)])
def test_synchronous_return(dtype, length, wait):
    config = _config(1)
    config['probability'] = [0, 1, 0, 0]
    config['bounds'][1] = [length, length]
    config['recovery'][1] = wait
    state = None
    for frame in range(length + wait + 2):
        result = sensor_availability(np.array([[11, 12, 13, 14, 15]], dtype), state=state, **config)
        state = result.state
        returned = frame == length + wait
        changed = frame in (0, length + wait, length + wait + 1)
        np.testing.assert_array_equal(result.source, [[2, 0, 3]] if returned else [[4, 3, 3]])
        np.testing.assert_array_equal(result.observation, [[13, 11, 14]] if returned else [[15, 14, 14]])
        np.testing.assert_array_equal(result.switched, [[changed, changed, False]])
        assert result.duration[0, 1] == (length if frame in (0, length + wait + 1) else 0)
        assert state.phase[0, 1] == (2 if length <= frame < length + wait else int(not returned))


@pytest.mark.parametrize('unavailable,chosen', [((), 2), ((1,), 4), ((1, 3), 1), ((1, 3, 0), -1)])
def test_priority_and_poison(dtype, unavailable, chosen):
    config = _config(1)
    config['probability'] = [int(group in unavailable) for group in range(4)]
    config['priority'] = [[2, 4, 1]]
    finite = sensor_availability(np.array([[10, 11, 12, 13, 14]], dtype), **config)
    assert finite.source.item() == chosen
    assert finite.observation.item() == (10 + chosen if chosen >= 0 else 0)
    obs = np.array([[np.nan, -np.inf, np.inf, np.nan, np.nan]], dtype)
    if chosen >= 0:
        obs[0, chosen] = -7.25
    with np.errstate(all='raise'):
        result = sensor_availability(obs, **config)
    assert result.source.item() == chosen
    assert result.valid.item() == (chosen >= 0)
    assert result.observation.item() == (-7.25 if chosen >= 0 else 0)


def test_loss_and_reacquisition(dtype):
    config = _config(1)
    config['probability'] = [1] * 4
    config['bounds'] = [[2, 2]] * 4
    config['recovery'] = [0] * 4
    state = None
    for frame in range(3):
        result = sensor_availability(np.ones((1, 5), dtype), state=state, **config)
        state = result.state
        np.testing.assert_array_equal(result.valid, frame == 2)
        np.testing.assert_array_equal(result.switched, frame != 1)
        np.testing.assert_array_equal(result.source, [[2, 0, 3]] if frame == 2 else -1)
        np.testing.assert_array_equal(result.observation, int(frame == 2))


@pytest.mark.parametrize('count', [2**32 - 1, 2**48 + 19, 2**64 - 4])
def test_counter_replay(dtype, count):
    config = _config(7)
    config['probability'] = [1] * 4
    config['bounds'] = [[1, 2**32]] * 4
    obs = np.arange(35, dtype=dtype).reshape(7, 5)
    state = AvailabilityState(np.zeros((7, 4), np.int8), np.zeros((7, 4), np.int64),
                              np.full(7, count, np.uint64), np.zeros((7, 3), np.intp))
    reset = np.arange(7) == 4
    for field in (*state, obs, reset):
        field.flags.writeable = False
    counts = np.where(reset, np.uint64(0), state.counts)
    words, _, _ = env_random_stream(731, config['env_ids'], config['episodes'], 91, counts, size=8)
    result = sensor_availability(obs, state=state, reset=reset, **config)
    np.testing.assert_array_equal(result.duration, words[:, 1::2].astype(np.int64) + 1)
    np.testing.assert_array_equal(result.state.counts, counts + np.uint64(8))
    replay = sensor_availability(obs, state=state, reset=reset, **config)
    _reference_check(replay, (*result[:-1], *result.state))


def _model(case):
    model = SimpleNamespace(groups=[1, 0, 1, 2, 0], priority=[[2, 4, 3], [0, 3, 1], [1, 2, 3]],
                            probability=[0., 1., 0.], bounds=[[1, 1], [2, 2], [1, 1]], recovery=[0, 2, 0])
    if case in ('random', 'tail', 'reset'):
        model.probability = [.375, .625, .25]
        model.bounds = [[2, 5], [1, 3], [3, 9]]
    if case == 'all':
        model.probability = [1., 1., 1.]
    if case in ('bad', 'equal'):
        model.probability = [0., 0., 0.]
    if case == 'wide':
        model.probability = [1., 1., 1.]
        model.bounds = [[1, 2**32], [2**24 + 1, 2**32 - 7], [2**32, 2**32]]
    return model


def _frame(kernel, data, folder):
    from tests.support import kernel_contract_checks as _testing

    if folder is None:
        with _testing.simulator_only():
            return kernel.simulate(data)
    compiler = compiled.fresh()
    folder.mkdir()
    batches = []
    for index, batch in enumerate(kernel.batches(data)):
        target = folder / str(index)
        target.mkdir()
        neff, result = compiler.compile_trn2(kernel.function, *batch, artifacts_dir=str(target), simulate_compiled=True)
        assert Path(neff).stat().st_size > 0
        batches.append(result)
    fields = {}
    for name, parts in zip(kernel.writes, zip(*batches, strict=True), strict=True):
        host = getattr(data, name)
        raw = np.concatenate(parts).reshape(-1, *host.shape[1:])[:data.nenv]
        fields[name] = raw.astype(host.dtype)
        np.testing.assert_array_equal(raw, fields[name], err_msg=name)
    return data.replace(**fields)


def _kernel_check(actual, expected):
    def limbs(value):
        return np.stack((value % 65536, value // 65536), axis=-1).astype(np.int32)

    state = expected.state
    fields = dict(reading=expected.observation, source=expected.source, valid=expected.valid,
                  switched=expected.switched, duration=limbs(expected.duration), phase=state.phase,
                  remaining=limbs(state.remaining), counts=state.counts.view('<u2').reshape(-1, 4))
    for name, reference in fields.items():
        np.testing.assert_array_equal(getattr(actual, name), reference, strict=True, err_msg=name)


@pytest.mark.simulator
@pytest.mark.parametrize('level', ['nki', pytest.param('compiler', marks=pytest.mark.compiled)])
@pytest.mark.parametrize('case,nenv,frames', [
    ('cycle', 1, 6), ('all', 7, 4), ('random', 7, 4), ('reset', 7, 4),
    ('bad', 7, 2), ('equal', 7, 2), ('wide', 7, 2), ('tail', 129, 2),
])
def test_frames(case, nenv, frames, level, tmp_path):
    from neuron_sim.sensors.models.sensor_availability import kernel as device

    model = _model(case)
    kernel = device.build(model)
    rows = np.arange(nenv)
    stream = dict(seed=731, channel=91, env_ids=rows * 17 + 5, episodes=rows % 5)
    size = len(model.probability)
    counts = np.zeros(nenv, np.uint64)
    if case == 'wide':
        counts[:3] = [2**64 - 2, 2**32 - 4, 65535]
    reference = AvailabilityState(np.zeros((nenv, size), np.int8), np.zeros((nenv, size), np.int64), counts,
                                  np.tile(np.array(model.priority)[:, 0], (nenv, 1)))
    state = None
    near = trials = 0
    for frame in range(frames):
        obs = (np.arange(nenv * 5, dtype=np.float32).reshape(nenv, 5) - 7.5) * (frame + 1)
        if case == 'bad':
            obs[::2, 2] = np.nan
            obs[1::2, 4] = -np.inf
            obs[:, 3] = np.inf
            obs[0, :] = np.nan
        if case == 'equal':
            obs.fill(42.)
            obs[::2, frame * 2] = np.nan
        reset = (rows % 2 == 0) & (case == 'reset') & (frame == 2)
        stream['episodes'][reset] += 1
        words, unit, _ = env_random_stream(**stream, counts=np.where(reset, 0, counts),
                                           size=2 * size, dtype=np.float32)
        probability = np.array(model.probability, np.float32)
        active = (reference.phase == 0) | reset[:, None]
        near += np.count_nonzero(active & (abs(unit[:, ::2] - probability) < 16 * np.finfo(np.float32).eps
                                           * (probability + 1)))
        trials += np.count_nonzero(active)
        expected = sensor_availability(obs, **vars(model), **stream, state=reference, reset=reset)
        data = device.bind(model, obs, words, reset, state)
        if frame == 0:
            data = data.replace(counts=counts.view('<u2').reshape(nenv, 4))
        actual = _frame(kernel, data, tmp_path / str(frame) if level == 'compiler' else None)
        _kernel_check(actual, expected)
        if case == 'equal':
            with pytest.raises(AssertionError, match='source'):
                _kernel_check(actual.replace(source=np.roll(actual.source, 1, axis=1)), expected)
        state, reference = actual, expected.state
        counts = actual.counts.view('<u8').reshape(nenv)
    assert near * 100 <= trials
