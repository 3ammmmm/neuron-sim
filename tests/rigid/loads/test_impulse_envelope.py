"""Closed-form impulse balances and independent world-point transforms, then the same runtime schedules through NKI and compiled trn2 simulation.
"""

from pathlib import Path
from types import SimpleNamespace

import mujoco
import numpy as np
import pytest

from neuron_sim.rigid.loads.impulse_envelope.reference import ImpulseHistory, impulse_envelope
from tests.support import compiled as compiled_support


@pytest.fixture(params=[np.float64, np.float32])
def dtype(request):
    return request.param


def _case(dtype, nenv=1, count=1, knots=(0, 1), heights=(1, 1)):
    shape = (nenv, count)

    def table(values, axes=shape):
        return np.broadcast_to(np.asarray(values, dtype), axes + (len(values),)).copy()

    return dict(start=np.zeros(shape, dtype), stop=np.ones(shape, dtype),
                body_id=np.ones(shape, int), impulse=table([3, -2, 5]), local_pos=table([0, 0, 0]),
                knots=table(knots), heights=table(heights), xpos=np.zeros((nenv, 3, 3), dtype),
                xipos=np.zeros((nenv, 3, 3), dtype), xquat=table([1, 0, 0, 0], (nenv, 3)))


def _step(case, begin, end, history=None, **kwargs):
    nenv, _ = case['start'].shape
    dtype = case['impulse'].dtype
    return impulse_envelope(np.full(nenv, begin, dtype), np.full(nenv, end, dtype),
                            **case, history=history, **kwargs)


def reference_check(actual, expected, dtype):
    expected = np.asarray(expected, float)
    assert actual.shape == expected.shape and actual.dtype == dtype
    ratio = np.abs(actual.astype(float) - expected) / (16 * np.finfo(dtype).eps * (1 + abs(expected)))
    assert np.all(ratio <= 1), ratio.max()
    np.testing.assert_array_equal(actual[expected == 0], 0)


@pytest.mark.parametrize('knots, heights, begin, end, share', [
    ([0, 1], [3, 3], -1, 0, 0),
    ([0, 1], [3, 3], -0.25, 0.375, 0.375),
    ([0, 1], [3, 3], 1, 2, 0),
    ([0, 0.5, 1], [0, 7, 0], 0.25, 0.75, 0.75),
    ([0, 0.5, 1], [0, 7, 0], 0.75, 1.5, 0.125),
    ([0, 0.125, 0.375, 0.75, 1], [0, 2, 2, 0, 1], 0.0625, 0.875, 8 / 9),
    ([0, 0.25, 0.75, 1], [1, 0, 0, 2], 0.25, 0.75, 0),
])
def test_clipped_area(dtype, knots, heights, begin, end, share):
    case = _case(dtype, knots=knots, heights=heights)
    result = _step(case, begin, end)
    target = case['impulse'].astype(float)
    loads = np.zeros((1, 3, 6))
    loads[:, 1, :3] = target[:, 0] * share / (end - begin)
    reference_check(result.xfrc_applied, loads, dtype)
    reference_check(result.used, target * share, dtype)
    reference_check(result.remaining, target * (1 - share), dtype)


def test_short_pulse_outside_step_midpoint(dtype):
    case = _case(dtype, knots=[0, 0.25, 1], heights=[0, 4, 0])
    case['start'][:] = 2.125
    case['stop'][:] = 2.25
    result = _step(case, 2, 4)
    np.testing.assert_array_equal(result.xfrc_applied[:, 1, :3], case['impulse'][:, 0] / 2)
    np.testing.assert_array_equal(result.used, case['impulse'])
    np.testing.assert_array_equal(result.remaining, 0)


@pytest.mark.parametrize('heights, cumulative', [
    ([2, 2, 2], [0, 1/8, 1/2, 13/16, 1]),
    ([0, 1, 0], [0, 1/32, 1/2, 119/128, 1]),
    ([0, 2, 2], [0, 1/48, 1/3, 3/4, 1]),
])
def test_unequal_steps_conserve_impulse(dtype, heights, cumulative):
    case = _case(dtype, knots=[0, 0.5, 1], heights=heights)
    case['start'][:] = 2
    case['stop'][:] = 6
    times = [1, 2.5, 4, 5.25, 6]
    history = None
    total = np.zeros((1, 1, 3), dtype)
    target = case['impulse'].astype(float)
    for index, end in enumerate(times[1:], 1):
        begin = times[index - 1]
        result = _step(case, begin, end, history)
        history = result.history
        force = result.xfrc_applied[:, 1:2, :3]
        total += force * (end - begin)
        reference_check(force, target * (cumulative[index] - cumulative[index - 1]) / (end - begin), dtype)
        reference_check(result.used, target * cumulative[index], dtype)
        reference_check(result.remaining, target * (1 - cumulative[index]), dtype)
    reference_check(total, target, dtype)
    np.testing.assert_array_equal(result.used, target)
    np.testing.assert_array_equal(_step(case, 6, 7, history).xfrc_applied, 0)


def test_cross_multiple_knots_and_finish(dtype):
    case = _case(dtype, knots=[0, 0.125, 0.375, 0.75, 1], heights=[0, 2, 2, 0, 1])
    target = case['impulse'].astype(float)
    history = None
    total = np.zeros_like(case['impulse'])
    for begin, end, area, cumulative in [(0, 0.0625, 1, 1), (0.0625, 0.875, 32, 33), (0.875, 1, 3, 36)]:
        result = _step(case, begin, end, history)
        history = result.history
        delivered = result.xfrc_applied[:, 1:2, :3] * (end - begin)
        reference_check(delivered, target * area / 36, dtype)
        reference_check(result.used, target * cumulative / 36, dtype)
        reference_check(result.remaining, target * (36 - cumulative) / 36, dtype)
        total += delivered
    reference_check(total, target, dtype)


def test_replay_overlap_and_gap(dtype):
    case = _case(dtype)
    first = _step(case, 0, 0.375)
    saved = [field.copy() for field in first.history]
    replay = _step(case, 0, 0.375, first.history)
    np.testing.assert_array_equal(replay.xfrc_applied, 0)
    np.testing.assert_array_equal(replay.used, case['impulse'] * 0.375)
    older = _step(case, 0, 0.125, replay.history)
    np.testing.assert_array_equal(older.history.end, [0.375])
    overlap = _step(case, 0.25, 0.75, older.history)
    np.testing.assert_array_equal(overlap.xfrc_applied[:, 1, :3], case['impulse'][:, 0] * 0.75)
    final = _step(case, 0.875, 1, overlap.history)
    np.testing.assert_array_equal(final.remaining, case['impulse'] / 8)
    for field, original in zip(first.history, saved, strict=True):
        np.testing.assert_array_equal(field, original)


def test_cancel_and_partial_reset(dtype):
    case = _case(dtype, 3, 2)
    first = _step(case, 0, 0.25)
    cancel = np.array([[True, False], [False, True], [True, True]])
    second = _step(case, 0.25, 0.5, first.history, cancel=cancel)
    np.testing.assert_array_equal(second.history.cancelled, cancel)
    np.testing.assert_array_equal(first.history.cancelled, False)
    third = _step(case, [0.5, 0, 0.5], [1, 0.125, 1], second.history, reset_ids=[1])
    fraction = np.array([[0.25, 1], [0.125, 0.125], [0.25, 0.25]])
    np.testing.assert_array_equal(third.used, case['impulse'] * fraction[..., None])
    np.testing.assert_array_equal(third.remaining, case['impulse'] * (1 - fraction[..., None]))
    np.testing.assert_array_equal(third.xfrc_applied[:, 1, :3], [[3, -2, 5], [6, -4, 10], [0, 0, 0]])


def test_batched_moving_points(dtype):
    case = _case(dtype, 129, 5, [0, 0.5, 1], [0, 1, 0])
    case['body_id'][:] = [1, 2, 1, 0, 3]
    case['start'][:] = [0, 0.25, 0.125, 0, 0]
    case['stop'][:] = case['start'] + 1
    case['heights'][:, 1] = [1, 1, 1]
    rng = np.random.default_rng(70)
    for name in ('xpos', 'xipos', 'impulse', 'local_pos'):
        case[name][:] = rng.uniform(-0.5, 0.5, case[name].shape)
    case['local_pos'][:, 3:] = np.nan
    history = None
    begin = np.zeros(129)
    for end in (0.375 + (np.arange(129) % 4) / 8, np.full(129, 1.25)):
        quat = rng.normal(size=case['xquat'].shape)
        case['xquat'][:] = quat / np.linalg.norm(quat, axis=-1, keepdims=True)
        result = _step(case, begin, end, history)
        history = result.history
        expected = np.zeros((129, 3, 6))
        used = np.zeros((129, 5, 3))
        for row, slot in np.ndindex(129, 3):
            body = case['body_id'][row, slot]
            phase = np.clip(np.array([begin[row], end[row]]) - case['start'][row, slot], 0, 1)
            if slot != 1:
                phase = np.where(phase <= 0.5, 2 * phase**2, 1 - 2 * (1 - phase)**2)
            impulse = case['impulse'][row, slot].astype(float)
            used[row, slot] = impulse * phase[1]
            force = impulse * (phase[1] - phase[0]) / (end[row] - begin[row])
            matrix = np.empty(9)
            mujoco.mju_quat2Mat(matrix, case['xquat'][row, body].astype(float))
            point = case['xpos'][row, body] + matrix.reshape(3, 3) @ case['local_pos'][row, slot]
            expected[row, body, :3] += force
            expected[row, body, 3:] += np.cross(point - case['xipos'][row, body], force)
        reference_check(result.xfrc_applied, expected, dtype)
        reference_check(result.used, used, dtype)
        reference_check(result.remaining, case['impulse'].astype(float) - used, dtype)
        begin = end


@pytest.mark.parametrize('begin,end,start,stop', [
    (0, 0, 0, 1), (1, 0, 0, 1), (np.nan, 1, 0, 1), (0, np.inf, 0, 1),
    (0, 1, 1, 1), (0, 1, 2, 1), (0, 1, -np.inf, 1), (0, 1, 0, np.nan),
])
def test_bad_times(dtype, begin, end, start, stop):
    case = _case(dtype)
    case['start'][:] = start
    case['stop'][:] = stop
    with pytest.raises(ValueError, match='intervals'):
        _step(case, begin, end)


@pytest.mark.parametrize('knots, heights', [
    ([0, 0, 1], [1, 2, 1]), ([0, 0.75], [1, 1]), ([0, 1], [0, 0]),
    ([0, 1], [2, -1]), ([0, 1], [1, np.nan]), ([0, np.inf, 1], [1, 1, 1]),
])
def test_bad_envelope(dtype, knots, heights):
    with pytest.raises(ValueError):
        _step(_case(dtype, knots=knots, heights=heights), 0, 1)


def _launch(kernel, fields, level, folder):
    nenv = len(fields['step_start'])
    if level == 'trn2':
        compiler = compiled_support.fresh()
    chunks = []
    for batch, args in enumerate(kernel.batches(SimpleNamespace(nenv=nenv, **fields))):
        if level == 'nki':
            outputs = kernel.simulate_batch(*args)
        else:
            artifacts = folder / str(batch)
            artifacts.mkdir(parents=True)
            neff, outputs = compiler.compile_trn2(kernel.function, *args, artifacts_dir=str(artifacts),
                                                  simulate_compiled=True)
            assert neff and Path(neff).stat().st_size > 0
        chunks.append([array.reshape(128 * kernel.G, -1) for array in outputs])
    assert len(chunks) == (nenv + 128 * kernel.G - 1) // (128 * kernel.G)
    return {name: np.concatenate(parts)[:nenv] for name, parts in zip(kernel.writes, zip(*chunks, strict=True),
                                                                     strict=True)}


def _inputs(nenv):
    rng = np.random.default_rng(170)

    def batch(values, dtype=np.float32):
        return np.broadcast_to(np.asarray(values, dtype), (nenv, *np.shape(values))).copy()

    quat = rng.normal(size=(nenv, 3, 4)).astype(np.float32)
    quat /= np.linalg.norm(quat, axis=-1, keepdims=True)
    return dict(start=batch([0, .125, .25]), stop=batch([1, .875, 1.25]), body_id=batch([1, 1, 2], np.int32),
                impulse=batch([[1, -2, 3], [-1, 2, -2.5], [.5, .3, -.7]]),
                local_pos=rng.uniform(-.6, .6, (nenv, 3, 3)).astype(np.float32),
                knots=batch([[0, .15, .35, 1], [0, .5, .75, 1], [0, .25, .9, 1]]),
                heights=batch([[0, 4, 0, 1], [2, 0, 3, 0], [1, 2, 0, 0]]),
                xpos=rng.normal(size=(nenv, 3, 3)).astype(np.float32), xquat=quat,
                xipos=rng.normal(size=(nenv, 3, 3)).astype(np.float32))


def kernel_check(actual, expected, data, history, controls, step):
    reference = dict(expected.history._asdict(), xfrc_applied=expected.xfrc_applied,
                     used=expected.used, remaining=expected.remaining)
    magnitude = np.zeros_like(expected.xfrc_applied, dtype=float)
    for slot in range(data['body_id'].shape[1]):
        ids = np.zeros_like(data['body_id'])
        ids[:, slot] = data['body_id'][:, slot]
        single = impulse_envelope(**dict(data, body_id=ids), history=history, **controls)
        magnitude += abs(single.xfrc_applied.astype(float))
    for name, value in reference.items():
        result = actual[name].reshape(value.shape)
        actual[name] = result
        if value.dtype == bool:
            assert result.dtype == np.int32
            np.testing.assert_array_equal(result, value, err_msg=name)
            continue
        assert result.dtype == value.dtype == np.float32
        assert np.isfinite(result).all()
        scale = abs(value.astype(float))
        rounds = 1
        if name == 'xfrc_applied':
            scale = magnitude
            np.testing.assert_array_equal(result[scale == 0], 0)
        elif name == 'remaining':
            scale = abs(data['impulse'].astype(float)) + abs(expected.used.astype(float))
            rounds = step + 1
        elif name == 'end':
            np.testing.assert_array_equal(result, value)
        elif name == 'fraction':
            fixed = (value == 0) | (value == 1)
            np.testing.assert_array_equal(result[fixed], value[fixed])
        error = abs(result.astype(float) - value)
        ratio = error / (16 * np.finfo(np.float32).eps * rounds * (scale + 1))
        assert ratio.max() <= 1, (name, np.unravel_index(ratio.argmax(), ratio.shape))
    np.testing.assert_array_equal(actual['remaining'], data['impulse'] - actual['used'])
    np.testing.assert_array_equal(actual['used'], data['impulse'] * actual['fraction'][..., None])


@pytest.mark.simulator
@pytest.mark.parametrize('level', ['nki', pytest.param('trn2', marks=pytest.mark.compiled)])
@pytest.mark.parametrize(('case', 'nenv', 'times'), [
    ('breakpoints', 1, [(0, .75)]),
    ('linear', 7, [(.25, .75)]),
    ('unequal', 7, [(0, .125), (.125, .625), (.625, 1.5)]),
    ('short', 1, [(0, 1)]),
    ('overlap', 7, [(0, .625)]),
    ('cancel', 7, [(0, .25), (.25, .75), (.75, 1.5)]),
    ('replay_gap', 1, [(0, .25), (0, .25), (.5, 1.5)]),
    ('reset', 7, [(0, .625), (.125, .875)]),
    ('invalid', 7, [(0, 1.25)]),
    ('tail', 129, [(0, .5)]),
])
def test_impulse_envelope(level, case, nenv, times, tmp_path):
    from neuron_sim.rigid.loads.impulse_envelope import kernel as device

    data = _inputs(nenv)
    if case == 'linear':
        for name in ('start', 'stop', 'body_id', 'impulse', 'local_pos', 'knots', 'heights'):
            data[name] = data[name][:, :1]
        for name in ('knots', 'heights'):
            data[name] = data[name][..., [0, -1]]
    elif case == 'short':
        data['start'][:] = [.03, .6, .99]
        data['stop'][:] = [.031, .602, .991]
    elif case == 'overlap':
        data['body_id'][:] = 2
        data['xpos'][:, 1] = np.nan
    elif case == 'invalid':
        data['body_id'][:] = [0, -1, 3]
    elif case == 'tail':
        rows = np.arange(nenv)
        data['body_id'][:, 0] = rows % 3
        data['heights'][:, 1, 2] += rows / 64
        data['knots'][:, 0, 1] += rows / 1024
    shape = data['body_id'].shape
    kernel = device.build(nbody=data['xpos'].shape[1], nevent=shape[1], nknot=data['knots'].shape[2])
    history = None
    state = dict(end=np.full(nenv, -np.inf, np.float32), fraction=np.zeros(shape, np.float32),
                 cancelled=np.zeros(shape, bool), missed=np.zeros(shape, bool))
    for step, (begin, end) in enumerate(times):
        data.update(step_start=np.full(nenv, begin, np.float32), step_stop=np.full(nenv, end, np.float32))
        reset = np.zeros(nenv, bool)
        cancel = np.zeros(shape, bool)
        if case == 'tail':
            data['step_start'] += rows / 2048
            data['step_stop'] += rows / 512
            cancel[::5, 2] = True
        elif case == 'cancel' and step == 1:
            cancel[::2, 0] = True
            cancel[1::2, 1:] = True
        elif case == 'reset':
            if step == 0:
                cancel[:, 0] = True
            else:
                reset[::2] = True
                data['body_id'][reset] = [2, 1, 1]
                data['knots'][reset, 0] = [0, .25, .5, 1]
                data['heights'][reset, 0] = [1, 3, 5, 0]
                data['start'][reset, 0] = .125
                cancel[reset, 2] = True
        if step:
            data['xquat'] = np.roll(data['xquat'], 1, axis=-1)
        controls = dict(cancel=cancel, reset_ids=np.flatnonzero(reset))
        actual = _launch(kernel, dict(data, **state, cancel=cancel, reset=reset), level, tmp_path / str(step))
        expected = impulse_envelope(**data, history=history, **controls)
        kernel_check(actual, expected, data, history, controls, step)
        frozen = (actual['cancelled'] == 1) & ~reset[:, None]
        if case == 'replay_gap' and step == 1:
            frozen[:] = True
            np.testing.assert_array_equal(actual['xfrc_applied'], 0)
        np.testing.assert_array_equal(actual['fraction'][frozen], state['fraction'][frozen])
        if case == 'linear':
            np.testing.assert_array_less(abs(actual['fraction'] - .5), 16 * np.finfo(np.float32).eps * 1.5)
        history = expected.history
        state = {name: actual[name] for name in ImpulseHistory._fields}
