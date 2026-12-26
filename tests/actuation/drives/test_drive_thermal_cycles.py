"""Compare both NKI execution levels with independent float32 history feedback.

Hand-counted excursions and a scalar, per-slot reference trajectory.
"""

from pathlib import Path

import numpy as np
import pytest

from neuron_sim.actuation.drives.drive_thermal_cycles import reference as numpy_ref
from neuron_sim.actuation.drives.drive_thermal_cycles.reference import run
from tests.support import compiled

DAMAGE = ((0, 0), (10, .125), (20, .5))
CURRENT = ((0, 1), (.5, .75), (1, 0))
BOUND = 16 * float(np.finfo(np.float32).eps)


def _launch(kernel, fields, level, folder):
    from neuron_sim.actuation.drives.drive_thermal_cycles import kernel as cycles

    batches = []
    if level == 'trn2':
        compiler = compiled.fresh()
    for index, args in enumerate(kernel.batches(fields)):
        if level == 'nki':
            outputs = kernel.simulate_batch(*args)
        else:
            artifacts = folder / str(index)
            artifacts.mkdir(parents=True)
            neff, outputs = compiler.compile_trn2(kernel.function, *args, artifacts_dir=str(artifacts),
                                                  simulate_compiled=True)
            assert neff and Path(neff).stat().st_size
        for name, array in zip(kernel.writes, outputs, strict=True):
            if name in ('initialized', 'reversal'):
                assert array.dtype == np.int32 and np.isin(array, [0, 1]).all()
            elif name == 'trend':
                assert array.dtype == np.int32 and np.isin(array, [-1, 0, 1]).all()
            elif name == 'reversals':
                assert array.dtype == np.int32 and np.all((array >= 0) & (array < 65536))
        batches.append(outputs)
    return cycles.unpack(batches, fields.nenv)


def _check(actual, expected, previous, active, wear, limits):
    reference = expected._asdict()
    reference.update(reference.pop('history')._asdict())
    assert actual.keys() == reference.keys()
    for name, target in reference.items():
        value = actual[name]
        assert value.shape == target.shape and value.dtype == target.dtype
        if name not in ('increment', 'damage', 'current_ratio'):
            np.testing.assert_array_equal(value, target, strict=True)
            continue
        error = np.abs(value.astype(float) - target)
        ratio = error / (BOUND * (np.abs(target.astype(float)) + 1))
        worst = np.unravel_index(ratio.argmax(), ratio.shape)
        assert ratio.max() <= 1, (name, worst, value[worst], target[worst])
        if name == 'increment':
            fixed = ~expected.reversal | (expected.temperature_range >= wear[-1][0])
        elif name == 'current_ratio':
            fixed = (expected.history.damage == 0) | (expected.history.damage >= limits[-1][0])
        else:
            fixed = target == 0
        assert value[fixed].tobytes() == target[fixed].tobytes()
    if previous is not None:
        for name, before in previous._asdict().items():
            assert actual[name][~active].tobytes() == before[~active].tobytes()


@pytest.mark.parametrize('level', [pytest.param('nki', marks=pytest.mark.simulator),
                                   pytest.param('trn2', marks=pytest.mark.compiled)])
@pytest.mark.parametrize(('case', 'nenv', 'samples'), [
    ('seed', 1, [20, 31]), ('plateau', 37, [40, 39]), ('repeated', 1, [39, 41, 30]),
    ('switch', 7, [39, 42]), ('retain', 7, [88]), ('clear', 7, [77]), ('tail', 129, [None, None]),
])
def test_cycles(level, case, nenv, samples, tmp_path):
    from neuron_sim.actuation.drives.drive_thermal_cycles import kernel as cycles

    rng = np.random.default_rng(187)
    shape = (nenv, 3)
    wear, limits = DAMAGE, CURRENT
    old = numpy_ref.CycleHistory(np.ones(shape, bool), np.full(shape, 40, np.float32), np.ones(shape, np.int8),
                                 np.tile(np.array([20, 25, 35], np.float32), (nenv, 1)),
                                 np.tile(np.array([65535, 2**32 - 1, 2**48 - 1], np.int64), (nenv, 1)),
                                 np.tile(np.array([.125, .375, .9375], np.float32), (nenv, 1)))
    options = {}
    if case == 'seed':
        old = None
    elif case in ('retain', 'clear'):
        options = dict(selected=np.arange(nenv) != 1, enabled=[True, False, True],
                       reset=np.arange(nenv) != 2, preserve_history=case == 'retain')
    elif case == 'tail':
        wear = ((0, 0), (7, .017), (19, .041), (53, .097))
        limits = ((0, 1), (1.13, .16))
        old.temperature[:] = rng.uniform(-10, 80, shape)
        old.trend[:] = rng.choice([-1, 0, 1], shape)
        old.initialized[:] = rng.random(shape) > .1
        old.damage[:] = rng.uniform(0, 1.4, shape)
    kernel = cycles.build(nu=shape[1], damage_knots=len(wear), current_knots=len(limits))
    history = old
    near = comparisons = 0
    for step, sample in enumerate(samples):
        if case == 'switch' and step:
            wear = ((0, 0), (3, .12), (15, .7))
            limits = ((0, .97), (.37, .58), (1.2, .1))
        if case == 'tail':
            temperature = rng.uniform(-20, 90, shape).astype(np.float32)
            options = dict(selected=rng.random(nenv) > .1, enabled=rng.random(shape) > .15,
                           reset=rng.random(nenv) < .13, preserve_history=rng.random(nenv) > .5)
        else:
            temperature = np.full(shape, sample, np.float32)
            if case == 'plateau' and not step:
                temperature.flat[1:] += 2
        active = np.broadcast_to(options.get('selected', True), (nenv,))[:, None] & np.broadcast_to(
            options.get('enabled', True), shape)
        temperature[~active] = np.nan
        if old is not None:
            moving_test = active & old.initialized & ~np.broadcast_to(options.get('reset', False), (nenv,))[:, None]
            comparisons += moving_test.sum()
            threshold = BOUND * (1 + np.abs(old.temperature))
            near += (moving_test & (np.abs(temperature - old.temperature) < threshold)).sum()
        fields = cycles.pack(temperature, wear, limits, history, **options)
        actual = _launch(kernel, fields, level, tmp_path / str(step))
        expected = numpy_ref.run(temperature, wear, limits, old, **options)
        _check(actual, expected, history, active, wear, limits)
        old = expected.history
        history = numpy_ref.CycleHistory(*(actual[name] for name in numpy_ref.CycleHistory._fields))
        if case == 'plateau':
            assert history.trend[0, 0] == (1 if not step else -1)
            assert actual['temperature_range'][0, 0] == (0 if not step else 20)
        if case == 'repeated':
            assert actual['reversal'].all() and history.reversals[0, 2] == 2**48 + step
    assert near <= .01 * comparisons


def advance(dtype, samples, previous=None, **options):
    for sample in samples:
        result = run(np.array([[sample]], dtype), DAMAGE, CURRENT, previous, **options)
        previous = result.history
    return result


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('samples, trend', [([20], 0), ([20, 20, 20], 0),
                                           ([20, 25, 25, 40], 1), ([20, 15, 10, 10], -1)])
def test_open_excursion(dtype, samples, trend):
    result = advance(dtype, samples)
    assert result.history.trend.item() == trend
    assert result.history.turning_point.item() == 20
    assert result.history.temperature.item() == samples[-1]
    assert result.history.reversals.item() == result.history.damage.item() == 0
    assert not result.reversal.any() and result.current_ratio.item() == 1


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_plateau_and_repeated_reversals(dtype):
    history = advance(dtype, [20, 30, 40, 40, 40]).history
    for sample, point, span, count, damage, ratio in [
        (39, 40, 20, 1, .5, .75), (39, 40, 0, 1, .5, .75), (30, 40, 0, 1, .5, .75),
        (31, 30, 10, 2, .625, .5625), (50, 30, 0, 2, .625, .5625), (0, 50, 20, 3, 1.125, 0),
    ]:
        result = advance(dtype, [sample], history)
        assert result.reversal.item() == bool(span)
        assert result.temperature_range.item() == span
        assert result.increment.item() == damage - history.damage.item()
        history = result.history
        assert history.turning_point.item() == point
        assert history.reversals.item() == count
        assert history.damage.item() == damage
        assert result.current_ratio.item() == ratio


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('span, loss', [(5, .0625), (10, .125), (15, .3125), (20, .5), (60, .5)])
def test_curve_segments(dtype, span, loss):
    result = advance(dtype, [30, 30 - span, 31 - span])
    assert result.increment.item() == loss
    assert result.current_ratio.item() == 1 - loss / 2


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_reset_and_restore(dtype):
    old = advance(dtype, [20, 40, 30]).history
    saved = old.snapshot()
    reset = advance(dtype, [90], old, reset=True)
    assert reset.history.reversals.item() == 1
    assert reset.history.damage.item() == .5
    assert reset.current_ratio.item() == .75
    assert reset.history.trend.item() == 0 and reset.history.turning_point.item() == 90
    assert not reset.reversal.any()
    resumed = advance(dtype, [80, 81], reset.history)
    assert resumed.history.damage.item() == .625
    fresh = advance(dtype, [90], old, reset=True, preserve_history=False)
    assert fresh.history.damage.item() == fresh.history.reversals.item() == 0
    assert fresh.current_ratio.item() == 1
    for original, copy, updated in zip(old, saved, reset.history, strict=True):
        assert not np.shares_memory(original, copy) and not np.shares_memory(original, updated)
        original.fill(0)
    restored = advance(dtype, [35], saved)
    assert restored.history.damage.item() == .625 and restored.history.reversals.item() == 2
    assert restored.temperature_range.item() == 10


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_disabled_and_unselected(dtype):
    history = advance(dtype, [20, 40, 30]).history
    for options in [dict(enabled=False), dict(selected=False)]:
        held = advance(dtype, [np.nan], history, reset=True, preserve_history=False, **options)
        for before, after in zip(history, held.history, strict=True):
            assert before.tobytes() == after.tobytes()
        assert held.current_ratio.item() == .75 and not held.reversal.any()
        assert held.temperature_range.item() == held.increment.item() == 0
    empty = advance(dtype, [99], enabled=False)
    assert not empty.history.initialized.any()
    assert advance(dtype, [20], empty.history).history.turning_point.item() == 20


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('nenv', [1, 7, 129])
def test_scalar_history(dtype, nenv):
    rng = np.random.default_rng(348)
    shape = (nenv, 3)
    wear = np.array([(0, 0), (12, .017), (38, .067)], dtype)
    limits = np.array([(0, 1), (.21, .89), (.63, .23)], dtype)
    last = np.zeros(shape)
    point = np.zeros(shape)
    damage = np.zeros(shape)
    count = np.zeros(shape, np.int64)
    trend = np.zeros(shape, np.int8)
    seen = np.zeros(shape, bool)
    history = None
    worst = 0
    near = 0
    comparisons = 0
    for step in range(48):
        samples = rng.uniform(-10, 80, shape).astype(dtype)
        selected = rng.random(nenv) > .13
        enabled = rng.random(shape) > .18
        reset = rng.random(nenv) < .09
        keep = rng.random(nenv) > .25
        result = run(samples, wear, limits, history, selected=selected, enabled=enabled,
                     reset=reset, preserve_history=keep)
        history = result.history
        span = np.zeros(shape)
        increment = np.zeros(shape)
        for row, motor in np.ndindex(shape):
            slot = (row, motor)
            if not selected[row] or not enabled[slot]:
                continue
            value = float(samples[slot])
            if seen[slot] and not reset[row]:
                comparisons += 1
                near += int(abs(value - last[slot]) < 16 * np.finfo(dtype).eps * (abs(last[slot]) + 1))
            if reset[row] or not seen[slot]:
                if reset[row] and not keep[row]:
                    damage[slot] = count[slot] = 0
                seen[slot] = True
                point[slot] = value
                trend[slot] = 0
            elif value != last[slot]:
                sign = int(np.sign(value - last[slot]))
                if sign * trend[slot] < 0:
                    span[slot] = abs(point[slot] - last[slot])
                    point[slot] = last[slot]
                    count[slot] += 1
                    increment[slot] = np.interp(span[slot], *wear.T)
                    damage[slot] += increment[slot]
                trend[slot] = sign
            last[slot] = value
        for actual, expected in [(history.initialized, seen), (history.trend, trend), (history.reversals, count),
                                 (result.reversal, span > 0), (history.temperature, last.astype(dtype)),
                                 (history.turning_point, point.astype(dtype))]:
            np.testing.assert_array_equal(actual, expected, strict=True)
        for actual, expected in [(result.temperature_range, span), (result.increment, increment),
                                 (history.damage, damage), (result.current_ratio, np.interp(damage, *limits.T))]:
            assert actual.shape == shape and actual.dtype == dtype
            ratio = np.abs(actual.astype(float) - expected) / (16 * np.finfo(dtype).eps * (1 + np.abs(expected)))
            assert ratio.max() <= 1, step
            worst = max(worst, ratio.max())
    assert near <= .01 * comparisons


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('bad', [((0, 0),), ((0, 0), (0, 1)), ((0, 0), (1, -.1)), ((0, 0), (1, np.inf))])
def test_invalid_damage(dtype, bad):
    with pytest.raises(ValueError):
        run(np.zeros((1, 1), dtype), bad, CURRENT)


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_invalid_inputs(dtype):
    sample = np.zeros((2, 1), dtype)
    with pytest.raises(ValueError):
        run(sample, DAMAGE, [(0, 1), (1, 1.1)])
    with pytest.raises(ValueError):
        run(sample, DAMAGE, CURRENT, selected=1)
    with pytest.raises(ValueError):
        run(sample, DAMAGE, CURRENT, previous=advance(dtype, [0]).history)
    with pytest.raises(ValueError):
        advance(dtype, [np.nan])
