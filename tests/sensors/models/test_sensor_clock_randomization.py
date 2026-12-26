"""Compare batched clocks with explicit scalar event timelines.

Compare complete clock trajectories in NKI and the compiled trn2 program.
"""

import math

import numpy as np
import pytest

from neuron_sim.sensors.models.sensor_clock_randomization.reference import sensor_clock_randomization
from neuron_sim.sensors.models.sensor_clock_randomization.reference import sensor_clock_randomization as reference
from tests.support.birsim_launch import birsim_launch as _compiled

GROUPS = (2, 0, 2, 1, 0)


@pytest.fixture(params=[np.float32, np.float64])
def dtype(request):
    return request.param


class Timeline:
    def reset(self, start, hz, draws):
        self.local = start + float(draws[0]) / 2 - 0.25
        self.rate = 0.5 + float(draws[1]) * 1.5
        self.period = 1 / hz
        self.next_tick = (math.floor(self.local / self.period) + 1) * self.period
        self.events = []

    def advance(self, start, dt, hz):
        remaining = (self.next_tick - self.local) / self.period
        self.period = 1 / hz
        self.next_tick = self.local + remaining * self.period
        end = self.local + self.rate * dt
        first = len(self.events)
        while self.next_tick <= end:
            when = start + (self.next_tick - self.local) / self.rate
            self.events.append((self.next_tick, when))
            self.next_tick += self.period
        self.local = end
        return len(self.events) - first


@pytest.mark.parametrize('nenv', [1, 7, 129])
def test_event_timeline(dtype, nenv):
    rng = np.random.default_rng(805)
    shape = (nenv, 3)
    groups = [2, 0, 2, 1, 0]
    clocks = {index: Timeline() for index in np.ndindex(shape)}
    start = np.arange(nenv, dtype=dtype) / 64
    state = None
    for frame, duration in enumerate([0, 1, 3, 16, 0, 2, 7, 1, 32, 5]):
        dt = (np.arange(nenv) % 3 + 1).astype(dtype) * duration / 64
        hz = (2 ** rng.integers(1, 6, shape)).astype(dtype)
        draws = rng.integers(0, 17, (*shape, 2)).astype(dtype) / 16
        draws[..., 1] = rng.integers(0, 2, shape)
        active = rng.random(shape) > 0.2
        reset = rng.random(shape) < 0.15
        old = None if state is None else tuple(field.copy() for field in state)
        result = sensor_clock_randomization(start, dt, hz, groups, state=state, samples=draws,
                                            bounds=[[-0.25, 0.25], [-0.5, 1]], reset=reset, selected=active)
        if old is not None:
            for before, after, updated in zip(old, state, result.state, strict=True):
                np.testing.assert_array_equal(before, after)
                assert before[~active].tobytes() == updated[~active].tobytes()
                assert not np.shares_memory(after, updated)
        state = result.state
        expected = np.empty((7, *shape))
        for index, clock in clocks.items():
            row, _ = index
            now, freq = float(start[row]), float(hz[index])
            if not frame or (active[index] and reset[index]):
                clock.reset(now, freq, draws[index])
            count = clock.advance(now, float(dt[row]), freq) if active[index] else 0
            phase = 1 - (clock.next_tick - clock.local) / clock.period
            last = clock.events[-1] if clock.events else (np.nan, np.nan)
            expected[:, *index] = count, clock.local, clock.rate, phase, len(clock.events), *last
        for field, ref in zip(state, expected[1:], strict=True):
            assert field.dtype == (np.int64 if field is state.sequence else dtype)
            np.testing.assert_array_equal(field, ref)
        for field, ref in zip(result[:4], expected[[0, 4, 5, 6]], strict=True):
            np.testing.assert_array_equal(field, ref[:, groups])
        start += dt


def test_right_closed_no_repeat(dtype):
    state = None
    seen = []
    start = 0
    for dt, count in [(0, 0), (0.125, 0), (0.125, 1), (0, 0), (1.125, 4), (0.125, 1)]:
        result = sensor_clock_randomization(start, dt, 4, [0], state=state, samples=np.zeros((1, 1, 2), dtype))
        assert result.count.item() == count
        end = result.sequence.item()
        seen.extend(range(end - count + 1, end + 1))
        if end:
            assert result.last_sim.item() == result.last_local.item() == end / 4
        start += dt
        state = result.state
    assert seen == list(range(1, 7))


def test_switch_keeps_time_phase_and_old_mapping(dtype):
    first = sensor_clock_randomization(3, 0.375, 4, [0], samples=np.zeros((1, 1, 2), dtype))
    switch = sensor_clock_randomization(3.375, 0, 8, [0], state=first.state, rate=0.5)
    assert switch.state.local_time.item() == 3.375
    assert switch.state.phase.item() == 0.5
    assert switch.last_sim.item() == switch.last_local.item() == 3.25
    assert switch.count.item() == 0
    end = sensor_clock_randomization(3.375, 0.1875, 8, [0], state=switch.state)
    assert end.count.item() == 1 and end.sequence.item() == 2
    assert end.last_local.item() == 3.4375
    assert end.last_sim.item() == 3.5
    assert end.state.phase.item() == 0.25


def test_reset_only_selected_group(dtype):
    samples = np.zeros((1, 3, 2), dtype)
    old = sensor_clock_randomization(0, 1, 4, [0, 1, 2], samples=samples).state
    samples[:] = np.nan
    samples[0, 1] = [0, 1]
    result = sensor_clock_randomization(1, 0.25, 4, [1, 2, 0, 1], state=old, selected=[[False, True, True]],
                                        reset=[[True, True, False]], samples=samples, bounds=[[-0.125, 0], [-0.5, 1]])
    np.testing.assert_array_equal(result.count, [[2, 1, 0, 2]])
    np.testing.assert_array_equal(result.sequence, [[2, 5, 4, 2]])
    np.testing.assert_array_equal(result.last_sim, [[1.1875, 1.25, 1, 1.1875]])
    np.testing.assert_array_equal(result.last_local, [[1.25, 1.25, 1, 1.25]])


def test_fractional_drift(dtype):
    samples = np.array([[[0.375, 0.25], [0.625, 0.75]]], dtype)
    result = sensor_clock_randomization(0, 0.5, 32, [0, 1], samples=samples,
                                        bounds=[[-0.125, 0.125], [-0.125, 0.125]])
    np.testing.assert_array_equal(result.count, [[15, 17]])
    np.testing.assert_array_equal(result.state.rate, [[0.9375, 1.0625]])
    np.testing.assert_array_equal(result.last_local, [[0.4375, 0.5625]])
    np.testing.assert_array_equal(result.last_sim, [[0.5, 0.5]])


def test_ppm_mapping_float32():
    draws = np.array([[[0.33, 0.15], [0.8, 0.9]]], np.float32)
    bounds = np.array([[-0.003, 0.003], [-0.0001, 0.0001]], np.float32)
    dt = np.float32(0.037)
    result = sensor_clock_randomization(0, dt, [100, 250], [0, 1], samples=draws, bounds=bounds)
    ratios = []
    for group, hz in enumerate([100, 250]):
        offset, error = [float(lo) + float(unit) * (float(hi) - float(lo))
                         for (lo, hi), unit in zip(bounds, draws[0, group], strict=True)]
        end = offset + float(dt) * (1 + error)
        ticks = [tick / hz for tick in range(-1, 12) if offset < tick / hz <= end]
        assert result.count[0, group] == result.sequence[0, group] == len(ticks)
        reference = [end, 1 + error, (end - ticks[-1]) * hz, ticks[-1], (ticks[-1] - offset) / (1 + error)]
        actual = np.array([field[0, group] for field in (*result.state[:3], *result.state[4:])], np.float64)
        ratios.extend(abs(actual - reference) / (16 * np.finfo(np.float32).eps * (np.abs(reference) + 1)))
    assert np.max(ratios) <= 1


def test_large_sequence_and_overflow(dtype):
    state = sensor_clock_randomization(0, 0, 4, [0], samples=np.zeros((1, 1, 2), dtype)).state
    state.sequence[:] = 2**53
    result = sensor_clock_randomization(0, 0.25, 4, [0], state=state)
    assert result.sequence.item() == 2**53 + 1
    state.sequence[:] = np.iinfo(np.int64).max
    with pytest.raises(OverflowError):
        sensor_clock_randomization(0, 0.25, 4, [0], state=state)


def test_adjacent_boundary(dtype):
    below = np.nextafter(dtype(0.25), dtype(0))
    above = np.nextafter(dtype(0.25), dtype(1))
    result = sensor_clock_randomization(0, [below, 0.25, above], 4, [0], samples=np.zeros((3, 1, 2), dtype))
    np.testing.assert_array_equal(result.count[:, 0], [0, 1, 1])
    np.testing.assert_array_equal(result.last_sim[:, 0], [np.nan, 0.25, 0.25])


@pytest.mark.parametrize('overrides', [dict(dt=-1), dict(frequency=0), dict(groups=[1]), dict(rate=np.nan),
                                       dict(bounds=[[0, 0], [-1, 1]]), dict(selected=[[1]])])
def test_invalid_inputs(overrides):
    args = dict(sim_time=0, dt=1, frequency=1, groups=[0], samples=np.zeros((1, 1, 2)))
    with pytest.raises(ValueError):
        sensor_clock_randomization(**(args | overrides))


@pytest.fixture(scope='module', params=['nki', pytest.param('trn2', marks=pytest.mark.compiled)])
def kernel(request, tmp_path_factory):
    from neuron_sim.sensors.models.sensor_clock_randomization import kernel as clocks

    leaf = clocks.build((3, GROUPS))
    assert leaf.instructions['Vector'] > 0 and leaf.instructions['DMA'] == 3
    if request.param == 'trn2':
        leaf.simulate_batch = _compiled(leaf, tmp_path_factory.mktemp(leaf.segment))
    return leaf


def _check(actual, expected):
    maximum = 0.
    for value, target in zip((*actual[:4], *actual.state), (*expected[:4], *expected.state), strict=True):
        assert value.shape == target.shape and value.dtype == target.dtype
        if target.dtype == np.int64:
            np.testing.assert_array_equal(value, target)
            continue
        assert target.dtype == np.float32
        finite = np.isfinite(target)
        np.testing.assert_array_equal(value[~finite], target[~finite])
        assert np.isfinite(value[finite]).all()
        exact = target[finite].astype(float)
        ratio = abs(value[finite] - exact) / (16 * np.finfo(np.float32).eps * (abs(exact) + 1))
        maximum = max(maximum, ratio.max(initial=0.))
    assert maximum <= 1


def _step(kernel, start, dt, hz, prior=None, **kwargs):
    from neuron_sim.sensors.models.sensor_clock_randomization import kernel as clocks

    actual, expected = (None, None) if prior is None else prior
    if actual is not None:
        for field in actual:
            field.flags.writeable = False
    launches = []
    run = kernel.simulate_batch

    def launch(*inputs):
        outputs = run(*inputs)
        launches.append(outputs[0].shape)
        return outputs

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(kernel, 'simulate_batch', launch)
        result = clocks.sensor_clock_randomization(start, dt, hz, GROUPS, state=actual, kernel=kernel, **kwargs)
    target = reference(start, dt, hz, GROUPS, state=expected, **kwargs)
    assert launches == [(128, 1, 3, 11)] * ((len(target.count) + 127) // 128)
    _check(result, target)
    if actual is not None and 'selected' in kwargs:
        frozen = ~kwargs['selected']
        for old, new in zip(actual, result.state, strict=True):
            assert old[frozen].tobytes() == new[frozen].tobytes()
    return result.state, target.state


def _zeros(nenv):
    return np.zeros((nenv, 3, 2), np.float32)


@pytest.mark.simulator
def test_adjacent_endpoints(kernel):
    edge = np.float32(.25)
    dt = [np.nextafter(edge, np.float32(0)), edge, np.nextafter(edge, np.float32(1))]
    states = _step(kernel, 0, dt, 4, samples=_zeros(3))
    np.testing.assert_array_equal(states[0].sequence[:, 0], [0, 1, 1])
    np.testing.assert_array_equal(states[0].last_sim[:, 0], [np.nan, .25, .25])
    _step(kernel, dt, 0, 4, states)


@pytest.mark.simulator
def test_multi_sample_switch(kernel):
    states = _step(kernel, 0, .375, [4, 2, 128], samples=_zeros(1))
    states = _step(kernel, .375, .0625, [8, 4, 64], states)
    np.testing.assert_array_equal(states[0].sequence, [[2, 1, 52]])
    _step(kernel, .4375, .125, [3, 7, 11], states, rate=[.5, 1, 2])


@pytest.mark.simulator
def test_masked_redraw(kernel):
    states = _step(kernel, 0, 1, 4, samples=_zeros(1))
    samples = np.full_like(_zeros(1), np.nan)
    samples[0, 1] = [0, 1]
    states = _step(kernel, 1, .25, 4, states, selected=np.array([[False, True, True]]),
                   reset=[[True, True, False]], samples=samples, bounds=[[-.125, 0], [-.5, 1]])
    np.testing.assert_array_equal(states[0].sequence, [[4, 2, 5]])
    _step(kernel, 1.25, 0, 4, states, reset=[[True, False, False]], samples=_zeros(1))


@pytest.mark.simulator
def test_ppm_and_negative_offset(kernel):
    samples = np.random.default_rng(185).random((7, 3, 2), dtype=np.float32)
    samples[0] = [[0, 0], [1, 1], [.33, .15]]
    states = _step(kernel, 0, .037, [100, 250, 37], samples=samples,
                   bounds=[[-.003, .003], [-.0001, .0001]])
    _step(kernel, .037, .021, [32, 7, 19], states)


@pytest.mark.simulator
def test_rate_override_and_hold(kernel):
    bounds = [[[-.25, 0], [0, .25]], [[0, .125], [-.5, 0]], [[0, .5], [0, 1]]]
    states = _step(kernel, 0, 1, 8, samples=_zeros(1), bounds=bounds)
    previous = states[0]
    states = _step(kernel, 1, .03125, 1, states, rate=[.75, 2, np.nan], selected=np.array([[True, True, False]]),
                   reset=[[False, True, True]], samples=_zeros(1), bounds=bounds)
    np.testing.assert_array_equal(states[0].rate, [[.75, 2, 1]])
    for old, new in zip(previous[3:], states[0][3:], strict=True):
        assert old[:, 0].tobytes() == new[:, 0].tobytes()
    assert np.isnan(states[0].last_sim[0, 1])


@pytest.mark.simulator
def test_partial_batch_trajectory(kernel):
    rng = np.random.default_rng(805)
    shape = (129, 3)
    start = np.arange(129, dtype=np.float32) / 64
    states = None
    for _ in range(5):
        dt = rng.integers(0, 32, 129).astype(np.float32) / 64
        states = _step(kernel, start, dt, rng.integers(1, 80, shape), states,
                       samples=rng.random((*shape, 2), dtype=np.float32), selected=rng.random(shape) > .3,
                       reset=rng.random(shape) < .25, bounds=[[-.25, .25], [-.5, 1]])
        start += dt


@pytest.mark.simulator
def test_exact_sequence_carries(kernel):
    from neuron_sim.sensors.models.sensor_clock_randomization import kernel as clocks

    states = _step(kernel, 0, 0, 1, samples=_zeros(1))
    for state in states:
        state.sequence[:] = [2**53, 2**48 - 1, 2**32 - 1]
    states = _step(kernel, 0, 1, [1, 1, 2**40], states)
    np.testing.assert_array_equal(states[0].sequence, [[2**53 + 1, 2**48, 2**40 + 2**32 - 1]])
    for state in states:
        state.sequence[:] = np.iinfo(np.int64).max
    with pytest.raises(OverflowError):
        clocks.sensor_clock_randomization(1, 1, 1, GROUPS, state=states[0], kernel=kernel)
    with pytest.raises(OverflowError):
        clocks.sensor_clock_randomization(1, 1, 2.**63, GROUPS, samples=_zeros(1), kernel=kernel)
