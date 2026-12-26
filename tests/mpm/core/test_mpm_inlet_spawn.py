"""Compare independent physical launches against the float32 NumPy inlet reference.
"""

from collections import deque
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from neuron_sim.mpm.domain.mpm_cell_resample.reference import Particles
from neuron_sim.mpm.core.mpm_inlet_spawn.reference import Inlets, State, run
from neuron_sim.mpm.core.mpm_layout import Layout


@pytest.fixture(params=[np.float32, np.float64])
def dtype(request):
    return request.param


def scene(dtype, capacity=6, nenv=1, width=3, period=3):
    layout = Layout(nenv, capacity, (3, 3, 3), dtype=dtype)

    def records(size, base):
        shape = (nenv, size)
        label = np.arange(nenv * size, dtype=np.int32).reshape(shape) + base

        def values(*tail):
            full = (*shape, *tail)
            return (np.arange(np.prod(full), dtype=dtype).reshape(full) + base) / 8

        return Particles(values(3), -values(3), values() + 1, values() + 2, label, np.ones(shape, bool),
                         values(3, 3), -values(3, 3), values(2, 2))

    particles = records(capacity, 10)
    particles.particle_valid[:, ::2] = False
    initial = records(width, 1000)
    initial.particle_mass[:] = (np.arange(width) + 1) / 2
    initial.particle_velocity[:] = np.arange(width * 3).reshape(width, 3) - 3
    shape = (nenv, width)
    samples = np.arange(nenv * width * period * 3, dtype=dtype).reshape(*shape, period, 3) / 4
    cursor = np.arange(nenv * width, dtype=np.int64).reshape(shape) % period
    return (layout, State(particles, np.zeros(shape, dtype), cursor),
            Inlets(np.ones(shape, dtype), initial, samples), np.ones(nenv, dtype))


def exact(actual, expected):
    np.testing.assert_array_equal(actual, expected, strict=True)


def frame(layout, state, inlets, dt):
    old, balance, cursor = state
    rate, initial, samples = inlets
    expected = Particles(*(field.copy() for field in old))
    remaining, next_sample = balance.copy(), cursor.copy()
    entry = np.full(old.particle_valid.shape, -1, np.int64)
    supplied, released = np.zeros_like(rate), np.zeros_like(rate)
    momentum = np.zeros_like(initial.particle_velocity)
    count = np.zeros_like(cursor)
    for env in range(layout.nenv):
        holes = deque(slot for slot, live in enumerate(old.particle_valid[env]) if not live)
        for row in range(rate.shape[1]):
            key = env, row
            if not initial.particle_valid[key]:
                continue
            supplied[key] = float(rate[key]) * float(dt[env])
            budget = float(balance[key]) + float(supplied[key])
            unit = float(initial.particle_mass[key])
            while holes and budget >= unit:
                dest = env, holes.popleft()
                entry[dest] = row
                for name in Particles._fields:
                    getattr(expected, name)[dest] = getattr(initial, name)[key]
                expected.particle_position[dest] = samples[env, row, next_sample[key]]
                next_sample[key] = (next_sample[key] + 1) % samples.shape[2]
                budget -= unit
                count[key] += 1
                released[key] += unit
                momentum[key] += unit * expected.particle_velocity[dest]
            remaining[key] = budget

    inputs = (*old, balance, cursor, rate, *initial, samples, dt)
    snapshots = [field.copy() for field in inputs]
    result = run(layout, state, inlets, dt)
    for field, snapshot in zip(inputs, snapshots, strict=True):
        exact(field, snapshot)
    for actual, wanted in zip(result.state.particles, expected, strict=True):
        exact(actual, wanted)
    exact(result.entry_inlet, entry)
    exact(result.count, count)
    exact(result.supplied_mass, supplied)
    exact(result.released_mass, released)
    exact(result.momentum, momentum)
    exact(result.state.remaining, remaining)
    exact(result.state.cursor, next_sample)
    exact(balance + supplied, result.state.remaining + result.released_mass)
    return result.state


def test_accumulate_pause_restart(dtype):
    layout, state, inlets, dt = scene(dtype, width=1)
    for step, enabled in [(0.125, True), (0.25, True), (2, False), (0.25, True), (0.375, True)]:
        dt[:] = step
        inlets.initial.particle_valid[:] = enabled
        state = frame(layout, state, inlets, dt)
    exact(state.cursor, np.array([[2]], np.int64))


def test_contention_recycle(dtype):
    layout, state, inlets, dt = scene(dtype)
    inlets.mass_rate[:] = [1.125, 2.25, 3.25]
    state = frame(layout, state, inlets, dt)
    state = frame(layout, state, inlets, dt)
    inlets.mass_rate.fill(0)
    inlets.initial.particle_valid[0, 0] = False
    state.particles.particle_valid[0, [1, 2, 5]] = False
    state = frame(layout, state, inlets, dt)
    inlets.initial.particle_valid[0, 0] = True
    state.particles.particle_valid[:] = False
    frame(layout, state, inlets, dt)


@pytest.mark.parametrize('period', [1, 3, 7])
def test_wrap_and_survivors(dtype, period):
    layout, state, inlets, dt = scene(dtype, capacity=27, period=period)
    state.cursor.fill(period - 1)
    inlets.mass_rate[:] = [4.125, 3.25, 5]
    frame(layout, state, inlets, dt)


@pytest.mark.parametrize('nenv', [7, 129])
def test_mixed_environments(dtype, nenv):
    layout, state, inlets, dt = scene(dtype, capacity=11, nenv=nenv)
    rng = np.random.default_rng(61)
    state.remaining[:] = rng.integers(0, 16, state.remaining.shape) / 16
    for _ in range(5):
        dt[:] = rng.integers(0, 9, nenv) / 8
        inlets.mass_rate[:] = rng.integers(0, 25, inlets.mass_rate.shape) / 8
        inlets.initial.particle_valid[:] = rng.random(state.cursor.shape) > 0.25
        live = state.particles.particle_valid
        live[rng.random(live.shape) < 0.35] = False
        state = frame(layout, state, inlets, dt)


@pytest.mark.parametrize(('capacity', 'width'), [(0, 2), (4, 0)])
def test_empty_axes(dtype, capacity, width):
    frame(*scene(dtype, capacity=capacity, width=width))


def test_disabled_backlog(dtype):
    layout, state, inlets, dt = scene(dtype)
    state.remaining[:] = [5, 1.125, 0.25]
    dt.fill(0)
    inlets.initial.particle_valid[:, 0] = False
    inlets.initial.particle_mass[:, 0] = 0
    inlets.initial.particle_velocity[:, 0] = np.nan
    frame(layout, state, inlets, dt)


def test_decimal_flux(dtype):
    layout, state, inlets, dt = scene(dtype, capacity=13, nenv=129, width=1)
    dt[:] = np.linspace(0.31, 0.34, layout.nenv)
    inlets.mass_rate.fill(3.17)
    inlets.initial.particle_mass.fill(0.23)
    inlets.initial.particle_velocity[:] = [0.37, -1.85, 0]
    state.remaining.fill(0.035)
    result = run(layout, state, inlets, dt)
    supplied = dt[:, None].astype(float) * inlets.mass_rate.astype(float)
    available = supplied + state.remaining.astype(float)
    unit = inlets.initial.particle_mass.astype(float)
    assert ((4 * unit < available) & (available < 5 * unit)).all()
    exact(result.count, np.full_like(state.cursor, 4))
    exact(result.state.cursor, (state.cursor + 4) % 3)
    released = 4 * unit
    momentum = released[..., None] * inlets.initial.particle_velocity.astype(float)
    peak = 0
    for actual, reference, scale in (
        (result.supplied_mass, supplied, supplied), (result.released_mass, released, released),
        (result.momentum, momentum, abs(momentum)),
        (result.state.remaining, available - released, available + released),
    ):
        assert actual.dtype == dtype
        ratio = abs(actual.astype(float) - reference) / (16 * np.finfo(dtype).eps * (scale + 1))
        assert (ratio <= 1).all()
        peak = max(peak, ratio.max())


@pytest.mark.parametrize('invalid', ['mass', 'rate', 'balance', 'dt', 'cursor', 'samples'])
def test_invalid(dtype, invalid):
    layout, state, inlets, dt = scene(dtype)
    if invalid == 'samples':
        inlets = inlets._replace(samples=inlets.samples[:, :, :0])
    else:
        field = dict(mass=inlets.initial.particle_mass, rate=inlets.mass_rate, balance=state.remaining,
                     dt=dt, cursor=state.cursor)[invalid]
        field.flat[-1] = 0 if invalid == 'mass' else -1
    with pytest.raises(ValueError):
        run(layout, state, inlets, dt)


def _scene(nenv, capacity, width, period):
    rng = np.random.default_rng(161)

    def records(size):
        shape = (nenv, size)

        def values(*tail):
            return rng.standard_normal((*shape, *tail), dtype=np.float32)

        return Particles(values(3), values(3), np.abs(values()) + 1, np.abs(values()) + 1,
                         rng.integers(0, 2**31, shape, dtype=np.int32), np.ones(shape, bool),
                         values(3, 3), values(3, 3), values(2, 2))

    particles, initial = records(capacity), records(width)
    particles.particle_valid[:] = (np.arange(nenv)[:, None] + np.arange(capacity)) % 3 == 1
    initial.particle_mass[:] = (1 + np.arange(width)) / 2
    shape = (nenv, width)
    state = State(particles, np.zeros(shape, np.float32), rng.integers(period, size=shape, dtype=np.int64))
    samples = rng.standard_normal((*shape, period, 3), dtype=np.float32)
    inlets = Inlets(np.ones(shape, np.float32), initial, samples)
    return Layout(nenv, capacity, (3, 3, 3), dtype=np.float32), state, inlets, np.ones(nenv, np.float32)


def _check(kernel, launch, layout, state, inlets, dt):
    from neuron_sim.mpm.core.mpm_inlet_spawn.kernel import BINDING

    data = SimpleNamespace(nenv=layout.nenv, **state.particles._asdict(), remaining=state.remaining,
                           cursor=state.cursor, dt=dt, samples=inlets.samples, mass_rate=inlets.mass_rate,
                           **{'initial_' + name: value for name, value in inlets.initial._asdict().items()})
    reference = run(layout, state, inlets, dt)
    expected = (*reference.state.particles, *reference.state[1:], *reference[1:])
    batches = [launch(kernel, args) for args in kernel.batches(data)]
    assert len(batches) == (layout.nenv + 127) // 128
    actual = {}
    outputs = dict(zip(kernel.output_names, zip(*batches, strict=True), strict=True))
    for name, target in zip(BINDING.writes, expected, strict=True):
        if not target.size:
            assert name not in outputs
            actual[name] = np.empty_like(target)
            continue
        parts = outputs[name]
        physical = np.concatenate(parts)
        assert physical.dtype == (np.float32 if target.dtype == np.float32 else np.int32)
        values = physical.reshape(-1, *target.shape[1:])
        indices = np.arange(len(values))
        indices[indices >= layout.nenv] = 0
        wanted = target[indices].astype(values.dtype)
        if values.dtype == np.float32:
            np.testing.assert_array_equal(values.view(np.uint32), wanted.view(np.uint32), err_msg=name)
        else:
            np.testing.assert_array_equal(values, wanted, err_msg=name)
        actual[name] = values[:layout.nenv].astype(target.dtype)
    particles = Particles(*(actual[name] for name in Particles._fields))
    return State(particles, actual['remaining'], actual['cursor'])


@pytest.fixture(params=['nki', pytest.param('trn2', marks=pytest.mark.compiled)])
def launch(request, tmp_path, monkeypatch):
    if request.param == 'nki':
        return lambda kernel, args: kernel.simulate_batch(*args)
    monkeypatch.setenv('NEURON_PLATFORM_TARGET_OVERRIDE', 'trn2')
    monkeypatch.setenv('NEURON_LOGICAL_NC_CONFIG', '1')
    from tests.support.compiled import compile_trn2, instruction_counts

    def compiled(kernel, args):
        folder = tmp_path / str(len(list(tmp_path.iterdir())))
        folder.mkdir()
        path, outputs = compile_trn2(kernel.function, *args, artifacts_dir=str(folder), simulate_compiled=True)
        assert Path(path).stat().st_size > 0
        instruction_counts(folder)
        return outputs

    return compiled


@pytest.mark.simulator
@pytest.mark.parametrize('case,nenv,capacity,width,period', [
    ('zero', 1, 3, 1, 1), ('accumulate', 7, 4, 1, 2), ('shortage', 7, 3, 3, 3),
    ('contend', 7, 6, 3, 3), ('wrap', 1, 9, 1, 2), ('restart', 7, 5, 2, 3),
    ('full', 1, 1, 2, 1), ('decimal', 129, 13, 1, 3), ('mixed', 129, 6, 3, 3),
    ('no_slots', 7, 0, 2, 3), ('no_inlets', 7, 4, 0, 2),
])
def test_spawn(launch, case, nenv, capacity, width, period):
    from neuron_sim.runtime.conv import CAPACITY
    from neuron_sim.mpm.core.mpm_inlet_spawn.kernel import BINDING, build

    layout, state, inlets, dt = _scene(nenv, capacity, width, period)
    kernel = build(nparticle=capacity, ninlet=width, period=period, history_width=4)
    assert 0 < kernel.sbuf_peak <= CAPACITY
    assert kernel.reads == BINDING.reads and kernel.writes == BINDING.writes
    if case == 'zero':
        inlets.mass_rate.fill(0)
    elif case == 'accumulate':
        dt.fill(.25)
    elif case == 'shortage':
        state.remaining[:] = [3, 4, 5]
        inlets.mass_rate.fill(0)
    elif case == 'contend':
        state.remaining[:] = [0, 0, 2]
    elif case == 'wrap':
        state.cursor.fill(1)
        inlets.mass_rate.fill(8)
    elif case == 'restart':
        state.remaining[:] = [1.25, .375]
        inlets.initial.particle_valid[:, 0] = False
        inlets.initial.particle_mass[:, 0] = np.nan
        inlets.initial.particle_velocity[:, 0] = np.nan
    elif case == 'full':
        state.particles.particle_valid.fill(True)
    elif case == 'decimal':
        dt[:] = np.linspace(.31, .34, nenv)
        inlets.mass_rate.fill(3.17)
        inlets.initial.particle_mass.fill(.23)
        state.remaining.fill(.035)
    elif case == 'mixed':
        dt[:] = (np.arange(nenv) % 9) / 4
        inlets.initial.particle_valid[::3, 0] = False
        state.remaining[::2, 1] = 1.25
        state.remaining[-1] = [0, 0, 8]
        dt[-1] = 0
    state = _check(kernel, launch, layout, state, inlets, dt)
    if case in ('accumulate', 'restart', 'wrap', 'shortage'):
        inlets.samples[:] += 12
        inlets.initial.history[:] *= -3
        if case == 'restart':
            inlets.initial.particle_valid[:] = True
            inlets.initial.particle_mass[:, 0] = .5
            inlets.initial.particle_velocity[:, 0] = [7, -3, 2]
            dt.fill(0)
        if case in ('wrap', 'shortage'):
            state.particles.particle_valid[:, ::2] = False
        _check(kernel, launch, layout, state, inlets, dt)
