"""Replay runtime loads on one physical program per backend.

Closed-form trajectories and independent integration of torque losses.
"""

import math
import subprocess
from importlib.util import find_spec
from pathlib import Path

import numpy as np
import pytest

from neuron_sim.actuation.drives.drive_thermal import reference as numpy_ref
from neuron_sim.actuation.drives.drive_thermal import reference as drive_thermal
from tests.support import compiled
from tests.support.chip_probe import resources

PARAMS = dict(dt=1, lower=-4, upper=8, ambient=20, capacity=4, conductance=0, loss_coeff=2, onset=40, cutoff=80)
LIMIT = 16 * np.finfo(np.float32).eps


def compiled_batches(program, folder):
    from nki import _config

    from neuron_sim.runtime import conv as _conv

    compiler = compiled.namespace()
    program.compile()
    work = folder / 'sg00'
    driver = Path(find_spec('neuronxcc').origin).parent / 'starfish/bin/walrus_driver'
    outputs = [work / f'value_output_{index}-birsim.npy' for index in range(len(program.writes))]
    graph = None

    def execute(batch):
        nonlocal graph
        if graph is None:
            with _config.neuron_cc_flags('--internal-print-after=coloring_allocator_sb,hbm_usage'):
                neff, result = compiler['compile_trn2'](program.function, *batch, artifacts_dir=str(folder),
                                                        simulate_compiled=True)
            assert Path(neff).stat().st_size > 0
            log = (folder / 'log-neuron-cc.txt').read_text()
            assert '--target trn2' in log and '--lnc 1' in log and 'bir_sim finished' in log
            graph, = work.glob('bir_debug.*after-hbm_usage*.json')
            stats = resources(folder)
            assert 0 < stats['sbuf_bytes_per_partition'] <= _conv.CAPACITY
            assert stats['instructions']['DMA'] == program.instructions['DMA']
            return result
        for name, value in zip(program.reads, batch, strict=True):
            np.save(work / f'{name}.npy', value)
        for output in outputs:
            output.unlink()
        subprocess.run([driver, '-i', graph, '--pass=bir_sim', '--enable-birsim=true', '--mem-mode=physical',
                        '--enable-check-outputs=false', f'--program-dir={folder}',
                        f'--act-root-json={(work / "act_info.json").resolve()}'], cwd=work, check=True)
        return tuple(np.load(output) for output in outputs)

    def run(data):
        chunks = {name: [] for name in program.writes}
        for batch in program.batches(data):
            for name, value in zip(program.writes, execute(batch), strict=True):
                assert value.shape == (128, 1, 1, 3)
                assert value.dtype == (np.int32 if name == 'derated' else np.float32)
                if name == 'derated':
                    assert np.isin(value, [0, 1]).all()
                chunks[name].append(value[:, 0, 0])
        return data.replace(**{name: np.concatenate(parts)[:data.nenv].astype(getattr(data, name).dtype, copy=False)
                               for name, parts in chunks.items()})

    return run


@pytest.fixture(scope='module', params=[pytest.param('level1', marks=pytest.mark.simulator),
                                        pytest.param('level2', marks=pytest.mark.compiled)])
def launch(request, tmp_path_factory):
    from neuron_sim.runtime import conv as _conv
    from neuron_sim.actuation.drives.drive_thermal import kernel as drive_thermal
    from tests.support.kernel_contract_checks import simulator_only

    spec = drive_thermal.ThermalSpec(3)
    program = drive_thermal.build(spec)
    assert program.writes == numpy_ref.ThermalResult._fields
    assert 0 < program.sbuf_peak <= _conv.CAPACITY
    if request.param == 'level2':
        return compiled_batches(program, tmp_path_factory.mktemp('thermal'))

    def simulate(data):
        with simulator_only():
            return program.simulate(data)

    return simulate


def same_bits(actual, expected):
    np.testing.assert_array_equal(actual.view(np.uint32), expected.view(np.uint32))


@pytest.fixture
def step(launch):
    from neuron_sim.actuation.drives.drive_thermal import kernel as drive_thermal

    worst = absolute = points = near = 0

    def check(state, load, *, reference_state=None, **options):
        nonlocal worst, absolute, points, near
        params = PARAMS | options
        command = np.broadcast_to(np.asarray(load, np.float32), state.shape)
        before = state.copy()
        reference_state = before if reference_state is None else reference_state
        expected = numpy_ref.run(reference_state, command, **params)
        spec, data = drive_thermal.bind(state, command, **params)
        assert spec.nu == 3
        result = launch(data)
        same_bits(state, before)
        assert not np.shares_memory(state, result.temperature)
        active = data.selected & data.enabled
        advance = active & ~data.reset
        assert (result.lower[active] >= data.base_lower[active]).all()
        assert (result.upper[active] <= data.base_upper[active]).all()
        assert (result.actuator_force[active] >= result.lower[active]).all()
        assert (result.actuator_force[active] <= result.upper[active]).all()
        points += state.size
        for threshold in (data.onset, data.cutoff):
            near += np.count_nonzero(advance & (abs(reference_state - threshold) < LIMIT * (abs(threshold) + 1)))
        for name, target in zip(expected._fields, expected, strict=True):
            value = getattr(result, name)
            assert value.dtype == target.dtype and value.shape == target.shape
            if name == 'derated':
                np.testing.assert_array_equal(value, target)
                continue
            exact = ~advance | ~np.isfinite(target) | (target == 0)
            if name in ('lower', 'upper'):
                exact |= reference_state <= data.onset
            if name == 'temperature':
                held = ~active | (advance & (data.dt == 0))
                same_bits(value[held], before[held])
                exact = (active & data.reset) | ~np.isfinite(target) | (target == 0)
            same_bits(value[exact], target[exact])
            reference = target[~exact].astype(float)
            error = abs(value[~exact].astype(float) - reference)
            ratio = (error / (LIMIT * (abs(reference) + 1))).max(initial=0.)
            assert ratio <= 1, (name, ratio)
            worst = max(worst, ratio)
            absolute = max(absolute, error.max(initial=0.))
        return result, expected

    yield check
    assert near <= .01 * points


@pytest.mark.parametrize('nenv', [1, 7, 129])
def test_history(step, nenv):
    state = np.full((nenv, 3), 36, np.float32)
    reference = state.copy()
    history = []
    rows = np.arange(nenv)
    for load, options in [([100, -80, 3], {}), ([100, -80, 3], {}), (0, dict(conductance=4)),
                          ([-6, 12, 2], dict(reset=rows % 3 == 0, selected=rows % 3 != 1, enabled=[True, False, True])),
                          (5, dict(conductance=2, dt=.125))]:
        result, expected = step(state, load, reference_state=reference, **options)
        history.append((result, tuple(getattr(result, name).copy() for name in expected._fields)))
        state, reference = result.temperature, expected.temperature
    first, second, cooling, reset, resumed = (entry[0] for entry in history)
    assert not first.derated.any() and first.temperature[0, 0] == 68
    assert second.derated[0, 0] and second.actuator_force[0, 0] < first.actuator_force[0, 0]
    assert cooling.temperature[0, 0] < second.temperature[0, 0] and not cooling.heat.any()
    assert reset.temperature[0, 0] == 20 and resumed.temperature[0, 0] > 20
    for old, saved in history:
        for name, snapshot in zip(numpy_ref.ThermalResult._fields, saved, strict=True):
            assert getattr(old, name).tobytes() == snapshot.tobytes()


@pytest.mark.parametrize('nenv', [1, 7, 129])
def test_piecewise(step, nenv):
    rng = np.random.default_rng(410)
    state = rng.uniform(18, 30, (nenv, 3)).astype(np.float32)
    reference = state.copy()
    capacity = rng.uniform(3, 8, state.shape).astype(np.float32)
    for duration in (.125, .25, .0625, .375, .125):
        result, expected = step(state, rng.uniform(-9, 10, state.shape), reference_state=reference,
                                dt=duration, capacity=capacity, loss_coeff=[.25, .75, 1.5],
                                ambient=[18, 22, 24], conductance=[0, .5, 1.25], onset=70, cutoff=90)
        state, reference = result.temperature, expected.temperature


def test_cutoff_recovery(step):
    state = np.full((1, 3), 39, np.float32)
    first, _ = step(state, 20, dt=2)
    assert first.temperature[0, 0] == 103
    stopped, _ = step(first.temperature, -10, conductance=4)
    assert not stopped.actuator_force.any()
    resumed, _ = step(stopped.temperature, -10)
    assert -4 < resumed.actuator_force[0, 0] < 0


def test_endpoints_zero_time(step):
    state = np.full((129, 3), 25, np.float32)
    state[-1] = [40, 80, 61]
    step(state, 12, dt=0)


def test_bypass_reset(step):
    state = np.array([[np.nan, -0., 38], [np.inf, 91, 47], [60, 64, 28]], np.float32)
    load = [[90, -0., 4], [np.nan, -99, 10], [10, -9, 8]]
    step(state, load, selected=[False, True, True], reset=[True, True, False],
         enabled=[[True, True, True], [True, False, True], [True, True, True]], ambient=[22, 24, 26])
    step(state, load, enabled=False, reset=True)


def test_batch_isolation(step):
    state = np.linspace(21, 93, 257 * 3, dtype=np.float32).reshape(257, 3)
    before, _ = step(state, [-20, 30, 1], conductance=1, dt=.25)
    reset = np.arange(len(state)) == 128
    after, _ = step(state, [-20, 30, 1], conductance=1, dt=.25, reset=reset)
    for name in numpy_ref.ThermalResult._fields:
        assert getattr(before, name)[~reset].tobytes() == getattr(after, name)[~reset].tobytes()
    assert (after.temperature[128] == 20).all()


def test_sustained_overload(step):
    state = np.linspace(21, 93, 129 * 3, dtype=np.float32).reshape(129, 3)
    for _ in range(64):
        result, _ = step(state, [-20, 30, -15], dt=.25, conductance=1, lower=[-7, -3, -5], upper=[4, 8, 3])
        state = result.temperature
    assert ((state > 40) & (state < 80)).all()


def test_decay_range(step):
    state = np.full((7, 3), 65, np.float32)
    step(state, [1, -2, 3], conductance=[1e-8, 2, 2.001])
    step(state, 0, conductance=[4, 12, 400])


def reference_step(start, command, **options):
    return drive_thermal.run(start, np.asarray(command, dtype=start.dtype), **(PARAMS | options))


def check(actual, reference, dtype):
    assert actual.dtype == dtype and actual.shape == reference.shape
    error = np.abs(actual.astype(float) - reference)
    ratio = np.max(error / (16 * np.finfo(dtype).eps * (np.abs(reference) + 1)))
    assert ratio <= 1
    return ratio


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('load', [0, -2, 3])
def test_constant_load_and_shutdown(dtype, load):
    initial = np.array([[12, 35, 28]], dtype)
    state = initial.copy()
    worst = 0
    for count in range(1, 33):
        result = reference_step(state, np.full_like(state, load), dt=0.125, conductance=2)
        equilibrium = 20 + load**2
        expected = equilibrium + (initial.astype(float) - equilibrium) * math.exp(-count / 16)
        worst = max(worst, check(result.temperature, expected, dtype))
        np.testing.assert_array_equal(result.actuator_force, load)
        np.testing.assert_array_equal(result.heat, load**2 / 4)
        assert not result.derated.any()
        state = result.temperature


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_overload_actual_feedback(dtype):
    state = np.array([[36, 36]], dtype)
    worst = 0
    for start, scale, end in [(36, 1, 68), (68, 0.3, 70.88)]:
        result = reference_step(state, [[100, 8.5]])
        np.testing.assert_array_equal(result.derated, start > 40)
        for field, expected in [(result.lower, -4 * scale), (result.upper, 8 * scale),
                                (result.actuator_force, 8 * scale), (result.loss_power, 128 * scale**2),
                                (result.heat, 128 * scale**2), (result.temperature, end)]:
            worst = max(worst, check(field, np.full(state.shape, expected), dtype))
        state = result.temperature
    result = reference_step(state, [[-100, -0.5]], dt=0.5)
    np.testing.assert_array_equal(result.derated, True)
    worst = max(worst, check(result.actuator_force, np.array([[-0.912, -0.5]]), dtype),
                check(result.heat, np.array([[0.912**2, 0.25]]), dtype),
                check(result.temperature, np.array([[70.88 + 0.912**2 / 4, 70.9425]]), dtype))


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_reference_sustained_overload(dtype):
    state = np.linspace(21, 93, 129 * 2, dtype=dtype).reshape(129, 2)
    command = np.broadcast_to(np.array([-20, 30], dtype), state.shape)
    worst = near = 0
    for _ in range(64):
        result = reference_step(state, command, dt=0.25, conductance=1, lower=[-7, -3], upper=[4, 8])
        start = state.astype(float)
        near += np.count_nonzero(abs(start - 40) < 16 * np.finfo(dtype).eps * 41)
        np.testing.assert_array_equal(result.derated, start > 40)
        fraction = np.interp(start, [40, 80], [1, 0])
        torque = fraction * [-7, 8]
        watts = 2 * torque**2
        equilibrium = 20 + watts
        expected = equilibrium + (start - equilibrium) * math.exp(-1 / 16)
        for field, reference in [(result.lower, fraction * [-7, -3]), (result.upper, fraction * [4, 8]),
                                 (result.actuator_force, torque), (result.loss_power, watts),
                                 (result.heat, watts / 4), (result.temperature, expected)]:
            worst = max(worst, check(field, reference, dtype))
        state = result.temperature
    assert np.all((state > 40) & (state < 80))
    assert near <= 0.01 * 64 * state.size


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_cutoff_cools_then_releases(dtype):
    first = reference_step(np.array([[39]], dtype), [[20]], dt=2)
    assert first.temperature.item() == 103 and not first.derated.item()
    stopped = reference_step(first.temperature, [[-10]], conductance=4)
    assert stopped.derated.item()
    for field in stopped[:5]:
        assert field.item() == 0
    check(stopped.temperature, np.array([[20 + 83 / math.e]]), dtype)
    resumed = reference_step(stopped.temperature, [[-10]])
    assert resumed.derated.item() and -4 < resumed.actuator_force.item() < 0


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_thresholds_zero_time(dtype):
    state = np.full((129, 2), 25, dtype)
    state[-1] = [40, 80]
    result = reference_step(state, np.full_like(state, 12), dt=0)
    np.testing.assert_array_equal(result.temperature, state)
    np.testing.assert_array_equal(result.derated, state > 40)
    np.testing.assert_array_equal(result.actuator_force, np.where(state == 80, 0, 8))
    np.testing.assert_array_equal(result.heat, 0)
    assert 2 <= state.size * 0.01


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_local_reset_and_bypass(dtype):
    state = np.array([[np.nan, -0.0], [np.inf, 91], [60, 64]], dtype)
    command = np.array([[90, -0.0], [np.nan, -99], [10, -9]], dtype)
    saved = state.tobytes(), command.tobytes()
    result = reference_step(state, command, selected=[False, True, True], reset=[True, True, False],
                            enabled=[[True, True], [True, False], [True, True]], ambient=[22, 24])
    assert saved == (state.tobytes(), command.tobytes())
    assert not np.shares_memory(result.temperature, state)
    expected = np.array([[np.nan, -0.0], [22, 91], [68, 65.28]], dtype)
    assert result.temperature[:2].tobytes() == expected[:2].tobytes()
    check(result.temperature[2], np.array([68, 65.28]), dtype)
    np.testing.assert_array_equal(result.actuator_force, np.array([[90, -0.0], [0, -99], [4, -1.6]], dtype))
    np.testing.assert_array_equal(result.derated, [[False, False], [False, False], [True, True]])
    np.testing.assert_array_equal(result.heat[:2], 0)
    np.testing.assert_array_equal(result.lower[:2], [[-np.inf, -np.inf], [0, -np.inf]])
    np.testing.assert_array_equal(result.upper[:2], [[np.inf, np.inf], [0, np.inf]])
    off = reference_step(state, command, enabled=False, reset=True)
    assert off.temperature.tobytes() == state.tobytes() and off.actuator_force.tobytes() == command.tobytes()
    assert not off.derated.any() and not off.loss_power.any() and not off.heat.any()


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('nenv', [1, 7, 129])
def test_piecewise_integral(dtype, nenv):
    rng = np.random.default_rng(410)
    shape = (nenv, 3)
    initial = rng.uniform(25, 33, shape).astype(dtype)
    state = initial.copy()
    capacity = rng.uniform(4, 9, shape).astype(dtype)
    conductance = np.array([0, 0.5, 1.25], dtype)
    coeff = np.array([0.25, 0.75, 1.5], dtype)
    ambient = np.array([18, 22, 24], dtype)
    history = []
    elapsed = worst = 0
    for duration in [0.125, 0.25, 0.0625, 0.375, 0.125]:
        command = rng.uniform(-9, 10, shape).astype(dtype)
        result = reference_step(state, command, dt=duration, capacity=capacity, loss_coeff=coeff,
                                conductance=conductance, ambient=ambient, onset=70, cutoff=90)
        history.append((elapsed, elapsed + duration, command))
        elapsed += duration
        expected = np.empty(shape)
        power = np.empty(shape)
        for env, motor in np.ndindex(shape):
            mass = float(capacity[env, motor])
            rate = float(conductance[motor]) / mass
            room = float(ambient[motor])
            value = room + (float(initial[env, motor]) - room) * math.exp(-rate * elapsed)
            for begin, end, load in history:
                torque = min(8, max(-4, float(load[env, motor])))
                watts = float(coeff[motor]) * torque**2
                weight = end - begin
                if rate:
                    weight = (math.exp(rate * (end - elapsed)) - math.exp(rate * (begin - elapsed))) / rate
                value += watts * weight / mass
            expected[env, motor] = value
            power[env, motor] = watts
        assert result.derated.dtype == np.bool_ and not result.derated.any()
        for field, reference in [(result.temperature, expected), (result.loss_power, power),
                                 (result.heat, power * duration), (result.actuator_force, command.clip(-4, 8))]:
            worst = max(worst, check(field, reference, dtype))
        state = result.temperature


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('options', [
    dict(dt=-1), dict(dt=[1]), dict(dt=np.nan), dict(lower=1), dict(upper=-1), dict(ambient=np.inf),
    dict(capacity=0), dict(conductance=-1), dict(loss_coeff=-0.1), dict(onset=80), dict(cutoff=30),
    dict(enabled=1), dict(reset=[True, False]), dict(selected=0), dict(upper=[1, 2, 3]),
])
def test_invalid_configuration(dtype, options):
    with pytest.raises(ValueError):
        reference_step(np.zeros((1, 2), dtype), [[0, 0]], **options)


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_invalid_inputs(dtype):
    state = np.zeros((1, 2), dtype)
    for bad in (state.ravel(), state.astype(int), np.full_like(state, np.nan)):
        with pytest.raises(ValueError):
            drive_thermal.run(state, bad, **PARAMS)
        with pytest.raises(ValueError):
            drive_thermal.run(bad, state, **PARAMS)
