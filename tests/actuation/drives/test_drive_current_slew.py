"""Run identical motor trajectories through NKI and the trn2 instruction simulator.

Closed-form RL trajectories and independent scalar current projections.
"""

import math
from pathlib import Path

import numpy as np
import pytest

from neuron_sim.actuation.drives.drive_current_slew import reference as numpy_ref
from neuron_sim.actuation.drives.drive_current_slew import reference as drive_current_slew


@pytest.fixture(params=['nki', pytest.param('trn2', marks=pytest.mark.compiled)])
def launch(request, tmp_path):
    from tests.support.kernel_contract_checks import simulator_only

    if request.param == 'nki':
        def simulate(program, args):
            with simulator_only():
                return program.simulate_batch(*args)
        return simulate

    from tests.support.compiled import namespace
    compile_trn2 = namespace()['compile_trn2']

    def compiled(program, args):
        folder = tmp_path / str(len(list(tmp_path.iterdir())))
        folder.mkdir()
        neff, outputs = compile_trn2(program.function, *args, artifacts_dir=str(folder), simulate_compiled=True)
        assert Path(neff).stat().st_size > 0
        return outputs

    return compiled


def _inputs(nenv, nu=3, nv=2):
    rng = np.random.default_rng(138 + nenv)

    def random(scale, *shape):
        return rng.uniform(-scale, scale, shape).astype(np.float32)

    return dict(actuator_moment=random(1.5, nenv, nu, nv), qvel=random(2, nenv, nv),
                voltage=random(8, nenv, nu), previous=random(0.75, nenv, nu), timestep=np.float32(0.125),
                resistance=np.linspace(1.25, 3, nu, dtype=np.float32),
                inductance=np.linspace(0, 0.75, nu, dtype=np.float32), torque_constant=random(0.8, nu),
                voltage_limit=np.full(nu, 5, np.float32), current_limit=np.full(nu, 2, np.float32),
                rise=np.abs(random(18, nenv, nu)), fall=np.abs(random(12, nenv, nu)),
                enabled=np.ones((nenv, nu), bool), reset=np.zeros(nenv, bool))


def _check(launch, program, data):
    from neuron_sim.actuation.drives.drive_current_slew import kernel

    reference = numpy_ref.run(**data)
    assert program.writes == reference._fields
    batches = [launch(program, args) for args in kernel.batches(program, **data)]
    nenv = len(data['previous'])
    assert len(batches) == (nenv + 128 * program.G - 1) // (128 * program.G)
    active = data['enabled'] & ~data['reset'][:, None]
    moment = np.where(active[..., None], data['actuator_moment'], 0).astype(float)
    scales = {'actuator_velocity': abs(moment * data['qvel'][:, None, :]).sum(axis=2),
              'qfrc_actuator': abs(moment * reference.actuator_force[..., None]).sum(axis=1)}
    result = {}
    for name, want, chunks in zip(program.writes, reference, zip(*batches, strict=True), strict=True):
        got = np.concatenate(chunks).reshape(-1, want.shape[1])[:nenv]
        assert got.dtype == np.float32 and got.shape == want.shape
        if name != 'qfrc_actuator':
            np.testing.assert_array_equal(got[~active], want[~active])
        if name in ('current', 'history'):
            fixed = (data['timestep'] == 0) | (data['rise'] == 0) & (data['fall'] == 0)
            np.testing.assert_array_equal(got[fixed], want[fixed])
        if name == 'voltage':
            np.testing.assert_array_equal(got, want)
        scale = scales.get(name, abs(want.astype(float)))
        error = abs(got.astype(float) - want)
        ratio = error / (16 * np.finfo(np.float32).eps * (scale + 1))
        worst = np.unravel_index(ratio.argmax(), ratio.shape)
        assert ratio.max() <= 1, (name, worst, got[worst], want[worst])
        result[name] = got
    np.testing.assert_array_equal(result['history'][active], result['current'][active])
    return result


@pytest.mark.simulator
@pytest.mark.parametrize('nenv', [1, 7, 129])
def test_mixed(launch, nenv):
    from neuron_sim.actuation.drives.drive_current_slew import kernel

    data = _inputs(nenv)
    data['enabled'][1::4, 1] = False
    data['reset'][2::5] = True
    _check(launch, kernel.build(3, 2), data)


@pytest.mark.simulator
def test_reversal(launch):
    from neuron_sim.actuation.drives.drive_current_slew import kernel

    program = kernel.build(1, 1)
    data = _inputs(1, 1, 1)
    data['actuator_moment'].fill(-2)
    data['qvel'].fill(1)
    data['previous'].fill(0.5)
    data['resistance'].fill(2)
    data['inductance'].fill(0.5)
    data['torque_constant'].fill(0.5)
    data['current_limit'].fill(1)
    data.update(rise=4, fall=1)
    for command, dt, expected in [(12, 0.25, 1), (-12, 0.25, 0.75), (-12, 1, -0.25),
                                  (-12, 1, -1), (12, 0.125, -0.5)]:
        data['voltage'].fill(command)
        data['timestep'] = np.float32(dt)
        result = _check(launch, program, data)
        np.testing.assert_array_equal(result['current'], [[expected]])
        data['previous'] = result['history']


@pytest.mark.simulator
def test_runtime_limits(launch):
    from neuron_sim.actuation.drives.drive_current_slew import kernel

    program = kernel.build(3, 2)
    data = _inputs(7)
    data['previous'].fill(0)
    data['voltage'][:] = [12, -12, 12]
    data['qvel'].fill(0)
    data.update(rise=40, fall=40)
    first = _check(launch, program, data)
    data['voltage_limit'][2] = 0.25
    data['current_limit'][0] = 0.125
    data.update(rise=10, fall=1)
    second = _check(launch, program, data)
    assert np.all(abs(first['current']) > abs(second['current']))
    np.testing.assert_array_equal(second['current'][:, :2], np.tile([0.125, -0.125], (7, 1)))


@pytest.mark.simulator
def test_disable_reset_resume(launch):
    from neuron_sim.actuation.drives.drive_current_slew import kernel

    program = kernel.build(3, 2)
    data = _inputs(7)
    data['enabled'][::2, 0] = False
    data['reset'][::3] = True
    inactive = ~data['enabled'] | data['reset'][:, None]
    data['actuator_moment'][inactive] = np.nan
    data['voltage'][inactive] = np.nan
    first = _check(launch, program, data)
    resumed = _inputs(7)
    resumed['previous'] = first['history']
    _check(launch, program, resumed)


@pytest.mark.simulator
def test_decay_intervals(launch):
    from neuron_sim.actuation.drives.drive_current_slew import kernel

    data = _inputs(7, 8, 2)
    data['resistance'][:] = [0.99, 1, 1.25, 2.5, 4.75, 9, 17, 104]
    data['inductance'].fill(1)
    data['voltage'].fill(0)
    data['qvel'].fill(0)
    data.update(timestep=1, rise=10, fall=10)
    _check(launch, kernel.build(8, 2), data)


@pytest.mark.simulator
@pytest.mark.parametrize('mode', ['zero_dt', 'zero_rate', 'zero_capacity', 'zero_gain', 'short_step', 'steady'])
def test_response(launch, mode):
    from neuron_sim.actuation.drives.drive_current_slew import kernel

    data = _inputs(11, 4, 3)
    data.update(rise=100, fall=100)
    if mode == 'zero_dt':
        data['timestep'] = 0
    elif mode == 'zero_rate':
        data.update(rise=0, fall=0)
    elif mode == 'zero_capacity':
        data['current_limit'].fill(0)
        data['previous'].fill(0)
    elif mode == 'zero_gain':
        data['torque_constant'].fill(0)
    elif mode == 'short_step':
        data['inductance'].fill(1024)
        data['resistance'].fill(0.001)
    else:
        data['inductance'].fill(0.001)
    result = _check(launch, kernel.build(4, 3, G=2), data)
    if mode in ('zero_dt', 'zero_rate'):
        np.testing.assert_array_equal(result['current'], data['previous'])
    if mode in ('zero_capacity', 'zero_gain'):
        for name in ('actuator_force', 'qfrc_actuator'):
            np.testing.assert_array_equal(result[name], 0)


def _single(dtype):
    return dict(actuator_moment=np.array([[[-2]]], dtype), qvel=np.array([[1]], dtype),
                voltage=np.array([[12]], dtype), previous=np.array([[0.5]], dtype), timestep=0.25,
                resistance=np.array([2], dtype), inductance=np.array([0.5], dtype),
                torque_constant=np.array([0.5], dtype), voltage_limit=np.array([5], dtype),
                current_limit=np.array([4], dtype), rise=100, fall=100)


def _reference_check(result, expected, dtype, scales=None):
    assert set(result._fields) == set(expected)
    maximum = 0
    for name, actual in result._asdict().items():
        reference = np.asarray(expected[name], float)
        assert actual.dtype == dtype and actual.shape == reference.shape
        scale = (scales or {}).get(name, abs(reference))
        ratio = np.max(abs(actual.astype(float) - reference) / (16 * np.finfo(dtype).eps * (scale + 1)))
        assert ratio <= 1, (name, ratio)
        maximum = max(maximum, ratio)
    assert not np.shares_memory(result.history, result.current)


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('speed', [-7, 0, 1])
def test_analytic_circuit(dtype, speed):
    data = _single(dtype)
    data['qvel'].fill(speed)
    steady = (5 + speed) / 2
    elapsed = 0
    for timestep in (0.03125, 0.125, 0.5):
        elapsed += timestep
        data['timestep'] = timestep
        result = drive_current_slew.run(**data)
        current = steady + (0.5 - steady) * math.exp(-4 * elapsed)
        _reference_check(result, dict(actuator_velocity=[[-2 * speed]], voltage=[[5]], current=[[current]],
                                      actuator_force=[[current / 2]], qfrc_actuator=[[-current]],
                                      electrical_power=[[5 * current]], copper_loss=[[2 * current**2]],
                                      history=[[current]]), dtype)
        data['previous'] = result.history


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_asymmetric_reversal(dtype):
    data = _single(dtype)
    data.update(rise=4, fall=1)
    data['current_limit'].fill(1)
    for command, timestep, expected in [(12, 0.25, 1), (-12, 0.25, 0.75), (-12, 1, -0.25),
                                        (-12, 1, -1), (12, 0.125, -0.5)]:
        data['voltage'].fill(command)
        data['timestep'] = timestep
        result = drive_current_slew.run(**data)
        np.testing.assert_array_equal(result.current, [[expected]])
        np.testing.assert_array_equal(result.history, [[expected]])
        np.testing.assert_array_equal(result.actuator_force, [[expected / 2]])
        np.testing.assert_array_equal(result.qfrc_actuator, [[-expected]])
        np.testing.assert_array_equal(result.copper_loss, [[2 * expected**2]])
        np.testing.assert_array_equal(result.electrical_power, [[math.copysign(5, command) * expected]])
        data['previous'] = result.history


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('command,dt,rise,fall,expected', [
    (12, 0, 4, 1, 0.5), (12, 1, 0, 4, 0.5), (-12, 1, 4, 0, 0.5),
    (12, 1, 4, 0, 3), (-12, 1, 0, 4, -2),
])
def test_algebraic_winding(dtype, command, dt, rise, fall, expected):
    data = _single(dtype)
    data['inductance'].fill(0)
    data['voltage'].fill(command)
    with np.errstate(all='raise'):
        result = drive_current_slew.run(**dict(data, timestep=dt, rise=rise, fall=fall))
    np.testing.assert_array_equal(result.current, [[expected]])
    np.testing.assert_array_equal(result.history, [[expected]])


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_disable_resume_reset(dtype):
    data = _single(dtype)
    data.update(rise=1, fall=2)
    off = drive_current_slew.run(**data, enabled=False, reset=True)
    np.testing.assert_array_equal(off.history, data['previous'])
    assert not np.shares_memory(off.history, data['previous'])
    for field in off[:-1]:
        np.testing.assert_array_equal(field, 0)
    data['previous'] = off.history
    resumed = drive_current_slew.run(**data)
    np.testing.assert_array_equal(resumed.current, [[0.75]])
    data['previous'] = resumed.history
    for field in drive_current_slew.run(**data, reset=True):
        np.testing.assert_array_equal(field, 0)


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_zero_capacity_and_uncoupled(dtype):
    data = _single(dtype)
    data['current_limit'].fill(0)
    data['previous'].fill(0)
    result = drive_current_slew.run(**data)
    for field in result[2:]:
        np.testing.assert_array_equal(field, 0)
    data['current_limit'].fill(4)
    data['torque_constant'].fill(0)
    data['inductance'].fill(0)
    result = drive_current_slew.run(**data)
    np.testing.assert_array_equal(result.actuator_force, 0)
    np.testing.assert_array_equal(result.qfrc_actuator, 0)
    np.testing.assert_array_equal(result.copper_loss, [[12.5]])


def _reference(data):
    moment = data['actuator_moment'].astype(float)
    nenv, nu, nv = moment.shape
    expected = {name: np.zeros((nenv, nu)) for name in (
        'actuator_velocity', 'voltage', 'current', 'actuator_force', 'electrical_power', 'copper_loss', 'history')}
    expected['qfrc_actuator'] = np.zeros((nenv, nv))
    scales = {name: np.zeros_like(expected[name]) for name in ('actuator_velocity', 'qfrc_actuator')}
    dt = float(data['timestep'])
    for env, axis in np.ndindex(nenv, nu):
        old = float(data['previous'][env, axis])
        if not data['enabled'][env, axis]:
            expected['history'][env, axis] = old
            continue
        if data['reset'][env]:
            continue
        resistance, inductance, gain, vmax, imax, rise, fall = (
            float(data[name][axis]) for name in ('resistance', 'inductance', 'torque_constant', 'voltage_limit',
                                                 'current_limit', 'rise', 'fall'))
        terms = moment[env, axis] * data['qvel'][env].astype(float)
        speed = math.fsum(terms)
        voltage = min(vmax, max(-vmax, float(data['voltage'][env, axis])))
        target = (voltage - gain * speed) / resistance
        if inductance:
            target += (old - target) * math.exp(-dt * resistance / inductance)
        delta = min(rise * dt, max(-fall * dt, target - old))
        actual = min(imax, max(-imax, old + delta))
        expected['actuator_velocity'][env, axis] = speed
        scales['actuator_velocity'][env, axis] = sum(abs(terms))
        expected['voltage'][env, axis] = voltage
        expected['current'][env, axis] = expected['history'][env, axis] = actual
        expected['actuator_force'][env, axis] = gain * actual
        expected['electrical_power'][env, axis] = voltage * actual
        expected['copper_loss'][env, axis] = resistance * actual**2
        contribution = moment[env, axis] * (gain * actual)
        expected['qfrc_actuator'][env] += contribution
        scales['qfrc_actuator'][env] += abs(contribution)
    return expected, scales


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('nenv', [1, 7, 129])
def test_mixed_steps(dtype, nenv):
    rng = np.random.default_rng(38)
    rows = np.arange(nenv)
    data = dict(actuator_moment=rng.uniform(-1, 1, (nenv, 5, 3)).astype(dtype),
                qvel=rng.uniform(-2, 2, (nenv, 3)).astype(dtype),
                previous=rng.uniform(-0.5, 0.5, (nenv, 5)).astype(dtype),
                resistance=np.array([1, 2, 1.5, 3, 1], dtype), inductance=np.array([0, 0.2, 1, 0.5, 2], dtype),
                torque_constant=np.array([0.5, 0.25, 0.75, 0, 1], dtype),
                voltage_limit=np.array([4, 3, 2, 5, 3], dtype),
                current_limit=np.array([1, 2, 0.75, 1, 2], dtype), rise=np.array([2, 8, 0, 3, 1], dtype),
                fall=np.array([4, 1, 3, 0, 2], dtype))
    order = rng.permutation(nenv)
    for step, dt in enumerate((0.125, 0.5, 0.03125)):
        data.update(timestep=dtype(dt), voltage=rng.uniform(-8, 8, (nenv, 5)).astype(dtype),
                    enabled=(rows[:, None] + np.arange(5) + step) % 6 != 0, reset=(rows % 7 == 2) & (step == 1))
        expected, scales = _reference(data)
        permuted = {name: value[order] if np.ndim(value) >= 2 or name == 'reset' else value
                    for name, value in data.items()}
        result = drive_current_slew.run(**data)
        _reference_check(result, expected, dtype, scales)
        for original, shuffled in zip(result, drive_current_slew.run(**permuted), strict=True):
            np.testing.assert_array_equal(shuffled, original[order])
        inactive = ~data['enabled'] | data['reset'][:, None]
        np.testing.assert_array_equal(result.history[inactive], expected['history'][inactive])
        for field in result._fields:
            if field not in ('history', 'qfrc_actuator'):
                np.testing.assert_array_equal(getattr(result, field)[inactive], 0)
        data['previous'] = result.history


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('field,value', [('rise', -1), ('fall', np.nan), ('timestep', -1), ('resistance', 0),
                                         ('inductance', -1), ('previous', 5), ('current_limit', -1),
                                         ('voltage', np.inf)])
def test_invalid(dtype, field, value):
    data = _single(dtype)
    data[field] = np.full_like(data[field], value, dtype=dtype)
    with pytest.raises(ValueError):
        drive_current_slew.run(**data)
