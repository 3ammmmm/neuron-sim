"""Replay changing PWM controls and winding history on both CPU simulation levels.

Scalar PWM edge enumeration and quadrature of the RL closed form.
"""

import math
import subprocess
from importlib.util import find_spec
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest

from neuron_sim.actuation.drives.motor_switch_cycle import reference as numpy_ref
from neuron_sim.actuation.drives.motor_switch_cycle import reference as pwm
from tests.support import compiled as compiled_support
from tests.support.chip_probe import resources

CASES = [('partial', 1), ('edges', 7), ('budget', 2), ('history', 7), ('short', 1), ('mixed', 129), ('order', 2),
         ('regeneration', 1), ('full', 7), ('falling', 1), ('overflow', 129), ('stiff', 7)]
NODES, WEIGHTS = np.polynomial.legendre.leggauss(16)


def _inputs(case, nenv):
    rng = np.random.default_rng(183 + nenv)

    def field(value):
        return np.full((nenv, 3), value, np.float32)

    data = dict(actuator_moment=rng.uniform(-1, 1, (nenv, 3, 2)).astype(np.float32),
                qvel=rng.uniform(-2, 2, (nenv, 2)).astype(np.float32), voltage=field([6, -4, 3]),
                previous=field([-0.5, 1, 0.75]), timestep=0.09375, resistance=np.array([2, 1.5, 1], np.float32),
                inductance=np.array([0.25, 0, 4], np.float32), torque_constant=np.array([0.5, 1, 0.25], np.float32),
                period=field(0.25), phase=field([0.0625, 0.125, 0.21875]), duty=field(0.5))
    if case == 'edges':
        data.update(duty=field([0, 1, 0.5]), phase=field([0, 0.125, 0.125]), timestep=0.625)
    elif case == 'budget':
        data.update(timestep=2., phase=field([0, 0.0625, 0]), period=field([0.25, 0.25, 0.5]))
        data['period'][1, 0] = 0.0625
    elif case == 'short':
        data.update(period=field(50e-6), phase=field(13e-6), duty=field(0.37), timestep=171e-6)
        data['inductance'][:] = [0.0003, 0.001, 4]
        data['resistance'].fill(0.8)
    elif case == 'mixed':
        data['timestep'] = 0.4375
        shape = (nenv, 3)
        data['period'][:] = rng.choice([0.0625, 0.125, 0.25, 0.5], shape)
        data['phase'][:] = data['period'] * rng.integers(0, 16, shape) / 16
        data['duty'][:] = rng.integers(0, 9, shape) / 8
        for name in ('voltage', 'previous'):
            data[name][:] = rng.uniform(-3, 3, shape)
    elif case == 'order':
        data.update(timestep=0.25, phase=field(0))
        data['phase'][1] = 0.125
        data['qvel'].fill(0)
    elif case == 'regeneration':
        data.update(timestep=0.25, phase=field(0))
        data['inductance'].fill(0)
        data['actuator_moment'][0, 0] = [2, 0]
        data['qvel'][0, 0] = 8
    elif case == 'full':
        data.update(timestep=4., phase=field(0), duty=field([0, 1, 0]))
    elif case == 'falling':
        data.update(timestep=0.125, phase=field(0))
    elif case == 'overflow':
        data.update(timestep=4.125, duty=field([0, 1, 0.5]))
        data['previous'][-1] = [-0., 7, -9]
    elif case == 'stiff':
        data['inductance'][:] = [1e-5, 0.0001, 0.001]
    return data


def _compare(result, reference, data):
    worst = (0., '', 0)
    for name, expected in reference._asdict().items():
        actual = getattr(result, name)
        assert actual.dtype == expected.dtype and actual.shape == expected.shape
        if name in ('intervals', 'over_budget', 'phase'):
            np.testing.assert_array_equal(actual, expected)
            continue
        error = np.abs(actual.astype(float) - expected)
        bound = 16 * float(np.finfo(np.float32).eps) * (1 + np.abs(expected.astype(float)))
        ratio = error / bound
        row = np.unravel_index(ratio.argmax(), ratio.shape)[0]
        assert ratio.max() <= 1, (name, row, ratio.max(), actual[row], expected[row])
        worst = max(worst, (float(ratio.max()), name, int(row)))
    over = result.over_budget
    for name, original in [('current', 'previous'), ('phase', 'phase')]:
        np.testing.assert_array_equal(getattr(result, name)[over].view('u4'), data[original][over].view('u4'))
    for name in ('actuator_force', 'electrical_work', 'copper_loss'):
        np.testing.assert_array_equal(getattr(result, name)[over].view('u4'), 0)


def _trajectory(run, case, nenv):
    from neuron_sim.actuation.drives.motor_switch_cycle import kernel as pwm

    data = _inputs(case, nenv)
    expected = data.copy()
    for frame in range(4 if case == 'history' else 1):
        if frame:
            data['voltage'] *= -0.75
            data['duty'][:] = [0.25, 0.75, 1. / frame]
            data['period'] += 0.125
            data['resistance'] += 0.25
            data['inductance'][:] = [0, 0.25 * frame, 1]
            data['torque_constant'] *= 0.875
            expected['timestep'] = data['timestep'] = frame * 0.125
        reference = numpy_ref.run(**expected)
        result = run(pwm.bind(**data))
        _compare(result, reference, data)
        if case == 'budget':
            np.testing.assert_array_equal(result.intervals, [[16, 16, 8], [16, 16, 8]])
            np.testing.assert_array_equal(result.over_budget, [[False, True, False], [True, True, False]])
        elif case == 'order':
            assert result.current[0, 0] < result.current[1, 0]
            assert result.actuator_force[0, 0] > result.actuator_force[1, 0]
        elif case == 'edges':
            np.testing.assert_array_equal(result.electrical_work[:, 0], 0.)
        elif case == 'regeneration':
            assert result.electrical_work[0, 0] < 0
            assert result.copper_loss[0, 0] > 0
        elif case == 'full':
            np.testing.assert_array_equal(result.intervals, 16)
            assert not result.over_budget.any()
        elif case == 'falling':
            np.testing.assert_array_equal(result.intervals, 1)
            assert result.current[0, 1] < 0
        elif case == 'overflow':
            assert result.over_budget.all()
            np.testing.assert_array_equal(result.qfrc_actuator, 0.)
        expected.update(previous=reference.current, phase=reference.phase)
        data.update(previous=result.current, phase=result.phase)


@pytest.mark.simulator
@pytest.mark.parametrize('case,nenv', CASES)
def test_nki(case, nenv):
    from neuron_sim.runtime import conv as _conv
    from tests.support import kernel_contract_checks as _testing
    from neuron_sim.actuation.drives.motor_switch_cycle import kernel as pwm

    model = pwm.MotorSpec(3, 2)

    def run(data):
        with _testing.simulator_only():
            result, info = _conv.run_segment(model, data, pwm.BINDING.segment)
        assert info['executed'] == 'simulator'
        assert info['instructions']['DMA'] == 20 * ((nenv + 127) // 128)
        return result

    _trajectory(run, case, nenv)


@pytest.fixture(scope='module')
def compiled(tmp_path_factory):
    from nki import _config

    from neuron_sim.runtime import conv as _conv
    from neuron_sim.actuation.drives.motor_switch_cycle import kernel as pwm

    folder = tmp_path_factory.mktemp('motor_switch_cycle')
    kernel = pwm.build(pwm.MotorSpec(3, 2))
    inputs, = kernel.batches(pwm.bind(**_inputs('partial', 1)))
    compile_trn2 = compiled_support.namespace()['compile_trn2']
    with _config.neuron_cc_flags('--internal-print-after=coloring_allocator_sb,hbm_usage'):
        neff, initial = compile_trn2(kernel.function, *inputs, artifacts_dir=str(folder), simulate_compiled=True)
    assert Path(neff).stat().st_size > 0
    log = (folder / 'log-neuron-cc.txt').read_text()
    assert '--target trn2' in log and '--lnc 1' in log and 'bir_sim finished' in log
    report = resources(folder)
    assert 0 < kernel.sbuf_peak <= _conv.CAPACITY
    assert 0 < report['sbuf_bytes_per_partition'] <= _conv.CAPACITY
    assert report['instructions']['DMA'] == len(kernel.reads) + len(kernel.writes)
    package = Path(find_spec('neuronxcc').origin).parent
    work = folder / 'sg00'
    scheduled, = work.glob('bir_debug.*after-hbm_usage*.json')
    paths = [work / f'value_output_{index}-birsim.npy' for index in range(len(kernel.writes))]

    def replay(*ports):
        for name, port in zip(kernel.reads, ports, strict=True):
            np.save(work / f'{name}.npy', port)
        for path in paths:
            path.unlink()
        subprocess.run([package / 'starfish/bin/walrus_driver', '-i', scheduled, '--pass=bir_sim',
                        '--enable-birsim=true', '--mem-mode=physical', '--enable-check-outputs=false',
                        f'--program-dir={folder}', f'--act-root-json={package}/pwp/pwp_bin_trainium/act_info.json'],
                       cwd=work, check=True)
        outputs = tuple(np.load(path) for path in paths)
        assert np.isin(outputs[-1], [0, 1]).all()
        return outputs

    for actual, first in zip(replay(*inputs), initial, strict=True):
        np.testing.assert_array_equal(actual, first, strict=True)
    with patch.object(kernel, 'simulate_batch', new=replay):
        yield kernel.simulate


@pytest.mark.compiled
@pytest.mark.parametrize('case,nenv', CASES)
def test_trn2(compiled, case, nenv):
    _trajectory(compiled, case, nenv)


def _case(dtype, nenv=1, nu=1):
    def field(value):
        return np.full((nenv, nu), value, dtype)

    return dict(actuator_moment=np.full((nenv, nu, 1), 2, dtype), qvel=np.full((nenv, 1), 0.25, dtype),
                voltage=field(6), previous=field(-0.5), timestep=0.25, resistance=np.full(nu, 2, dtype),
                inductance=np.full(nu, 0.25, dtype), torque_constant=np.full(nu, 0.5, dtype),
                period=field(0.25), phase=field(0), duty=field(0.5))


def _reference(data, env, motor, speed):
    period, begin, duty, voltage, current = (float(data[key][env, motor]) for key in
                                            ('period', 'phase', 'duty', 'voltage', 'previous'))
    resistance, inductance, constant = (float(data[key][motor]) for key in
                                        ('resistance', 'inductance', 'torque_constant'))
    step = float(data['qvel'].dtype.type(data['timestep']))
    stop = begin + step
    cuts = {begin, stop}
    for cycle in range(math.floor(stop / period) + 1):
        for edge in (cycle * period, (cycle + duty) * period):
            if begin < edge < stop:
                cuts.add(edge)
    count = len(cuts) - 1
    if count > 16:
        return current, begin, 0, 0, 0, 16, True
    torque = work = heat = 0.0
    edges = sorted(cuts)
    for left, right in zip(edges[:-1], edges[1:], strict=True):
        duration = right - left
        applied = voltage if (left + right) / 2 % period < duty * period else 0.0
        steady = (applied - constant * speed) / resistance
        if inductance:
            rate = resistance / inductance
            samples = current + (current - steady) * np.expm1(-rate * duration * (NODES + 1) / 2)
            current += (current - steady) * math.expm1(-rate * duration)
        else:
            current = steady
            samples = np.full_like(NODES, steady)
        charge = duration / 2 * np.dot(WEIGHTS, samples)
        torque += constant * charge / step
        work += applied * charge
        heat += resistance * duration / 2 * np.dot(WEIGHTS, samples**2)
    return current, stop % period, torque, work, heat, count, False


def _check(data):
    dtype = data['qvel'].dtype
    saved = {key: value.copy() for key, value in data.items() if isinstance(value, np.ndarray)}
    result = pwm.run(**data)
    for key, value in saved.items():
        np.testing.assert_array_equal(data[key], value)
    moment = data['actuator_moment'].astype(float)
    velocity = (moment * data['qvel'][:, None, :]).sum(axis=2)
    expected = np.array([_reference(data, env, motor, velocity[env, motor])
                         for env, motor in np.ndindex(velocity.shape)]).reshape(*velocity.shape, 7)
    current, phase, force, work, heat, count, over = np.moveaxis(expected, -1, 0)
    load = (moment * force[..., None]).sum(axis=1)
    assert result.intervals.dtype == np.int32 and result.over_budget.dtype == np.bool_
    np.testing.assert_array_equal(result.intervals, count)
    np.testing.assert_array_equal(result.over_budget, over)
    assert np.all((result.phase >= 0) & (result.phase < data['period']))
    ratios = []
    for name, reference in dict(actuator_velocity=velocity, current=current, phase=phase, actuator_force=force,
                                qfrc_actuator=load, electrical_work=work, copper_loss=heat).items():
        actual = getattr(result, name)
        assert actual.dtype == dtype and actual.shape == reference.shape
        bound = 16 * np.finfo(dtype).eps * (np.abs(reference) + 1)
        ratio = np.max(np.abs(actual.astype(float) - reference) / bound)
        assert ratio <= 1, (name, ratio)
        ratios.append(float(ratio))
    return result


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('duty, phase, step', [(0, 0.125, 0.5), (1, 0, 0.25), (0.5, 0, 0.03125),
                                               (0.5, 0.125, 0.125), (0.25, 0.03125, 0.0625),
                                               (0.75, 0.21875, 0.625), (0.5, 0, 0.125)])
@pytest.mark.parametrize('voltage', [6, -6])
def test_edges(dtype, duty, phase, step, voltage):
    data = _case(dtype)
    data['voltage'].fill(voltage)
    data['phase'].fill(phase)
    data['duty'].fill(duty)
    data['timestep'] = step
    result = _check(data)
    np.testing.assert_array_equal(result.phase, [[(phase + step) % 0.25]])
    if duty == 0:
        np.testing.assert_array_equal(result.electrical_work, [[0]])


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_pulse_order(dtype):
    data = _case(dtype, 2)
    data['phase'][1] = 0.125
    result = _check(data)
    assert result.current[0, 0] < result.current[1, 0]
    assert result.actuator_force[0, 0] > result.actuator_force[1, 0]
    assert result.copper_loss[0, 0] > result.copper_loss[1, 0]


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_regeneration_without_inductance(dtype):
    data = _case(dtype)
    data['inductance'].fill(0)
    data['qvel'].fill(8)
    with np.errstate(all='raise'):
        result = _check(data)
    np.testing.assert_array_equal(result.current, [[-4]])
    np.testing.assert_array_equal(result.electrical_work, [[-0.75]])
    np.testing.assert_array_equal(result.copper_loss, [[4.25]])


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_energy_balance(dtype):
    data = _case(dtype)
    data['period'].fill(50e-6)
    data['phase'].fill(13e-6)
    data['duty'].fill(0.37)
    data['resistance'].fill(0.8)
    data['inductance'].fill(0.0003)
    data['torque_constant'].fill(0.08)
    data['qvel'].fill(20)
    data['timestep'] = 171e-6
    result = _check(data)
    stored = data['inductance'] * (result.current**2 - data['previous']**2) / 2
    shaft = result.qfrc_actuator * data['qvel'] * dtype(data['timestep'])
    residual = result.electrical_work - result.copper_loss - stored - shaft
    scale = abs(result.electrical_work) + result.copper_loss + abs(stored) + abs(shaft)
    assert np.all(abs(residual) <= 16 * np.finfo(dtype).eps * (1 + scale))


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_continue_partial_cycle(dtype):
    data = _case(dtype)
    data['phase'].fill(0.0625)
    data['timestep'] = 0.09375
    for voltage, duty, period in [(6, 0.5, 0.25), (-4, 0.25, 0.375), (3, 1, 0.5), (0, 0, 0.375)]:
        data['voltage'].fill(voltage)
        data['period'].fill(period)
        data['duty'].fill(duty)
        result = _check(data)
        data.update(previous=result.current, phase=result.phase)


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_interval_budget(dtype):
    data = _case(dtype, 2, 2)
    data['timestep'] = 2
    data['phase'][0, 1] = 0.0625
    data['period'][1] = [0.0625, 0.5]
    result = _check(data)
    np.testing.assert_array_equal(result.intervals, [[16, 16], [16, 8]])
    np.testing.assert_array_equal(result.over_budget, [[False, True], [True, False]])
    mask = result.over_budget
    for field in (result.actuator_force, result.electrical_work, result.copper_loss):
        np.testing.assert_array_equal(field[mask], 0)
    np.testing.assert_array_equal(result.phase[mask], data['phase'][mask])
    np.testing.assert_array_equal(result.current[mask], data['previous'][mask])


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('nenv', [7, 129])
def test_mixed_transmissions(dtype, nenv):
    data = _case(dtype, nenv, 3)
    rng = np.random.default_rng(83)
    data.update(actuator_moment=rng.uniform(-1, 1, (nenv, 3, 2)).astype(dtype),
                qvel=rng.uniform(-2, 2, (nenv, 2)).astype(dtype), timestep=0.4375)
    data['inductance'][:] = [0, 0.25, 4]
    data['torque_constant'][:] = [1, 0.5, 0.25]
    data['resistance'][:] = [2, 1.5, 1]
    data['period'][:] = rng.choice([0.125, 0.25, 0.5], (nenv, 3))
    data['phase'][:] = data['period'] * rng.integers(0, 16, (nenv, 3)) / 16
    data['duty'][:] = rng.integers(0, 9, (nenv, 3)) / 8
    for key in ('voltage', 'previous'):
        data[key][:] = rng.uniform(-3, 3, (nenv, 3))
    _check(data)


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('key, value', [('phase', -1), ('phase', 0.25), ('period', 0), ('duty', 1.1),
                                        ('duty', -0.1), ('resistance', 0), ('inductance', -1), ('voltage', np.nan)])
def test_invalid_inputs(dtype, key, value):
    data = _case(dtype)
    data[key].fill(value)
    with pytest.raises(ValueError):
        pwm.run(**data)
