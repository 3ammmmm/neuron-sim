"""Independent feedback streams through the NKI simulator and lowered trn2 program, and scalar winding
solutions with independent peak-temperature history for the reference.
"""

import math
import subprocess
from importlib.util import find_spec
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest

from neuron_sim import ops
from neuron_sim.actuation.core.actuator_flux_feedback import reference
from neuron_sim.actuation.core.actuator_flux_feedback import reference as actuator_flux_feedback
from tests.support import compiled as compiled_support
from tests.support.chip_probe import resources


def _frame(nenv):
    rng = np.random.default_rng(1280 + nenv)

    def sample(width, scale):
        return rng.uniform(-scale, scale, (nenv, width)).astype(np.float32)

    params = dict(resistance=[1.25, 2, 1.5], inductance=[0, 0.125, 0.5], voltage_limit=[1, 2, 3],
                  current_limit=[1.5, 0.75, 1], nominal_flux=[0.8, 1, 0.5], flux_range=[[0, 1], [0.25, 1.2], [0, 0.6]],
                  reference_temperature=[20, 25, 30], temperature_coeff=[-0.003, -0.008, 0.002],
                  demag_onset=[80, 100, 70], demag_coeff=[0.01, 0, 0.015])
    return dict(actuator_moment=sample(6, 1).reshape(nenv, 3, 2), qvel=sample(2, 2), voltage=sample(3, 4),
                previous=sample(3, 0.5), temperature=sample(3, 15) + 20, retention=np.ones((nenv, 3), np.float32),
                timestep=0.0625, **{key: np.array(value, np.float32) for key, value in params.items()})


@pytest.fixture(scope='module')
def model():
    from neuron_sim.actuation.core.actuator_flux_feedback import kernel as device

    return device.bind(**_frame(1))[0]


@pytest.fixture(scope='module')
def compiled(model, tmp_path_factory):
    from nki import _config

    from neuron_sim.runtime import conv as _conv
    from neuron_sim.actuation.core.actuator_flux_feedback import kernel as device

    kernel = device.build(model)
    folder = tmp_path_factory.mktemp('flux')
    compiler = compiled_support.namespace()
    work = folder / 'sg00'
    package = Path(find_spec('neuronxcc').origin).parent
    driver = package / 'starfish/bin/walrus_driver'
    tables = package / 'pwp/pwp_bin_trainium/act_info.json'
    files = [work / f'value_output_{index}-birsim.npy' for index in range(len(kernel.writes))]
    program = None

    def launch(*inputs):
        nonlocal program
        if program is None:
            with _config.neuron_cc_flags('--internal-print-after=coloring_allocator_sb,hbm_usage'):
                neff, result = compiler['compile_trn2'](kernel.function, *inputs, simulate_compiled=True,
                                                        artifacts_dir=str(folder))
            assert Path(neff).stat().st_size > 0
            log = (folder / 'log-neuron-cc.txt').read_text()
            assert '--target trn2' in log and '--lnc 1' in log and 'bir_sim finished' in log
            report = resources(folder)
            compiler['instruction_counts'](folder)
            assert 0 < report['sbuf_bytes_per_partition'] <= _conv.CAPACITY
            assert report['instructions']['Vector'] > 0 and report['instructions']['Scalar'] > 0
            program, = work.glob('bir_debug.*after-hbm_usage*.json')
            return result
        for name, value in zip(kernel.reads, inputs, strict=True):
            np.save(work / f'{name}.npy', value)
        for path in files:
            path.unlink()
        subprocess.run([driver, '-i', program, '--pass=bir_sim', '--enable-birsim=true', '--mem-mode=physical',
                        '--enable-check-outputs=false', f'--program-dir={folder}', f'--act-root-json={tables}'],
                       cwd=work, check=True)
        return tuple(np.load(path) for path in files)

    return launch


@pytest.fixture(params=[pytest.param('nki', marks=pytest.mark.simulator),
                        pytest.param('trn2', marks=pytest.mark.compiled)])
def execute(request, model):
    import nki

    from neuron_sim.runtime import conv as _conv
    from neuron_sim.actuation.core.actuator_flux_feedback import kernel as device
    from tests.support.kernel_contract_checks import simulator_only

    kernel = device.build(model)
    if request.param == 'nki':
        def simulate(data):
            with simulator_only(), patch.object(nki, 'simulate', wraps=nki.simulate) as launch:
                result, info = _conv.run_segment(model, data, device.BINDING.segment)
            assert info['executed'] == 'simulator' and info['kernel_module'] == ops.label('actuator_flux_feedback',
                                                                                          'kernel')
            assert launch.call_count == (data.nenv + 127) // 128
            assert all(call.args[0] is kernel.function for call in launch.call_args_list)
            return result

        return simulate

    launch = request.getfixturevalue('compiled')

    def replay(data):
        with patch.object(nki, 'simulate', side_effect=AssertionError('unexpected simulator fallback')):
            batches = [launch(*args) for args in kernel.batches(data)]
        assert len(batches) == (data.nenv + 127) // 128
        fields = {}
        for name, parts in zip(kernel.writes, zip(*batches, strict=True), strict=True):
            host = getattr(data, name)
            actual = np.concatenate(parts).reshape(128 * len(batches), *host.shape[1:])[:data.nenv]
            if name == 'bad':
                assert actual.dtype == np.int32 and np.isin(actual, [0, 1]).all()
                actual = actual.astype(bool)
            fields[name] = actual
        return data.replace(**fields)

    return replay


def _check(result, expected, good, frame):
    np.testing.assert_array_equal(result.bad, ~good, strict=True)
    assert not np.shares_memory(result.current, result.history)
    np.testing.assert_array_equal(result.current[good], result.history[good], strict=True)
    np.testing.assert_array_equal(result.voltage[good], expected.voltage, strict=True)
    lower, upper = frame['flux_range'].T
    endpoints = {'flux': (expected.flux == lower) | (expected.flux == upper),
                 'current': np.abs(expected.current) == frame['current_limit'],
                 'retention': (expected.retention == 0) | (expected.retention == 1)}
    worst = (0., '', 0)
    peak = 0.
    for name, target in expected._asdict().items():
        actual = getattr(result, name)[good]
        assert actual.dtype == target.dtype == np.float32 and actual.shape == target.shape
        if name in endpoints:
            mask = endpoints[name]
            np.testing.assert_array_equal(actual[mask], target[mask], strict=True)
        error = np.abs(actual.astype(float) - target)
        ratio = error / (16 * float(np.finfo(np.float32).eps) * (np.abs(target.astype(float)) + 1))
        row, col = np.unravel_index(ratio.argmax(), ratio.shape)
        assert ratio[row, col] <= 1, (name, row, col, actual[row, col], target[row, col], ratio[row, col])
        worst = max(worst, (float(ratio[row, col]), name, int(np.flatnonzero(good)[row])))
        peak = max(peak, float(error.max()))


@pytest.mark.simulator
@pytest.mark.parametrize('case,nenv', [('single', 1), ('tail', 129), ('stalled', 7), ('generator', 7),
                                       ('zero_step', 7), ('tiny_step', 7), ('cold', 7), ('demagnetized', 7),
                                       ('disabled', 7), ('reversal', 129), ('limited', 129), ('cycle', 129),
                                       ('invalid', 129), ('full', 128), ('stress', 2049), ('decay', 7),
                                       ('preheated', 7), ('steady', 7)])
def test_feedback(execute, case, nenv):
    from neuron_sim.actuation.core.actuator_flux_feedback import kernel as device

    frame = _frame(nenv)
    valid = np.ones(nenv, bool)
    good = valid.copy()
    temperatures = [None]
    if case == 'stalled':
        frame['qvel'].fill(0)
    elif case == 'decay':
        frame['qvel'].fill(0)
        frame['voltage'].fill(0)
        temperatures = [20, 20, 20]
    elif case == 'preheated':
        frame['retention'][:, :] = [0.25, 0.125, 0.5]
        temperatures = [25, 105, 25]
    elif case == 'steady':
        frame['inductance'].fill(0)
        frame['previous'].fill(100)
    elif case == 'generator':
        frame['voltage'].fill(0)
        frame['previous'].fill(0)
    elif case == 'zero_step':
        frame['timestep'] = 0
    elif case == 'tiny_step':
        frame['timestep'] = 1e-9
        frame['previous'].fill(0)
        frame['voltage_limit'].fill(1e5)
        frame['voltage'].fill(1e5)
    elif case == 'cold':
        temperatures = [-100]
    elif case == 'demagnetized':
        temperatures = [200]
    elif case == 'disabled':
        frame['current_limit'][0] = frame['voltage_limit'][1] = frame['nominal_flux'][2] = 0
    elif case in ('reversal', 'limited'):
        temperatures = [20, 20, 20]
        frame['voltage'].fill(4)
        frame['previous'].fill(0)
        frame['qvel'] *= 0.1
        if case == 'limited':
            frame['current_limit'][1] = 0.5
    elif case == 'cycle':
        temperatures = [20, 90, 115, 115, 35, 125, 20]
    elif case == 'invalid':
        valid[2] = False
        frame['temperature'][0, 2] = np.nan
        frame['actuator_moment'][4, 1, 1] = np.inf
        frame['voltage'][5, 2] = -np.inf
        frame['qvel'][6, 1] = np.nan
        frame['previous'][7, 1] = np.inf
        frame['retention'][127, 0] = 1.25
        good[[0, 2, 4, 5, 6, 7, 127]] = False
    states = dict(previous=frame['previous'], retention=frame['retention'])
    for index, temperature in enumerate(temperatures):
        if temperature is not None:
            frame['temperature'].fill(temperature)
        if index:
            frame['qvel'] *= -1
            frame['voltage'] *= -1
            if case == 'limited':
                frame['voltage'][:, 1] = -0.5
        _, data = device.bind(**frame, valid=valid)
        inputs = dict(frame, **states)
        for name in device.BINDING.reads[:6]:
            inputs[name] = inputs[name][good]
        expected = reference.run(**inputs)
        result = execute(data)
        _check(result, expected, good, frame)
        if case == 'invalid':
            for name in reference.FluxFeedbackResult._fields:
                source = {'retention': 'retention', 'history': 'previous'}.get(name)
                target = frame[source][~good] if source else 0
                np.testing.assert_array_equal(getattr(result, name)[~good], target)
        if case == 'generator':
            assert (result.shaft_power < 0).all()
        if case == 'zero_step':
            np.testing.assert_array_equal(result.history[:, 1:], frame['previous'][:, 1:])
        if case == 'cycle' and index == 6:
            assert (result.retention[:, [0, 2]] < 1).all() and (result.retention[:, 1] == 1).all()
        if case == 'limited' and index == 0:
            assert (result.history[:, 1] == frame['current_limit'][1]).all()
        if case == 'limited' and index == 1:
            assert (np.abs(result.history[:, 1]) < frame['current_limit'][1]).all()
        states = dict(previous=expected.history, retention=expected.retention)
        frame.update(previous=result.history, retention=result.retention)


def _motor(dtype):
    return dict(actuator_moment=np.array([[[-2]]], dtype), qvel=np.array([[0]], dtype),
                voltage=np.array([[3]], dtype), previous=np.array([[0.5]], dtype),
                temperature=np.array([[20]], dtype), retention=np.ones((1, 1), dtype), timestep=0.125,
                resistance=np.array([2], dtype), inductance=np.array([0], dtype),
                voltage_limit=np.array([4], dtype), current_limit=np.array([3], dtype),
                nominal_flux=np.array([1], dtype), flux_range=np.array([[0.125, 1.25]], dtype),
                reference_temperature=np.array([20], dtype), temperature_coeff=np.array([-1/128], dtype),
                demag_onset=np.array([84], dtype), demag_coeff=np.array([1/64], dtype))


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('direction', [-1, 1])
@pytest.mark.parametrize('speed,current', [(0, 2), (2, 1), (8, -2), (-6, 3)])
def test_signed_response(dtype, direction, speed, current):
    data = _motor(dtype)
    data['qvel'].fill(-direction * speed / 2)
    data['voltage'].fill(direction * 10)
    result = actuator_flux_feedback.run(**data)
    assert result.voltage.item() == direction * 4
    assert result.back_emf.item() == direction * speed
    assert result.current.item() == result.history.item() == direction * current
    assert result.actuator_force.item() == direction * current
    assert result.qfrc_actuator.item() == -2 * direction * current
    assert result.shaft_power.item() == speed * current
    assert result.copper_loss.item() == 2 * current**2


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_temperature_cycle(dtype):
    data = _motor(dtype)
    data['qvel'].fill(-1)
    for temperature, retention, flux in [(-44, 1, 1.25), (84, 1, 0.5), (20, 1, 1),
                                         (100, 0.75, 0.28125), (100, 0.75, 0.28125),
                                         (92, 0.75, 0.328125), (20, 0.75, 0.75),
                                         (116, 0.5, 0.125), (20, 0.5, 0.5), (160, 0, 0.125)]:
        data['temperature'].fill(temperature)
        result = actuator_flux_feedback.run(**data)
        assert result.retention.item() == retention
        assert result.flux.item() == flux
        assert result.back_emf.item() == 2 * flux
        assert result.actuator_force.item() == flux * (1.5 - flux)
        data['retention'] = result.retention


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('direction', [-1, 1])
def test_limited_history_on_reversal(dtype, direction):
    data = _motor(dtype)
    data['inductance'].fill(0.5)
    data['current_limit'].fill(0.5)
    data['previous'].fill(0)
    data['voltage'].fill(direction * 4)
    first = actuator_flux_feedback.run(**data)
    assert first.history.item() == direction * 0.5
    data['previous'] = first.history
    data['voltage'].fill(-direction)
    second = actuator_flux_feedback.run(**data)
    expected = direction * (math.exp(-0.5) - 0.5)
    ratio = abs(second.current.item() - expected) / (16 * float(np.finfo(dtype).eps) * (abs(expected) + 1))
    assert ratio <= 1


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_complete_demagnetization(dtype):
    data = _motor(dtype)
    data['flux_range'][0, 0] = 0
    data['temperature'].fill(148)
    data['qvel'].fill(5)
    result = actuator_flux_feedback.run(**data)
    assert result.retention.item() == result.flux.item() == result.back_emf.item() == 0
    assert result.actuator_force.item() == result.shaft_power.item() == 0
    assert result.current.item() == 1.5
    assert result.copper_loss.item() == 4.5


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_zero_step(dtype):
    data = _motor(dtype)
    data['timestep'] = 0
    with np.errstate(all='raise'):
        assert actuator_flux_feedback.run(**data).history.item() == 1.5
        data['inductance'].fill(0.25)
        assert actuator_flux_feedback.run(**data).history.item() == 0.5


def _scalar(data, peak, last):
    moment = data['actuator_moment'].astype(float)
    nenv, nu, nv = moment.shape
    names = ('retention', 'flux', 'actuator_velocity', 'back_emf', 'voltage', 'current',
             'actuator_force', 'shaft_power', 'copper_loss')
    expected = {name: np.empty((nenv, nu)) for name in names}
    expected['qfrc_actuator'] = np.zeros((nenv, nv))
    for env, motor in np.ndindex(nenv, nu):
        slot = env, motor
        params = {name: float(value[motor]) for name, value in data.items() if np.ndim(value) == 1}
        excess = max(0., peak[slot] - params['demag_onset'])
        retained = max(0., 1 - excess * params['demag_coeff'])
        change = float(data['temperature'][slot]) - params['reference_temperature']
        base = params['nominal_flux'] * retained
        low, high = map(float, data['flux_range'][motor])
        flux = min(high, max(low, base + base * params['temperature_coeff'] * change))
        speed = math.fsum(moment[slot] * data['qvel'][env])
        limit = params['voltage_limit']
        applied = min(limit, max(-limit, float(data['voltage'][slot])))
        resistance = params['resistance']
        steady = (applied - flux * speed) / resistance
        tau = params['inductance'] / resistance
        decay = math.exp(-data['timestep'] / tau) if tau else 0.
        limit = params['current_limit']
        current = min(limit, max(-limit, steady + (last[slot] - steady) * decay))
        torque = current * flux
        values = (retained, flux, speed, speed * flux, applied, current, torque,
                  torque * speed, current * current * resistance)
        for name, value in zip(names, values, strict=True):
            expected[name][slot] = value
        expected['qfrc_actuator'][env] += moment[slot] * torque
    expected['history'] = expected['current']
    return expected


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('nenv', [1, 7, 129])
def test_scalar_recurrence(dtype, nenv):
    rng = np.random.default_rng(2801)
    shape = (nenv, 3)
    data = dict(actuator_moment=rng.uniform(-1, 1, (*shape, 2)).astype(dtype),
                previous=rng.uniform(-0.5, 0.5, shape).astype(dtype), retention=np.ones(shape, dtype),
                timestep=0.0625, resistance=np.array([1.25, 2, 1.5], dtype),
                inductance=np.array([0, 0.125, 0.5], dtype), voltage_limit=np.array([1, 2, 3], dtype),
                current_limit=np.array([1.5, 0.75, 1], dtype), nominal_flux=np.array([0.8, 1, 0.5], dtype),
                flux_range=np.array([[0, 1], [0.25, 1.2], [0.1, 0.6]], dtype),
                reference_temperature=np.array([20, 25, 30], dtype),
                temperature_coeff=np.array([-0.003, -0.008, 0.002], dtype),
                demag_onset=np.array([80, 100, 70], dtype), demag_coeff=np.array([0.01, 0, 0.015], dtype))
    last = data['previous'].astype(float)
    peak = np.full(shape, -np.inf)
    worst = 0.
    for center in [20, 60, 100, 30, 110, 80, 20]:
        data['temperature'] = rng.uniform(center - 15, center + 15, shape).astype(dtype)
        data['qvel'] = rng.uniform(-2, 2, (nenv, 2)).astype(dtype)
        data['voltage'] = rng.uniform(-4, 4, shape).astype(dtype)
        peak = np.maximum(peak, data['temperature'])
        expected = _scalar(data, peak, last)
        last = expected['current']
        for value in data.values():
            if isinstance(value, np.ndarray):
                value.flags.writeable = False
        result = actuator_flux_feedback.run(**data)
        assert not np.shares_memory(result.current, result.history)
        np.testing.assert_array_equal(result.current, result.history)
        for name, ref in expected.items():
            actual = getattr(result, name)
            assert actual.shape == ref.shape and actual.dtype == dtype
            bound = 16 * float(np.finfo(dtype).eps) * (np.abs(ref) + 1)
            ratio = np.max(np.abs(actual.astype(float) - ref) / bound)
            assert ratio <= 1, (name, ratio)
            worst = max(worst, ratio)
        data.update(previous=result.history, retention=result.retention)


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('name,value', [('timestep', -1), ('resistance', 0), ('inductance', -1),
                                        ('temperature', np.nan), ('retention', 1.1), ('retention', -0.1),
                                        ('temperature_coeff', np.inf), ('demag_coeff', -1), ('nominal_flux', -1),
                                        ('current_limit', -1), ('voltage_limit', -1), ('flux_range', [[2, 1]]),
                                        ('flux_range', [[-1, 1]])])
def test_invalid_inputs(dtype, name, value):
    data = _motor(dtype)
    data[name] = np.full_like(data[name], value)
    with pytest.raises(ValueError):
        actuator_flux_feedback.run(**data)
