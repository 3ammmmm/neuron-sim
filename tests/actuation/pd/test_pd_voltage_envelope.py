"""Scalar winding solutions and exhaustive small-system feedback references.

Independent NKI and trn2 launches against the float32 winding and PD reference.
"""

import math
from itertools import product
from pathlib import Path

import numpy as np
import pytest

from neuron_sim.actuation.pd.pd_voltage_envelope import reference as drive
from neuron_sim.actuation.pd.pd_voltage_envelope import reference as numpy_ref
from tests.support import compiled
from tests.support.chip_probe import resources


def _inputs(dtype, nenv=1):
    return dict(inertia=np.broadcast_to(np.array([[2, 0.75], [0.75, 1.5]], dtype), (nenv, 2, 2)),
                qpos=[0.25, -0.125], qvel=[1, -0.5], target_qpos=[2, -0.25], target_qvel=[0, 0.25],
                kp=[8, 4], kd=[2, 3], qfrc_applied=[-1, 0.5], timestep=0.125, previous=[0.5, -0.25],
                resistance=[1, 2], inductance=[0.125, 0], torque_constant=[1.5, 1],
                voltage_limit=[3, 8], current_limit=[6, 5])


def _joint(matrix, dt, state, lower, upper):
    size = len(matrix)
    identity = np.eye(size)
    speed = state['qvel']
    for modes in product((-1, 0, 1), repeat=size):
        mode = np.array(modes)
        free = mode == 0
        gains = np.diag(free * (state['kd'] + dt * state['kp']))
        system = np.block([[matrix, -dt * identity], [gains, identity]])
        goal = state['kp'] * (state['target_qpos'] - state['qpos']) + state['kd'] * state['target_qvel']
        rhs = np.r_[matrix @ speed + dt * state['qfrc_applied'], np.choose(mode + 1, [lower, goal, upper])]
        velocity, force = np.split(np.linalg.solve(system, rhs), 2)
        error = state['target_qpos'] - (state['qpos'] + dt * velocity)
        demand = state['kp'] * error + state['kd'] * (state['target_qvel'] - velocity)
        valid = np.choose(mode + 1, [demand <= lower, (lower <= demand) & (demand <= upper), demand >= upper])
        if valid.all():
            return force, velocity
    raise AssertionError('no consistent feedback branch')


def _reference(inertia, timestep, **inputs):
    shape = inertia.shape[:2]
    batch = {key: np.broadcast_to(np.asarray(value, inertia.dtype), shape).astype(float)
             for key, value in inputs.items()}
    steps = np.broadcast_to(np.asarray(timestep, inertia.dtype), (len(inertia),)).astype(float)
    for env, (matrix, dt) in enumerate(zip(inertia.astype(float), steps, strict=True)):
        state = {key: value[env] for key, value in batch.items()}
        constant = state['torque_constant']
        emf = constant * state['qvel']
        rail = state['voltage_limit']
        limit = state['current_limit']
        raw = np.empty((2, len(matrix)))
        for axis, (resistance, inductance, previous) in enumerate(zip(
                state['resistance'], state['inductance'], state['previous'], strict=True)):
            decay = math.exp(-dt * resistance / inductance) if inductance else 0
            for side, terminal in enumerate((-rail[axis], rail[axis])):
                steady = (terminal - emf[axis]) / resistance
                raw[side, axis] = steady + (previous - steady) * decay
        low, high = np.clip(raw, -limit, limit)
        lower, upper = low * constant, high * constant
        force, velocity = _joint(matrix, dt, state, lower, upper)
        current = force / constant
        voltage = np.array([np.interp(amps, ends, [-volts, volts])
                            for amps, ends, volts in zip(current, raw.T, rail, strict=True)])
        power = voltage * current
        yield (emf, low, high, lower, upper, force, current, voltage,
               (velocity - state['qvel']) / dt, velocity, power, dt * power)


def _check(inputs):
    result = drive.step(**inputs)
    dtype = inputs['inertia'].dtype
    assert all(field.dtype == dtype for field in result)
    expected = np.array(list(_reference(**inputs))).transpose(1, 0, 2)
    actual = np.array(result, dtype=float)
    assert actual.shape == expected.shape
    ratio = abs(actual - expected) / (16 * np.finfo(dtype).eps * (abs(expected) + 1))
    worst = np.unravel_index(ratio.argmax(), ratio.shape)
    assert ratio.max() <= 1, (result._fields[worst[0]], worst, actual[worst], expected[worst])
    assert np.all((result.current_min <= result.current) & (result.current <= result.current_max))
    assert np.all((result.force_min <= result.actuator_force) & (result.actuator_force <= result.force_max))
    return result


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('sign', [-1, 1])
def test_overspeed_forces_regeneration(dtype, sign):
    inputs = _inputs(dtype)
    inputs.update(qvel=[sign * 4, 0], target_qpos=[sign * 10, 0], inductance=0, voltage_limit=2)
    result = _check(inputs)
    assert result.current[0, 0] == -sign * 4
    assert result.actuator_force[0, 0] == -sign * 6
    assert result.electrical_work[0, 0] == -1


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('rail', [0, 0.125, 2, 16])
def test_voltage_not_static_limit(dtype, rail):
    inputs = _inputs(dtype)
    inputs.update(voltage_limit=rail, qvel=0, previous=0, target_qpos=[10, -10])
    result = _check(inputs)
    if rail == 16:
        np.testing.assert_array_equal(result.current, [[6, -5]])
    else:
        assert np.all(abs(result.current) < inputs['current_limit'])
    if rail:
        assert np.all(result.electrical_work > 0)
    else:
        assert not result.electrical_work.any()


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_refit_free_axis(dtype):
    inputs = _inputs(dtype)
    result = _check(inputs)
    once = drive.step(**inputs, rounds=1)
    assert result.actuator_force[0, 0] == result.force_max[0, 0]
    assert result.force_min[0, 1] < result.actuator_force[0, 1] < result.force_max[0, 1]
    assert result.actuator_force[0, 1] < once.actuator_force[0, 1]


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_release_after_neighbor_saturates(dtype):
    inputs = _inputs(dtype)
    inputs.update(current_limit=[6, 1.75])
    once = drive.step(**inputs, rounds=1)
    assert once.current[0, 1] == 1.75
    result = _check(inputs)
    assert 0 < result.current[0, 1] < 1.75


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_braking_can_draw_power(dtype):
    inputs = _inputs(dtype)
    inputs.update(qvel=[1, -1], target_qpos=[-10, 10], voltage_limit=2, inductance=0)
    result = _check(inputs)
    np.testing.assert_array_equal(result.voltage, [[-2, 2]])
    assert np.all(result.actuator_velocity * result.actuator_force < 0)
    assert np.all(result.electrical_power > 0)


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_history_reversal(dtype):
    inputs = _inputs(dtype)
    inputs.update(inductance=[1, 0.5], previous=[2, -2], target_qpos=[-4, 5], voltage_limit=1)
    first = _check(inputs)
    assert first.current_min[0, 0] > 0 > first.current_max[0, 1]
    inputs.update(previous=first.current, qvel=first.actuator_velocity,
                  qpos=inputs['qpos'] + first.actuator_velocity * inputs['timestep'], voltage_limit=12)
    second = _check(inputs)
    assert second.current[0, 1] > 0


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_collapsed_current_interval(dtype):
    inputs = _inputs(dtype)
    inputs.update(current_limit=[0, 1], qvel=[0, -8], voltage_limit=1)
    result = _check(inputs)
    np.testing.assert_array_equal(result.current_max, result.current_min)
    np.testing.assert_array_equal(result.current, [[0, 1]])
    assert result.voltage[0, 1] == -1


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('nenv', [7, 129])
def test_mixed_environments(dtype, nenv):
    inputs = _inputs(dtype, nenv)
    rng = np.random.default_rng(69)
    shape = (nenv, 2)
    inputs.update(qvel=rng.uniform(-2, 2, shape), target_qpos=rng.uniform(-1, 1, shape),
                  voltage_limit=rng.uniform(0.25, 4, shape), previous=rng.uniform(-1, 1, shape),
                  timestep=rng.uniform(0.1, 0.25, nenv), current_limit=[1.25, 2])
    result = _check(inputs)
    single = {key: value[-1:] if isinstance(value, np.ndarray) else value for key, value in inputs.items()}
    for batch, tail in zip(result, drive.step(**single), strict=True):
        np.testing.assert_array_equal(batch[-1:], tail)


def _compiled(inputs, rounds, tmp_path):
    from nki import _config

    from neuron_sim.actuation.pd.pd_voltage_envelope import kernel as drive
    from neuron_sim.runtime import conv as _conv

    data = drive.bind(**inputs)
    kernel = drive.build(nv=data.inertia.shape[1], rounds=rounds)
    compiler = compiled.namespace()['compile_trn2']
    batches = []
    for index, args in enumerate(kernel.batches(data)):
        folder = tmp_path / str(index)
        folder.mkdir()
        with _config.neuron_cc_flags('--internal-print-after=coloring_allocator_sb'):
            neff, outputs = compiler(kernel.function, *args, artifacts_dir=str(folder), simulate_compiled=True)
        assert Path(neff).stat().st_size > 0
        assert '--target trn2' in (folder / 'log-neuron-cc.txt').read_text()
        report = resources(folder)
        assert 0 < kernel.sbuf_peak <= _conv.CAPACITY
        assert 0 < report['sbuf_bytes_per_partition'] <= _conv.CAPACITY
        assert report['instructions']['DMA'] <= kernel.instructions['DMA']
        batches.append(outputs)
    return drive.VoltagePDResult(*(np.concatenate(parts).reshape(-1, data.inertia.shape[1])[:data.nenv]
                                   for parts in zip(*batches, strict=True)))


@pytest.fixture(params=[pytest.param('nki', marks=pytest.mark.simulator),
                        pytest.param('trn2', marks=pytest.mark.compiled)])
def check(request, tmp_path):
    from neuron_sim.actuation.pd.pd_voltage_envelope import kernel as drive
    from tests.support import kernel_contract_checks as _testing

    def compare(inputs, rounds=8):
        reference = numpy_ref.step(**inputs, rounds=rounds)
        if request.param == 'nki':
            with _testing.simulator_only():
                result = drive.step(**inputs, rounds=rounds)
        else:
            result = _compiled(inputs, rounds, tmp_path)
        assert result._fields == reference._fields
        worst = (0., '', ())
        for name, actual, expected in zip(reference._fields, result, reference, strict=True):
            assert actual.shape == expected.shape and actual.dtype == expected.dtype == np.float32
            assert np.isfinite(actual).all()
            target = expected.astype(float)
            ratio = abs(actual - target) / (16 * np.finfo(np.float32).eps * (abs(target) + 1))
            worst = max(worst, (ratio.max(), name, np.unravel_index(ratio.argmax(), ratio.shape)))
        assert worst[0] <= 1, worst
        assert np.all((result.force_min <= result.actuator_force) & (result.actuator_force <= result.force_max))
        assert np.all((result.current_min <= result.current) & (result.current <= result.current_max))
        return result

    return compare


@pytest.mark.parametrize('sign', [-1, 1])
def test_overspeed_regenerates(check, sign):
    inputs = _inputs(np.float32)
    inputs.update(qvel=[sign * 4, 0], target_qpos=[sign * 10, 0], inductance=0, voltage_limit=2)
    result = check(inputs)
    assert result.back_emf[0, 0] == sign * 6
    assert result.current[0, 0] == -sign * 4
    assert result.voltage[0, 0] == sign * 2
    assert result.electrical_power[0, 0] == -8 and result.electrical_work[0, 0] == -1


def test_braking_draws_power(check):
    inputs = _inputs(np.float32)
    inputs.update(qvel=[1, -1], target_qpos=[-10, 10], voltage_limit=2, inductance=0)
    result = check(inputs)
    assert np.all(result.actuator_velocity * result.actuator_force < 0)
    assert np.all(result.electrical_power > 0)


def test_release_after_saturation(check):
    inputs = _inputs(np.float32)
    inputs.update(current_limit=[6, 1.75])
    assert numpy_ref.step(**inputs, rounds=1).current[0, 1] == 1.75
    result = check(inputs)
    assert result.actuator_force[0, 0] == result.force_max[0, 0]
    assert 0 < result.current[0, 1] < 1.75


def test_low_voltage_and_history(check):
    inputs = _inputs(np.float32, 7)
    inputs.update(inductance=[1, 0.5], previous=[2, -2], target_qpos=[-4, 5],
                  voltage_limit=np.linspace(0, 0.125, 7)[:, None])
    result = check(inputs, rounds=3)
    assert np.all(result.current_min[:, 0] > 0) and np.all(result.current_max[:, 1] < 0)
    np.testing.assert_array_equal(result.electrical_work[0], 0)


def test_collapsed_interval(check):
    inputs = _inputs(np.float32)
    inputs.update(current_limit=[0, 1], qvel=[0, -8], voltage_limit=1)
    result = check(inputs)
    np.testing.assert_array_equal(result.current_min, result.current_max)
    np.testing.assert_array_equal(result.current, [[0, 1]])
    assert result.voltage[0, 1] == -1


def test_three_axis_time_scales(check):
    matrix = np.array([[2, 0.5, -0.25], [0.5, 3, 0.25], [-0.25, 0.25, 1.5]], np.float32)
    inputs = dict(inertia=np.stack([matrix, matrix * 2]), qpos=0, qvel=[1, -1, 0.5],
                  target_qpos=[-2, 0.5, 3], target_qvel=0, kp=[4, 2, 8], kd=1, qfrc_applied=0.25,
                  timestep=[0.125, 0.25], previous=[0.75, -1, 0], resistance=[1, 2, 1],
                  inductance=[128, 0.03125, 0.001], torque_constant=[1, 1.25, 0.75],
                  voltage_limit=[1, 5, 3], current_limit=4)
    result = check(inputs, rounds=2)
    assert np.all(result.current[:, 0] > 0)
    assert not np.array_equal(result.qacc[0], result.qacc[1])


def test_mixed_tail(check):
    inputs = _inputs(np.float32, 129)
    rng = np.random.default_rng(69)
    shape = (129, 2)
    inputs.update(qvel=rng.uniform(-2, 2, shape), target_qpos=rng.uniform(-1, 1, shape),
                  voltage_limit=rng.uniform(0.25, 4, shape), previous=rng.uniform(-1, 1, shape),
                  timestep=rng.uniform(0.1, 0.25, 129), current_limit=[1.25, 2])
    check(inputs)
