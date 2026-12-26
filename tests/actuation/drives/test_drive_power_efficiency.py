"""The same transmission cases on NKI and compiled trn2 instructions.

Independent power balance and virtual work checks for transmission losses.
"""

from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest

from neuron_sim.actuation.drives.drive_power_efficiency import reference as numpy_ref
from neuron_sim.actuation.drives.drive_power_efficiency import reference as drive_power_efficiency


@pytest.fixture(params=['nki', pytest.param('trn2', marks=pytest.mark.compiled)])
def execute(request, tmp_path, monkeypatch):
    from neuron_sim.actuation.drives.drive_power_efficiency import kernel as device
    from neuron_sim.runtime import conv as _conv

    def run(data, group=1):
        nenv, nu, nv = data.actuator_moment.shape
        with patch.object(numpy_ref, 'run', side_effect=AssertionError('kernel called the reference')):
            kernel = device.build(nu=nu, nv=nv, G=group)
            assert kernel.reads == device.BINDING.reads and kernel.writes[:6] == numpy_ref.EfficiencyResult._fields
            assert kernel.writes[6:] == ('driving', 'regenerating', 'no_response', 'invalid_input')
            assert 0 < kernel.sbuf_peak <= _conv.CAPACITY
            if request.param == 'nki':
                with patch.object(kernel, 'simulate_batch', wraps=kernel.simulate_batch) as launch:
                    result = kernel.simulate(data)
                    assert launch.call_count == (nenv + 128 * group - 1) // (128 * group)
                    return result

            monkeypatch.setenv('NEURON_PLATFORM_TARGET_OVERRIDE', 'trn2')
            monkeypatch.setenv('NEURON_LOGICAL_NC_CONFIG', '1')
            from tests.support import compiled

            chunks = {name: [] for name in kernel.writes}
            for index, args in enumerate(kernel.batches(data)):
                folder = tmp_path / str(index)
                folder.mkdir()
                neff, outputs = compiled.compile_trn2(kernel.function, *args, artifacts_dir=str(folder),
                                                      simulate_compiled=True)
                counts = compiled.instruction_counts(folder)
                assert Path(neff).stat().st_size > 0 and counts['TENSOR_REDUCE'] and counts['RECIPROCAL']
                for name, value in zip(kernel.writes, outputs, strict=True):
                    host = getattr(data, name)
                    assert value.shape[:2] == (128, group) and value.dtype == host.dtype
                    chunks[name].append(value.reshape(128 * group, *host.shape[1:]))
            return data.replace(**{name: np.concatenate(parts)[:nenv] for name, parts in chunks.items()})

    return run


def _check(execute, data, group=1, invalid=None):
    from neuron_sim.actuation.drives.drive_power_efficiency import kernel as device

    actual = execute(data, group)
    if invalid is None:
        invalid = np.zeros(data.nenv, bool)
    np.testing.assert_array_equal(actual.invalid_input, invalid.astype(np.int32), strict=True)
    valid = ~invalid
    inputs = [getattr(data, name)[valid] for name in device.BINDING.reads]
    moment, speed, torque, drive, regen = inputs
    expected = numpy_ref.run(*inputs)
    velocity = expected.actuator_velocity
    idle = (velocity == 0) | (torque == 0)
    reverse = np.signbit(velocity) != np.signbit(torque)
    for name, mask in [('driving', ~idle & ~reverse), ('regenerating', ~idle & reverse), ('no_response', idle)]:
        np.testing.assert_array_equal(getattr(actual, name)[valid], mask.astype(np.int32), strict=True)
    unchanged = idle | (np.where(reverse, regen, drive) == 1)
    np.testing.assert_array_equal(actual.actuator_force[valid][unchanged].view(np.uint32),
                                  torque[unchanged].view(np.uint32))
    scales = {
        'actuator_velocity': np.abs(moment.astype(float) * speed[:, None, :]).sum(axis=2),
        'qfrc_actuator': np.abs(moment.astype(float) * expected.actuator_force[..., None]).sum(axis=1),
        'loss_power': np.abs(expected.drive_power.astype(float)) + np.abs(expected.output_power.astype(float)),
    }
    for name, target in expected._asdict().items():
        value = getattr(actual, name)[valid]
        assert value.shape == target.shape and value.dtype == target.dtype == np.float32
        if name.endswith('_power'):
            np.testing.assert_array_equal(value[idle].view(np.uint32), target[idle].view(np.uint32))
        bound = 16 * np.finfo(np.float32).eps * (scales.get(name, np.abs(target.astype(float))) + 1)
        ratio = np.abs(value.astype(float) - target) / bound
        row, col = np.unravel_index(ratio.argmax(), ratio.shape)
        assert ratio.max() <= 1, (name, row, col, value[row, col], target[row, col])
    return actual


@pytest.mark.simulator
@pytest.mark.parametrize('gear', [2, -2])
@pytest.mark.parametrize('speed, torque', [(3, 4), (-3, 4), (-3, -4), (3, -4)])
def test_quadrants(execute, gear, speed, torque):
    from neuron_sim.actuation.drives.drive_power_efficiency import kernel as device

    data = device.bind(np.array([[[gear]]], np.float32), np.array([[speed]], np.float32),
                       np.array([[torque]], np.float32), .75, .5)
    result = _check(execute, data)
    force = torque * (.75 if gear * speed * torque > 0 else 2)
    assert abs(float(result.actuator_force[0, 0]) - force) <= 16 * np.finfo(np.float32).eps * (abs(force) + 1)


@pytest.mark.simulator
def test_shared_axes(execute):
    from neuron_sim.actuation.drives.drive_power_efficiency import kernel as device

    data = device.bind(np.array([[[1, 2], [1, 2], [-2, 1], [0, 0]]], np.float32),
                       np.array([[2, 1]], np.float32), np.array([[4, -4, 2, 7]], np.float32), .75, .5)
    result = _check(execute, data)
    np.testing.assert_array_equal(result.actuator_velocity, [[4, 4, -3, 0]])
    np.testing.assert_array_equal(result.regenerating, [[0, 1, 1, 0]])


@pytest.mark.simulator
def test_cancellation_rest_and_zero_command(execute):
    from neuron_sim.actuation.drives.drive_power_efficiency import kernel as device

    moment = np.array([[[1, 2], [-1, 0]]] * 3, np.float32)
    speed = np.array([[2, -1], [0, 0], [2, 3]], np.float32)
    torque = np.array([[-5, -0.], [4, 3], [0, -0.]], np.float32)
    result = _check(execute, device.bind(moment, speed, torque, .4, .8))
    np.testing.assert_array_equal(result.no_response, 1)
    np.testing.assert_array_equal(result.qfrc_actuator, [[-5, -10], [1, 8], [0, 0]])


@pytest.mark.simulator
def test_unit_efficiency(execute):
    from neuron_sim.actuation.drives.drive_power_efficiency import kernel as device

    data = device.bind(np.array([[[1], [2], [-1]]], np.float32), np.ones((1, 1), np.float32),
                       np.array([[3, -5, 2]], np.float32), 1, 1)
    result = _check(execute, data)
    np.testing.assert_array_equal(result.loss_power, 0)
    np.testing.assert_array_equal(result.qfrc_actuator, [[-9]])


def _random(nenv):
    from neuron_sim.actuation.drives.drive_power_efficiency import kernel as device

    rng = np.random.default_rng(161)
    return device.bind(rng.uniform(-2, 2, (nenv, 5, 3)).astype(np.float32),
                       rng.uniform(-1, 1, (nenv, 3)).astype(np.float32),
                       rng.uniform(-2, 2, (nenv, 5)).astype(np.float32),
                       rng.uniform(.4, 1, 5).astype(np.float32), rng.uniform(.5, 1, (nenv, 1)).astype(np.float32))


@pytest.mark.simulator
@pytest.mark.parametrize('nenv, group', [(7, 2), (129, 1)])
def test_dynamic_batch(execute, nenv, group):
    data = _random(nenv)
    data.actuator_moment[-1] = data.actuator_moment[0]
    data.drive_torque[-1] = data.drive_torque[0]
    data.qvel[-1] = -data.qvel[0]
    result = _check(execute, data, group)
    np.testing.assert_array_equal(result.driving[-1], result.regenerating[0])


@pytest.mark.simulator
def test_underflow_does_not_choose_direction(execute):
    from neuron_sim.actuation.drives.drive_power_efficiency import kernel as device

    data = device.bind(np.ones((1, 2, 1), np.float32), np.array([[2.**-80]], np.float32),
                       np.array([[2.**-80, -2.**-80]], np.float32), .5, .25)
    result = _check(execute, data)
    np.testing.assert_array_equal(result.drive_power, 0)
    np.testing.assert_array_equal(result.regenerating, [[0, 1]])


@pytest.mark.simulator
@pytest.mark.parametrize('name', ['drive_efficiency', 'regen_efficiency'])
def test_invalid_even_at_rest(execute, name):
    from neuron_sim.actuation.drives.drive_power_efficiency import kernel as device

    data = _random(8)
    data.qvel[1:7] = 0
    data.drive_torque[1:7] = 0
    values = getattr(data, name).copy()
    values[1:7, 2] = [0, -.1, 1.01, np.inf, -np.inf, np.nan]
    data = data.replace(**{name: values})
    with pytest.raises(ValueError, match='efficiency'):
        numpy_ref.run(*(getattr(data, field) for field in device.BINDING.reads))
    _check(execute, data, invalid=np.array([False] + [True] * 6 + [False]))


@pytest.mark.simulator
def test_nonfinite_isolation(execute):
    data = _random(7)
    data.actuator_moment[1, 3, 1] = np.inf
    data.qvel[3, 0] = np.nan
    data.drive_torque[5, 2] = -np.inf
    _check(execute, data, invalid=np.arange(7) % 2 == 1)


@pytest.fixture(params=[np.float64, np.float32])
def dtype(request):
    return request.param


def _reference_check(moment, qvel, torque, drive, regen):
    inputs = moment, qvel, torque, drive, regen
    before = [np.copy(value) for value in inputs]
    with np.errstate(divide='raise', invalid='raise', over='raise'):
        result = drive_power_efficiency.run(*inputs)
    for value, original in zip(inputs, before, strict=True):
        np.testing.assert_array_equal(value, original)

    dtype = qvel.dtype
    drive, regen = [np.broadcast_to(np.asarray(value, dtype), torque.shape) for value in (drive, regen)]
    matrix, speed, command = (value.astype(np.float64) for value in (moment, qvel, torque))
    velocity = np.einsum('eij,ej->ei', matrix, speed)
    source = velocity * command
    output = np.zeros_like(source)
    force = command.copy()
    for env, channel in np.ndindex(source.shape):
        index = env, channel
        power = source[index]
        if power > 0:
            output[index] = power * drive[index]
        elif power < 0:
            output[index] = power / regen[index]
        else:
            continue
        force[index] = output[index] / velocity[index]
    load = np.einsum('eji,ej->ei', matrix, force)
    ratios = []

    def compare(actual, expected, scale=None):
        assert actual.dtype == dtype and actual.shape == expected.shape
        if scale is None:
            scale = np.abs(expected)
        bound = 16 * np.finfo(dtype).eps * (scale + 1)
        ratio = np.max(np.abs(actual.astype(float) - expected) / bound, initial=0)
        assert ratio <= 1
        ratios.append(ratio)

    compare(result.actuator_velocity, velocity, np.abs(matrix * speed[:, None, :]).sum(axis=2))
    compare(result.actuator_force, force)
    compare(result.drive_power, source)
    compare(result.output_power, output)
    compare(result.loss_power, source - output, np.abs(source) + np.abs(output))
    compare(result.qfrc_actuator, load, np.abs(matrix * force[..., None]).sum(axis=1))
    compare((result.qfrc_actuator * qvel).sum(axis=1), output.sum(axis=1), np.abs(load * speed).sum(axis=1))
    assert np.all(result.loss_power >= 0)
    idle = source == 0
    np.testing.assert_array_equal(result.actuator_force[idle], torque[idle])
    for power in (result.drive_power, result.output_power, result.loss_power):
        np.testing.assert_array_equal(power[idle], 0)
    return result


@pytest.mark.parametrize('gear', [2, -2])
@pytest.mark.parametrize('speed, torque', [(3, 4), (-3, 4), (-3, -4), (3, -4)])
def test_reference_quadrants(dtype, gear, speed, torque):
    result = _reference_check(np.array([[[gear]]], dtype), np.array([[speed]], dtype), np.array([[torque]], dtype),
                              0.75, 0.5)
    driving = gear * speed * torque > 0
    assert result.output_power.item() == (18 if driving else -48)
    assert result.loss_power.item() == (6 if driving else 24)


def test_reference_shared_axes(dtype):
    moment = np.array([[[1, 2], [1, 2], [-2, 1], [0, 0]]], dtype)
    result = _reference_check(moment, np.array([[2, 1]], dtype), np.array([[4, -4, 2, 7]], dtype), 0.75, 0.5)
    np.testing.assert_array_equal(result.actuator_force, [[3, -8, 4, 7]])
    np.testing.assert_array_equal(result.qfrc_actuator, [[-13, -6]])
    np.testing.assert_array_equal(result.loss_power, [[4, 16, 6, 0]])


def test_static_and_zero_command(dtype):
    moment = np.array([[[1, 2], [1, 0]], [[1, 0], [0, -2]]], dtype)
    result = _reference_check(moment, np.array([[2, -1], [0, 0]], dtype), np.array([[-5, 0], [4, 3]], dtype),
                              0.4, 0.8)
    np.testing.assert_array_equal(result.qfrc_actuator, [[-5, -10], [4, -6]])


def test_reference_unit_efficiency(dtype):
    torque = np.array([[3, -5, 2]], dtype)
    result = _reference_check(np.array([[[1], [2], [-1]]], dtype), np.array([[1]], dtype), torque, 1, 1)
    np.testing.assert_array_equal(result.actuator_force, torque)
    np.testing.assert_array_equal(result.loss_power, 0)
    np.testing.assert_array_equal(result.qfrc_actuator, [[-9]])


@pytest.mark.parametrize('nenv', [1, 7, 129])
def test_batched_transmission(dtype, nenv):
    rng = np.random.default_rng(61)
    moment = rng.uniform(-2, 2, (nenv, 5, 3)).astype(dtype)
    qvel = rng.uniform(-1, 1, (nenv, 3)).astype(dtype)
    torque = rng.uniform(-2, 2, (nenv, 5)).astype(dtype)
    drive = rng.uniform(0.4, 1, 5).astype(dtype)
    regen = rng.uniform(0.5, 1, (nenv, 1)).astype(dtype)
    _reference_check(moment, qvel, torque, drive, regen)


@pytest.mark.parametrize('direction', [0, 1])
@pytest.mark.parametrize('invalid', [0, -0.1, 1.01, np.inf, -np.inf, np.nan])
def test_reference_invalid_even_at_rest(dtype, direction, invalid):
    efficiencies = [1, 1]
    efficiencies[direction] = [0.5, invalid]
    with pytest.raises(ValueError, match='efficiency'):
        drive_power_efficiency.run(np.ones((1, 2, 1), dtype), np.zeros((1, 1), dtype), np.zeros((1, 2), dtype),
                                   *efficiencies)
