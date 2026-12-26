"""Independent frequency response, sample recurrence and implicit drive balances."""

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from neuron_sim.actuation.drives.drive_notch_response import reference as drive_notch_response
from neuron_sim.actuation.drives.drive_notch_response import reference as numpy_ref
from tests.support import compiled


def _reference_check(actual, reference, dtype):
    assert actual.shape == reference.shape and actual.dtype == dtype
    bound = 16 * np.finfo(dtype).eps * (1 + abs(reference))
    ratio = np.max(abs(actual.astype(float) - reference) / bound)
    assert ratio <= 1


def _model(dtype):
    return tuple(np.array(values, dtype) for values in (
        [1.5, -1], [0.5, 1], [4, 2], [0.25, 0.5], [[-0.5, 0.75], [-0.75, 0.5]],
    ))


def _reference_drive(state, request, applied, inverse, dt, model):
    gear, inertia, spring, damper, bounds = (field.astype(float) for field in model)
    motor = np.clip(request, *bounds.T)
    rotor, stretch, load = state
    matrix = np.zeros((*request.shape, 3, 3))
    matrix[..., 0, 0] = inertia
    matrix[..., 0, 2] = dt
    matrix[..., 1, 1] = 1
    matrix[..., 1, 2] = -dt * inverse * gear
    matrix[..., 2, 0] = -(damper + dt * spring)
    matrix[..., 2, 1] = gear * (damper + dt * spring)
    matrix[..., 2, 2] = 1
    rhs = np.stack((inertia * rotor + dt * motor, load + dt * inverse * applied, spring * stretch), axis=-1)
    rotor, load, force = np.moveaxis(np.linalg.solve(matrix, rhs[..., None])[..., 0], -1, 0)
    return rotor, stretch + dt * (rotor - gear * load), load, motor, force, gear * force


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('scenario', ['constant', 'impulse', 'switch', 'bypass', 'mixed'])
def test_trajectory(dtype, scenario):
    nenv = {'mixed': 129, 'switch': 7}.get(scenario, 1)
    shape = (nenv, 2)
    rng = np.random.default_rng(97)
    model = _model(dtype)
    state = rng.uniform(-0.1, 0.1, (3, *shape)).astype(dtype)
    expected_state = state.astype(float)
    inverse = rng.uniform(0.25, 1, shape).astype(dtype)
    inverse[::4, 1] = 0
    history = None
    if scenario in ('switch', 'mixed'):
        history = rng.uniform(-0.3, 0.3, (*shape, 4)).astype(dtype)
        history.setflags(write=False)
    past = np.zeros((*shape, 4)) if history is None else history.astype(float)
    inputs = [past[..., 1], past[..., 0]]
    outputs = [past[..., 3], past[..., 2]]
    for tick in range(16):
        ctrl = rng.uniform(-1.5, 1.5, shape).astype(dtype)
        applied = rng.uniform(-0.5, 0.5, shape).astype(dtype)
        dt = 1 / 128
        center = np.array([24, 32], dtype)
        width = np.array([10, 14], dtype)
        enabled = np.full(shape, scenario != 'bypass')
        reset = np.zeros(nenv, bool)
        if scenario == 'constant':
            ctrl[:] = [0.25, -0.375]
        elif scenario == 'impulse':
            ctrl[:] = [2, -2] if tick == 0 else 0
        elif scenario in ('switch', 'mixed'):
            if tick >= 3:
                center = center[::-1]
            if tick >= 5:
                width = width + 4
            if tick >= 7:
                dt = 1 / 96
            if scenario == 'mixed':
                center = center + (np.arange(nenv)[:, None] % 5).astype(dtype)
                enabled = (np.arange(nenv)[:, None] + tick + np.arange(2)) % 5 >= 2
                reset[::3] = tick == 8
        result = drive_notch_response.step(*state, ctrl, applied, inverse, dt, *model, center_hz=center,
                                           bandwidth_hz=width, history=history, enabled=enabled, reset=reset)
        for sample in (*inputs[-2:], *outputs[-2:]):
            sample[reset] = 0
        expected_state[:, reset] = 0
        angle = np.pi * dt * width.astype(float)
        cosine, sine = np.cos(angle), np.sin(angle)
        cross = 2 * cosine * np.cos(2 * np.pi * dt * center.astype(float))
        terms = np.broadcast_arrays(cosine, -cross, cosine, -cross, cosine - sine)
        coefficients = np.stack(terms, axis=-1) / (cosine + sine)[:, None]
        _reference_check(result.coeff, np.broadcast_to(coefficients, (*shape, 5)), dtype)
        current = ctrl.astype(float)
        numerator = cosine * (current + inputs[-2]) + cross * (outputs[-1] - inputs[-1])
        filtered = (numerator - (cosine - sine) * outputs[-2]) / (cosine + sine)
        request = np.where(enabled, filtered, current)
        expected = _reference_drive(expected_state, request, applied.astype(float), inverse.astype(float), dt, model)
        for actual, target in zip(result[:6], expected, strict=True):
            _reference_check(actual, target, dtype)
        _reference_check(result.filtered_ctrl, request, dtype)
        _reference_check(result.history, np.stack((current, inputs[-1], request, outputs[-1]), axis=-1), dtype)
        np.testing.assert_array_equal(result.filtered_ctrl[~enabled], ctrl[~enabled])
        np.testing.assert_array_equal(result.history[..., 0], ctrl)
        np.testing.assert_array_equal(result.history[..., 2], result.filtered_ctrl)
        np.testing.assert_array_equal(result.motor_torque, np.clip(result.filtered_ctrl, *model[-1].T))
        np.testing.assert_array_equal(result.qvel[::4, 1], expected[2][::4, 1])
        inputs.append(current)
        outputs.append(request)
        expected_state = np.stack(expected[:3])
        state, history = result[:3], result.history


def _step(ctrl, **kwargs):
    zero = np.zeros_like(ctrl)
    options = dict(center_hz=24, bandwidth_hz=12, timestep=1 / 128)
    options.update(kwargs)
    return drive_notch_response.step(zero, zero, zero, ctrl, zero, zero, options.pop('timestep'),
                                     *_model(ctrl.dtype), **options)


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('frequency', [0, 8, 24, 28, 52, 64])
def test_transfer(dtype, frequency):
    omega = 2 * np.pi * frequency / 128
    delta = np.cos(omega) - np.cos(2 * np.pi * 24 / 128)
    transfer = delta / (delta + 1j * np.tan(np.pi * 12 / 128) * np.sin(omega))
    phasor = np.array([[0.25, 0.25j]]) * np.exp(1j * omega * np.arange(-2, 32)[:, None, None])
    signal, output = phasor.real, (transfer * phasor).real
    history = np.stack((signal[1], signal[0], output[1], output[0]), axis=-1).astype(dtype)
    for sample, expected in zip(signal[2:], output[2:], strict=True):
        result = _step(sample.astype(dtype), history=history)
        _reference_check(result.filtered_ctrl, expected, dtype)
        _reference_check(result.motor_torque, expected, dtype)
        history = result.history
    delay = np.exp(-1j * omega)
    b0, b1, b2, a1, a2 = np.moveaxis(result.coeff.astype(float), -1, 0)
    response = (b0 + b1 * delay + b2 * delay**2) / (1 + a1 * delay + a2 * delay**2)
    assert result.coeff.dtype == dtype
    _reference_check(response.real.astype(dtype), np.full(sample.shape, transfer.real), dtype)
    _reference_check(response.imag.astype(dtype), np.full(sample.shape, transfer.imag), dtype)


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('invalid', [
    dict(timestep=0), dict(timestep=np.nan), dict(center_hz=64), dict(center_hz=-1),
    dict(bandwidth_hz=0), dict(bandwidth_hz=np.inf), dict(center_hz=[1, 2, 3]),
    dict(enabled=1), dict(reset=1), dict(history=np.zeros((1, 2, 3))),
])
def test_invalid(dtype, invalid):
    with pytest.raises(ValueError):
        _step(np.ones((1, 2), dtype), **invalid)


def _launch(kernel, data, compiler, directory):
    nenv, axes = data['ctrl'].shape
    fields = {}
    for name, shape in zip(kernel.reads, kernel.shapes, strict=True):
        value = data[name][:, None] if name == 'reset' else data[name]
        target = (nenv, axes) if shape[-1] == 1 else (nenv, axes, shape[-1])
        fields[name] = np.broadcast_to(value, target)
    chunks = []
    for index, args in enumerate(kernel.batches(SimpleNamespace(nenv=nenv, **fields))):
        if compiler is None:
            outputs = kernel.simulate_batch(*args)
        else:
            folder = directory / str(index)
            folder.mkdir(parents=True)
            neff, outputs = compiler.compile_trn2(kernel.function, *args, artifacts_dir=str(folder),
                                                  simulate_compiled=True)
            assert neff and Path(neff).stat().st_size > 0
        chunks.append(outputs)
    result = {}
    for name, parts in zip(kernel.writes, zip(*chunks, strict=True), strict=True):
        width = {'history': 4, 'coeff': 5}.get(name, 1)
        assert all(part.shape == (128, kernel.G, axes, width) for part in parts)
        values = np.concatenate(parts).reshape(-1, axes, width)[:nenv]
        result[name] = values[..., 0] if width == 1 else values
    return result


def _same_bits(actual, expected):
    np.testing.assert_array_equal(actual.view(np.uint32), expected.view(np.uint32))


def _kernel_check(actual, expected, data):
    worst = 0.
    for name, reference in expected._asdict().items():
        result = actual[name]
        assert result.dtype == reference.dtype == np.float32 and result.shape == reference.shape
        error = np.abs(result.astype(float) - reference)
        ratio = error / (16 * float(np.finfo(np.float32).eps) * (1 + np.abs(reference.astype(float))))
        index = np.unravel_index(ratio.argmax(), ratio.shape)
        assert ratio.max() <= 1, (name, index, result[index], reference[index], ratio.max())
        worst = max(worst, float(ratio.max()))
    bypass = ~data['enabled']
    request = actual['filtered_ctrl']
    _same_bits(request[bypass], data['ctrl'][bypass])
    _same_bits(actual['motor_torque'], np.clip(request, *data['ctrlrange'].T))
    _same_bits(actual['history'][..., 0], data['ctrl'])
    _same_bits(actual['history'][..., 2], request)
    previous = np.where(data['reset'][:, None, None], 0, data['history'])
    _same_bits(actual['history'][..., 1::2], previous[..., ::2])
    fixed = data['load_invweight'] == 0
    _same_bits(actual['qvel'][fixed], expected.qvel[fixed])
    return worst


@pytest.mark.simulator
@pytest.mark.compiled
@pytest.mark.parametrize('level', ['nki', 'trn2'])
@pytest.mark.parametrize(('case', 'nenv', 'frames'), [
    ('step', 1, 4), ('periodic', 7, 8), ('bypass', 7, 4), ('dynamic', 7, 4),
    ('repeat', 7, 2), ('tail', 129, 2),
])
def test_response(level, case, nenv, frames, tmp_path):
    from neuron_sim.actuation.drives.drive_notch_response import kernel as notch

    compiler = None
    if level == 'trn2':
        compiler = compiled.fresh()
    kernel = notch.build(nu=2)
    rng = np.random.default_rng(197)
    shape = (nenv, 2)

    def sample(size=shape):
        return rng.uniform(-0.4, 0.4, size).astype(np.float32)

    data = dict(rotor_velocity=sample(), deflection=sample(), qvel=sample(), ctrl=sample(),
                qfrc_applied=sample(), load_invweight=np.abs(sample()), timestep=1 / 128,
                gear=np.array([1.5, -1.25], np.float32), rotor_inertia=np.array([0.45, 1.2], np.float32),
                stiffness=np.array([4, 2], np.float32), damping=np.array([0.25, 0.5], np.float32),
                ctrlrange=np.array([[-0.5, 0.75], [-0.75, 0.5]], np.float32), center_hz=[32, 24],
                bandwidth_hz=12, history=sample((*shape, 4)), enabled=np.ones(shape, bool), reset=np.zeros(nenv, bool))
    data['load_invweight'][::3, 1] = 0
    reference = data.copy()
    worst = 0.
    for frame in range(frames):
        if case == 'step':
            data['reset'][:] = frame == 0
            data['ctrl'][:] = [2, -2] if frame else 0
        elif case == 'periodic':
            data['reset'][:] = frame == 0
            data['ctrl'][:] = 0.4 * np.cos(2 * np.pi * frame * np.array([32, 8]) / 128)
        elif case in ('bypass', 'tail'):
            data['enabled'][:] = (np.arange(nenv)[:, None] + np.arange(2) + frame) % 3 != 0
            data['reset'][::4] = frame == 1
            data['ctrl'][:] = 4 * sample()
        elif case == 'dynamic':
            data['timestep'] = 1 / (128 if frame < 2 else 96)
            data['center_hz'] = np.array([21, 30]) + np.arange(nenv)[:, None] + frame
            data['bandwidth_hz'] = [7 + frame, 14 - frame]
            data['ctrl'][:] = sample()
        reference.update({name: data[name] for name in ('timestep', 'center_hz', 'bandwidth_hz')})
        actual = _launch(kernel, data, compiler, tmp_path / str(frame))
        expected = numpy_ref.step(**reference)
        worst = max(worst, _kernel_check(actual, expected, data))
        if case == 'repeat':
            if frame == 0:
                first = actual
            else:
                for name in first:
                    _same_bits(actual[name], first[name])
        else:
            for name in ('rotor_velocity', 'deflection', 'qvel', 'history'):
                data[name] = actual[name]
                reference[name] = getattr(expected, name)
