import math
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest

from neuron_sim import ops
from neuron_sim.actuation.drives.drive_parameter_drift.reference import DriveHistory, drive_parameter_drift
from neuron_sim.io.randomization.env_random_stream.reference import env_random_stream
from tests.support import compiled as compiled_support


@pytest.fixture(params=[np.float32, np.float64])
def dtype(request):
    return request.param


def case(dtype, size=7):
    rng = np.random.default_rng(79)
    return dict(
        actuator_moment=np.tile(dtype([[1, -0.5], [-0.25, 1]]), (size, 1, 1)),
        qvel=rng.uniform(-1, 1, (size, 2)).astype(dtype),
        voltage=rng.uniform(-5, 5, (size, 2)).astype(dtype),
        timestep=np.linspace(0.01, 0.25, size, dtype=dtype),
        baseline=dtype([[2, 0.5, 0.125], [1, 0.75, 0.25]]),
        bounds=dtype([[[1, 3], [0.25, 1], [0, 0.5]], [[0.5, 2], [0.5, 1], [0, 0.375]]]),
        tau=dtype([[0.7, 0.4, 1], [2, 0.3, 0.25]]), sigma=dtype([[0.4, 0.2, 0.1], [0.2, 0.1, 0.2]]),
        inductance=dtype([0.3, 0]), voltage_limit=dtype([3, 2]), current_limit=dtype([1, 1.25]),
        innovation=rng.standard_normal((size, 6)).astype(dtype),
    )


def scalar(data, previous, frozen, reset):
    size = len(frozen)
    params = np.empty((size, 2, 3))
    current, velocity, force, load, copper, viscous = np.zeros((6, size, 2))
    for row in range(size):
        step = float(data['timestep'][row])
        for motor in range(2):
            for channel in range(3):
                index = (motor, channel)
                base = float(data['baseline'][index])
                value = base if reset[row] else previous[0][row, motor, channel]
                if not frozen[row] and step:
                    if 'mixing' in data:
                        sample = math.fsum(float(weight) * float(draw) for weight, draw in
                                           zip(data['mixing'][index], data['innovation'][row], strict=True))
                    else:
                        sample = float(data['innovation'][row, 3 * motor + channel])
                    decay = math.exp(-step / float(data['tau'][index]))
                    value = decay * value + (1 - decay) * base
                    value += float(data['sigma'][index]) * math.sqrt(1 - decay**2) * sample
                    low, high = map(float, data['bounds'][index])
                    value = min(high, max(low, value))
                params[row, motor, channel] = value
            resistance, constant, damping = params[row, motor]
            moment = data['actuator_moment'][row, motor]
            speed = sum(float(moment[axis]) * float(data['qvel'][row, axis]) for axis in range(2))
            velocity[row, motor] = speed
            amps = 0 if reset[row] else previous[1][row, motor]
            if not frozen[row]:
                limit = float(data['voltage_limit'][motor])
                volts = max(-limit, min(limit, float(data['voltage'][row, motor])))
                steady = (volts - speed * constant) / resistance
                inductance = float(data['inductance'][motor])
                decay = math.exp(-step * resistance / inductance) if inductance else 0
                limit = float(data['current_limit'][motor])
                amps = min(limit, max(-limit, decay * amps + (1 - decay) * steady))
            current[row, motor] = amps
            force[row, motor] = constant * amps - damping * speed
            copper[row, motor] = resistance * amps**2
            viscous[row, motor] = damping * speed**2
            for axis in range(2):
                load[row, axis] += float(moment[axis]) * force[row, motor]
    return params, current, velocity, force, load, copper, viscous


def arrays(result):
    return (*result.history, *result[1:])


def exact(actual, expected):
    assert actual.dtype == expected.dtype and actual.shape == expected.shape
    assert actual.tobytes() == expected.tobytes()


@pytest.mark.parametrize('size', [1, 7, 129])
@pytest.mark.parametrize('mixed', [False, True])
def test_frames(dtype, size, mixed):
    data = case(dtype, size)
    if mixed:
        data['mixing'] = dtype([[[1, 0, 0], [-0.6, 0.8, 0], [0, 0, 1]],
                                [[0, 1, 0], [1, 0, 0], [0, 0.8, -0.6]]])
    rows = np.arange(size)
    history = reference = None
    rng = np.random.default_rng(49079)
    worst = 0
    for frame in range(6):
        frozen = (rows + frame) % 5 == 3
        reset = (frame == 0) | ((frame == 4) & (rows % 3 == 1))
        data['innovation'] = rng.normal(size=(size, 3 if mixed else 6)).astype(dtype)
        data['voltage'] *= dtype(-0.875)
        data['timestep'] = np.roll(data['timestep'], 1) * dtype(0.875)
        if frame == 2:
            data['timestep'][::4] = 0
        result = drive_parameter_drift(**data, history=history, frozen=frozen, reset=reset)
        reference = scalar(data, reference, frozen, reset)
        for actual, expected in zip(arrays(result), reference, strict=True):
            assert actual.dtype == dtype and actual.shape == expected.shape
            error = np.abs(actual - expected) / (16 * np.finfo(dtype).eps * (1 + np.abs(expected)))
            assert np.max(error) <= 1
            worst = max(worst, np.max(error))
        history = result.history


def test_saturation_then_decay(dtype):
    data = case(dtype, 2)
    data['innovation'][:] = dtype([[-1e4], [1e4]])
    first = drive_parameter_drift(**data).history
    exact(first.parameters, np.moveaxis(data['bounds'], -1, 0))
    data['sigma'].fill(0)
    data['timestep'] = data['tau'][0, 0] * math.log(2)
    second = drive_parameter_drift(**data, history=first).history
    exact(second.parameters[:, 0, 0], dtype([1.5, 2.5]))
    fresh = drive_parameter_drift(**data).history
    exact(fresh.parameters, np.broadcast_to(data['baseline'], fresh.parameters.shape))


def test_zero_time_and_freeze(dtype):
    data = case(dtype, 2)
    saved = drive_parameter_drift(**data).history
    data['voltage'][:] = [3, -2]
    data['qvel'].fill(0)
    data['timestep'] = 0
    held = drive_parameter_drift(**data, history=saved).history
    exact(held.parameters, saved.parameters)
    exact(held.current[:, 0], saved.current[:, 0])
    exact(held.current[:, 1], np.maximum(-2 / saved.parameters[:, 1, 0], dtype(-1.25)))
    data['timestep'] = 1
    frozen = drive_parameter_drift(**data, history=saved, frozen=True, reset=np.array([False, True]))
    exact(frozen.history.parameters[0], saved.parameters[0])
    exact(frozen.history.current[0], saved.current[0])
    exact(frozen.history.parameters[1], data['baseline'])
    exact(frozen.history.current[1], np.zeros(2, dtype=dtype))
    exact(frozen.actuator_force, frozen.history.current * frozen.history.parameters[..., 1])


def test_current_limits_and_release(dtype):
    data = case(dtype, 2)
    data['sigma'].fill(0)
    data['qvel'].fill(0)
    data['timestep'] = 10
    data['voltage'][:] = [[100, -100], [-100, 100]]
    limited = drive_parameter_drift(**data).history
    exact(limited.current, dtype([[1, -1.25], [-1, 1.25]]))
    data['voltage'].fill(0)
    data['timestep'] = data['inductance'][0] * math.log(2) / 2
    released = drive_parameter_drift(**data, history=limited)
    exact(released.history.current, dtype([[0.5, 0], [-0.5, 0]]))
    exact(released.qfrc_actuator, dtype([[0.25, -0.125], [-0.25, 0.125]]))


def test_episode_and_replay(dtype):
    data = case(dtype)
    ids = np.arange(7, dtype=np.uint32) + 40
    episodes = np.zeros_like(ids)
    counts = np.zeros(7, dtype=np.uint64)
    reset = ids % 3 == 0
    frozen = ids % 3 == 1

    def frame(history, positions, pause=False, restart=False):
        selected = np.full(7, True) & ~np.asarray(pause)
        _, unit, updated = env_random_stream(79, ids, episodes, 31, positions, size=6, selected=selected, dtype=dtype)
        data['innovation'] = (unit - dtype(0.5)) * dtype(math.sqrt(12))
        return drive_parameter_drift(**data, history=history, frozen=pause, reset=restart), updated

    first, counts = frame(None, counts)
    snapshot = DriveHistory(*(field.copy() for field in first.history))
    episodes[reset] += 1
    counts[reset] = 0
    second, updated = frame(first.history, counts, frozen, reset)
    fresh, _ = frame(None, counts)
    continuous, _ = frame(snapshot, counts)
    exact(updated, counts + (~frozen) * np.uint64(6))
    for old, saved, new, clean, uninterrupted in zip(first.history, snapshot, second.history, fresh.history,
                                                    continuous.history, strict=True):
        exact(old, saved)
        assert not np.shares_memory(old, new)
        exact(new[frozen], saved[frozen])
        exact(new[reset], clean[reset])
        keep = ~(reset | frozen)
        exact(new[keep], uninterrupted[keep])
    third, end = frame(second.history, updated)
    replay, positions = frame(snapshot, counts, frozen, reset)
    again, replay_end = frame(replay.history, positions)
    exact(end, replay_end)
    for actual, expected in zip(arrays(again), arrays(third), strict=True):
        exact(actual, expected)


@pytest.mark.parametrize(('field', 'value'), [('bounds', 0), ('tau', 0), ('sigma', -1), ('inductance', -1),
                                             ('innovation', np.nan), ('timestep', -0.1), ('current_limit', -1)])
def test_invalid(dtype, field, value):
    data = case(dtype)
    data[field].flat[0] = value
    with pytest.raises(ValueError):
        drive_parameter_drift(**data)


def _run(model, kernel, data, compiler, folder):
    from neuron_sim.runtime import conv as _conv
    from neuron_sim.actuation.drives.drive_parameter_drift import kernel as drift
    from tests.support import kernel_contract_checks as _testing

    if compiler is None:
        with _testing.simulator_only():
            result, info = _conv.run_segment(model, data, drift.BINDING.segment)
        assert info['executed'] == 'simulator' and info['kernel_module'] == ops.label('drive_parameter_drift', 'kernel')
        return result

    def compiled(*args):
        artifacts = folder / str(launch.call_count)
        artifacts.mkdir(parents=True)
        neff, outputs = compiler.compile_trn2(kernel.function, *args, artifacts_dir=str(artifacts),
                                              simulate_compiled=True)
        assert neff and Path(neff).stat().st_size
        return outputs

    with patch.object(kernel, 'simulate_batch', side_effect=compiled) as launch:
        result = kernel.simulate(data)
    assert launch.call_count == (data.nenv + 127) // 128
    return result


def _frame(case, nenv, frame, rng):
    def sample(width, magnitude):
        return rng.uniform(-magnitude, magnitude, (nenv, width)).astype(np.float32)

    index = np.arange(nenv)
    step = np.roll(np.linspace(0.012, 0.28, nenv, dtype=np.float32), frame) * (frame + 1)
    frozen = np.zeros(nenv, bool)
    reset = np.zeros(nenv, bool)
    sigma = np.float32([[0.4, 0.2, 0.1], [0.2, 0.1, 0.2]])
    voltage = sample(2, 4)
    mixing = None if case in ('independent', 'limits') else rng.uniform(-1, 1, (2, 3, 4)).astype(np.float32)
    innovation = sample(6 if mixing is None else 4, 1.8)
    if case == 'limits':
        if not frame:
            innovation[:] = np.where(index[:, None] % 2, -1e4, 1e4)
            voltage[:] = [100, -100]
            step.fill(10)
        else:
            voltage.fill(0)
            innovation.fill(0)
    if case == 'silent' and frame:
        sigma.fill(0)
    if case == 'pause' and frame:
        frozen = (index + frame) % 3 != 0
        reset = (index + frame) % 2 == 0
    if case == 'short' and frame:
        step[::2] = 0
        step[1::2] = 1e-8
    if case == 'reorder' and frame:
        frozen = index % 5 == 0
        reset = index % 7 == 1
    return dict(actuator_moment=sample(6, 1).reshape(nenv, 2, 3), qvel=sample(3, 1), voltage=voltage,
                timestep=step, baseline=np.float32([[2, 0.5, 0.125], [1, 0.75, 0.25]]),
                bounds=np.float32([[[1, 3], [0.25, 1], [0, 0.5]], [[0.5, 2], [0.5, 1], [0, 0.375]]]),
                tau=np.float32([[0.7, 0.4, 1], [2, 0.3, 0.25]]), sigma=sigma, inductance=np.float32([0.3, 0]),
                voltage_limit=np.float32([3, 2]), current_limit=np.float32([1, 1.25]), innovation=innovation,
                mixing=mixing, frozen=frozen, reset=reset)


def _exact(actual, expected):
    np.testing.assert_array_equal(actual.view(np.uint32), expected.view(np.uint32))


def _check(result, expected, data, args):
    from neuron_sim.actuation.drives.drive_parameter_drift import kernel as drift

    moment = args['actuator_moment'].astype(float)
    parameters = expected.history.parameters.astype(float)
    terms = dict(actuator_velocity=np.abs(moment * args['qvel'][:, None]).sum(axis=2),
                 actuator_force=np.abs(parameters[..., 1] * expected.history.current)
                 + np.abs(parameters[..., 2] * expected.actuator_velocity),
                 qfrc_actuator=np.abs(moment * expected.actuator_force[..., None]).sum(axis=1))
    for name, reference in zip(drift.BINDING.writes, (*expected.history, *expected[1:]), strict=True):
        actual = getattr(result, name)
        assert actual.shape == reference.shape and actual.dtype == reference.dtype == np.float32
        error = np.abs(actual.astype(float) - reference)
        scale = terms.get(name, np.abs(reference.astype(float)))
        ratio = error / (16 * float(np.finfo(np.float32).eps) * (1 + scale))
        worst = np.unravel_index(ratio.argmax(), ratio.shape)
        assert ratio.max() <= 1, (name, worst, actual[worst], reference[worst])
    frozen, reset = args['frozen'], args['reset']
    zero = args['timestep'] == 0
    held = frozen | zero
    prior = np.where(reset[:, None, None], args['baseline'], data.parameters)
    _exact(result.parameters[held], prior[held])
    held = frozen[:, None] | (zero[:, None] & (args['inductance'] > 0))
    prior = np.where(reset[:, None], np.float32(0), data.current)
    _exact(result.current[held], prior[held])
    for side in range(2):
        clipped = expected.history.parameters == args['bounds'][..., side]
        _exact(result.parameters[clipped], expected.history.parameters[clipped])
    clipped = np.abs(expected.history.current) == args['current_limit']
    _exact(result.current[clipped], expected.history.current[clipped])


@pytest.mark.parametrize('level', [pytest.param('nki', marks=pytest.mark.simulator),
                                   pytest.param('trn2', marks=pytest.mark.compiled)])
@pytest.mark.parametrize(('case', 'nenv', 'frames'), [
    ('independent', 1, 2), ('correlated', 7, 3), ('limits', 7, 2), ('silent', 7, 3),
    ('pause', 7, 4), ('short', 7, 2), ('reorder', 129, 3),
])
def test_trajectory(level, case, nenv, frames, tmp_path):
    from neuron_sim.runtime import conv as _conv
    from neuron_sim.actuation.drives.drive_parameter_drift import kernel as drift

    compiler = None
    if level == 'trn2':
        compiler = compiled_support.fresh()
    rng = np.random.default_rng(179 + nenv)
    model = drift.DriveSpec(2, 3, 6 if case in ('independent', 'limits') else 4)
    kernel = drift.build(model)
    assert 0 < kernel.sbuf_peak <= _conv.CAPACITY
    history = reference = None
    for frame in range(frames):
        args = _frame(case, nenv, frame, rng)
        if case == 'reorder' and frame:
            order = np.roll(np.arange(nenv), 1)
            history = DriveHistory(*(field[order] for field in history))
            reference = DriveHistory(*(field[order] for field in reference))
        data = drift.bind(**args, history=history)
        saved = (data.parameters.copy(), data.current.copy())
        assert drift.build(model) is kernel
        result = _run(model, kernel, data, compiler, tmp_path / str(frame))
        _exact(data.parameters, saved[0])
        _exact(data.current, saved[1])
        expected = drive_parameter_drift(**args, history=reference)
        _check(result, expected, data, args)
        history = DriveHistory(result.parameters, result.current)
        reference = expected.history
