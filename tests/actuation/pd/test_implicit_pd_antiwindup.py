"""Dense end-state equations and scalar integral histories.

Check both physical backends against independently advanced float32 histories.
"""

from pathlib import Path

import numpy as np
import pytest

from neuron_sim.actuation.pd.implicit_pd_antiwindup import reference as implicit_pd_antiwindup
from neuron_sim.actuation.pd.implicit_pd_antiwindup import reference as numpy_ref
from neuron_sim.actuation.pd.implicit_pd_coupled import reference as implicit_pd_coupled


def _inputs(dtype, nenv=1):
    index = np.arange(nenv)
    scale = (1 + index % 9 / 16).astype(dtype)
    mass = np.array([[2, -0.5, 0.25], [-0.5, 3, 1], [0.25, 1, 2]], dtype)
    return dict(
        inertia=mass * scale[:, None, None], qpos=[0.25, -0.5, 0], qvel=[-0.25, 0.5, 0.125],
        target_qpos=[1, -1, 0.25], target_qvel=[0, -0.25, 0.5], kp=[4, 3, 2], kd=[1, 2, 1],
        qfrc_applied=scale[:, None] * np.array([0.5, -1, 0.25], dtype), timestep=scale / 16,
        integral=scale[:, None] * np.array([0.25, -0.125, 0.5], dtype), ki=[2, 1, 3],
        integral_min=-2, integral_max=1.5, backcalc=[2, 1, 0.5], conditional=False,
        force_min=[-1, -1.25, -2], force_max=[1, 1, 3], enabled=True, reset=False,
    )


def _reference(data, position, velocity, history):
    mass = data['inertia'].astype(float)
    shape = mass.shape[:2]
    params = {key: np.broadcast_to(np.asarray(value, mass.dtype), shape) for key, value in data.items()
              if key not in ('inertia', 'timestep', 'reset')}
    reset = np.asarray(data['reset'])
    clear = np.broadcast_to(reset[:, None] if reset.ndim == 1 else reset, shape)
    raw, force, acc, updated = np.empty((4, *shape))
    identity = np.eye(shape[1])
    for env, matrix in enumerate(mass):
        dt = float(data['timestep'][env])
        row = {key: values[env] for key, values in params.items()}
        stiffness = np.diag(row['kp'] * row['enabled'])
        damping = np.diag(row['kd'] * row['enabled'])
        bias = np.zeros(shape[1])
        for axis in range(shape[1]):
            if row['enabled'][axis] and row['ki'][axis] and not clear[env, axis]:
                bias[axis] = min(row['integral_max'][axis], max(row['integral_min'][axis], history[env, axis]))
        system = np.block([[matrix, -dt * identity], [dt * stiffness + damping, identity]])
        rhs = np.concatenate((matrix @ velocity[env] + dt * row['qfrc_applied'],
                              stiffness @ (row['target_qpos'] - position[env]) + damping @ row['target_qvel'] + bias))
        raw[env] = np.linalg.solve(system, rhs)[shape[1]:]
        for axis, request in enumerate(raw[env]):
            limited = min(row['force_max'][axis], max(row['force_min'][axis], request))
            force[env, axis] = limited if row['enabled'][axis] else 0
        acc[env] = np.linalg.solve(matrix, force[env] + row['qfrc_applied'])
        end = position[env] + dt * velocity[env] + dt**2 * acc[env]
        for axis in range(shape[1]):
            if clear[env, axis]:
                updated[env, axis] = 0
            elif not row['enabled'][axis] or not row['ki'][axis]:
                updated[env, axis] = history[env, axis]
            else:
                excess = raw[env, axis] - force[env, axis]
                delta = dt * row['ki'][axis] * (row['target_qpos'][axis] - end[axis])
                value = bias[axis] - dt * row['backcalc'][axis] * excess
                if not row['conditional'][axis] or excess * delta <= 0:
                    value += delta
                updated[env, axis] = min(row['integral_max'][axis], max(row['integral_min'][axis], value))
    saturated = ((raw > params['force_max']) | (raw < params['force_min'])) & params['enabled'].astype(bool)
    return raw, force, acc, saturated, updated


@pytest.mark.parametrize('dtype', [np.float64, np.float32])
@pytest.mark.parametrize('nenv', [1, 7, 129])
@pytest.mark.parametrize('conditional', [False, True])
def test_reversal(dtype, nenv, conditional):
    data = _inputs(dtype, nenv)
    index = np.arange(nenv)
    data['conditional'] = conditional
    data['enabled'] = np.column_stack((index % 5 != 4, index % 3 != 2, index % 7 != 6))
    shape = (nenv, 3)
    position, velocity, history = (np.broadcast_to(data[key], shape).astype(float)
                                   for key in ('qpos', 'qvel', 'integral'))
    dt = data['timestep'][:, None]
    worst = near = 0
    for frame in range(16):
        if frame == 8:
            data['target_qpos'] = [-1, 1, -0.25]
        data['reset'] = (frame == 5) & (index % 11 == 7)
        expected = _reference(data, position, velocity, history)
        result = implicit_pd_antiwindup.run(**data)
        for actual, reference in zip(result, expected, strict=True):
            assert actual.shape == shape
            if reference.dtype == bool:
                np.testing.assert_array_equal(actual, reference, strict=True)
            else:
                assert actual.dtype == dtype
                ratio = np.abs(actual.astype(float) - reference) / (16 * np.finfo(dtype).eps * (1 + abs(reference)))
                assert np.all(ratio <= 1), (frame, ratio.max())
                worst = max(worst, ratio.max())
        for key in ('force_min', 'force_max'):
            limit = np.array(data[key])
            near += np.count_nonzero(abs(expected[0] - limit) < 16 * np.finfo(dtype).eps * (1 + abs(limit)))
        if frame < 8:
            assert result.actuator_force[0, 0] == 1
        elif frame == 8:
            assert result.actuator_force[0, 0] == -1
        np.testing.assert_array_equal(result.next_integral[data['reset']], 0)
        held = ~data['enabled'] & ~data['reset'][:, None]
        np.testing.assert_array_equal(result.next_integral[held], data['integral'][held])
        history = expected[-1]
        velocity += dt * expected[2]
        position += dt * velocity
        data['integral'] = result.next_integral
        data['qvel'] = np.asarray(data['qvel'], dtype) + dt * result.qacc
        data['qpos'] = np.asarray(data['qpos'], dtype) + dt * data['qvel']
    assert near == 0


@pytest.mark.parametrize('dtype', [np.float64, np.float32])
def test_force_after_reversal(dtype):
    data = dict(inertia=np.ones((1, 1, 1), dtype), qpos=0, qvel=0, target_qpos=4,
                target_qvel=0, kp=1, kd=0, qfrc_applied=-1, timestep=0.5, integral=0,
                ki=1, integral_min=-8, integral_max=8, force_min=-1, force_max=1)
    for gain, expected in [(2, -1), (0, 1)]:
        history = 0
        for frame in range(9):
            data.update(target_qpos=4 if frame < 8 else -2, integral=history, backcalc=gain)
            result = implicit_pd_antiwindup.run(**data)
            if frame < 8:
                assert result.qacc.item() == 0
            history = result.next_integral
        assert result.actuator_force.item() == expected


@pytest.mark.parametrize('dtype', [np.float64, np.float32])
@pytest.mark.parametrize('enabled', [True, False, [True, False, True]])
def test_zero_gain_is_pd(dtype, enabled):
    data = _inputs(dtype, 7)
    data.update(enabled=enabled, ki=0, force_min=[-1, 0.25, -2])
    original = data['integral'].copy()
    result = implicit_pd_antiwindup.run(**data)
    extra = {'ki', 'integral', 'integral_min', 'integral_max', 'backcalc', 'conditional', 'reset'}
    pd = implicit_pd_coupled.step(**{key: value for key, value in data.items() if key not in extra})
    for actual, expected in zip(result[:3], pd, strict=True):
        np.testing.assert_array_equal(actual, expected, strict=True)
    np.testing.assert_array_equal(result.saturated, pd[0] != pd[1])
    assert result.next_integral.tobytes() == data['integral'].tobytes() == original.tobytes()
    assert not np.shares_memory(data['integral'], result.next_integral)


@pytest.mark.parametrize('dtype', [np.float64, np.float32])
@pytest.mark.parametrize('sign', [-1, 1])
def test_conditional_unwind(dtype, sign):
    data = dict(inertia=np.ones((1, 1, 1), dtype), qpos=0, qvel=0, target_qpos=sign,
                target_qvel=0, kp=0, kd=0, qfrc_applied=-sign, timestep=0.25, integral=2 * sign,
                ki=1, integral_min=-3, integral_max=3, force_min=-1, force_max=1, conditional=True)
    assert implicit_pd_antiwindup.run(**data).next_integral.item() == 2 * sign
    data['backcalc'] = 2
    assert implicit_pd_antiwindup.run(**data).next_integral.item() == 1.5 * sign
    data['target_qpos'] = -sign
    assert implicit_pd_antiwindup.run(**data).next_integral.item() == 1.25 * sign


@pytest.mark.parametrize('dtype', [np.float64, np.float32])
def test_clamp_reset_and_hold(dtype):
    data = _inputs(dtype, 2)
    data.update(inertia=np.tile(np.eye(3, dtype=dtype), (2, 1, 1)), kp=0, kd=0, qpos=0, qvel=0,
                target_qpos=[10, -10, 1], integral=np.array([[4, -4, np.nan], [-0., 1, -1]], dtype),
                enabled=[[True, True, True], [False, False, True]], ki=[1, 1, 0],
                reset=[[False, False, True], [False, True, False]], timestep=0.5, backcalc=0)
    before = data['integral'].copy()
    result = implicit_pd_antiwindup.run(**data)
    np.testing.assert_array_equal(result.unlimited_force, [[1.5, -2, 0], [0, 0, 0]])
    np.testing.assert_array_equal(result.actuator_force, [[1, -1.25, 0], [0, 0, 0]])
    assert result.next_integral.tobytes() == np.array([[1.5, -2, 0], [-0., 0, -1]], dtype).tobytes()
    assert data['integral'].tobytes() == before.tobytes()


@pytest.mark.parametrize('dtype', [np.float64, np.float32])
@pytest.mark.parametrize('key,value', [('ki', -1), ('backcalc', np.nan), ('integral_min', 1),
                                       ('integral_max', -1), ('integral', np.inf), ('timestep', 0),
                                       ('force_max', -4), ('reset', 1)])
def test_invalid_state_or_config(dtype, key, value):
    data = _inputs(dtype)
    data[key] = value
    with pytest.raises(ValueError):
        implicit_pd_antiwindup.run(**data)


EPS = 16 * np.finfo(np.float32).eps


def _frames(case):
    if case == "reversal":
        for frame in range(9):
            yield dict(inertia=np.ones((2, 1, 1), np.float32), qpos=0, qvel=0,
                       target_qpos=4 if frame < 8 else -2, target_qvel=0, kp=1, kd=0, qfrc_applied=-1,
                       timestep=0.5, integral=0, ki=1, integral_min=-8, integral_max=8, force_min=-1,
                       force_max=1, backcalc=[[2], [0]])
        return
    nenv = {"coupled": 1, "tail": 129}.get(case, 7)
    data = _inputs(np.float32, nenv)
    index = np.arange(nenv)
    if case == "tail":
        data.update(enabled=np.column_stack((index % 3 != 1, index % 5 != 2, index != 128)),
                    conditional=index[:, None] % 2 == 0)
    elif case == "zero_ki":
        data.update(ki=0, integral=[4, -3, 2])
    elif case == "zero_pd":
        data.update(kp=0, kd=0, integral=[-3, 2, 0.25], ki=[0, 1, 4])
    elif case == "unbounded":
        del data["force_min"], data["force_max"]
    elif case == "conditional":
        data.update(conditional=True, target_qvel=[-8, 5, 0.5])
    elif case == "limits":
        data.update(integral=[5, -4, 0.125], ki=100, backcalc=0, force_min=-0.5, force_max=0.5)
    elif case == "reset":
        data.update(enabled=[True, False, True], ki=[2, 1, 0], force_min=[-1, 0.25, -2])
        yield data.copy()
        data.update(reset=index % 2 == 0)
        yield data.copy()
        data.update(reset=np.column_stack((index == 1, index == 3, index == 5)))
    yield data


def _launch(level, kernel, args, folder):
    from tests.support import kernel_contract_checks as _testing

    if level == "nki":
        with _testing.simulator_only():
            return kernel.simulate_batch(*args)
    from tests.support import compiled

    folder.mkdir()
    neff, outputs = compiled.compile_trn2(kernel.function, *args, artifacts_dir=str(folder), simulate_compiled=True)
    assert neff and Path(neff).stat().st_size > 0
    compiled.instruction_counts(str(folder))
    return outputs


def _check(outputs, reference, data):
    from neuron_sim.actuation.pd.implicit_pd_antiwindup import kernel as device

    near = np.zeros_like(reference.saturated)
    for limit in (data.force_min, data.force_max):
        near |= np.isfinite(limit) & (abs(reference.unlimited_force - limit) < EPS * (abs(limit) + 1))
    assert near.sum() <= 0.01 * near.size
    for name, actual, expected in zip(device.BINDING.writes, outputs, reference, strict=True):
        assert actual.shape == expected.shape
        if name == "saturated":
            assert actual.dtype == np.int32
            np.testing.assert_array_equal(actual, expected)
            continue
        assert actual.dtype == expected.dtype == np.float32
        error = abs(actual.astype(np.float64) - expected)
        ratio = error / (EPS * (abs(expected.astype(np.float64)) + 1))
        assert ratio.max() <= 1, name
    held = (~data.enabled | (data.ki == 0)) & ~data.reset
    np.testing.assert_array_equal(outputs[-1][held], reference.next_integral[held])
    np.testing.assert_array_equal(outputs[-1][data.reset], 0)
    np.testing.assert_array_equal(outputs[1][~data.enabled], 0)


@pytest.mark.parametrize("level", [pytest.param("nki", marks=pytest.mark.simulator),
                                   pytest.param("trn2", marks=pytest.mark.compiled)])
@pytest.mark.parametrize("case", ["coupled", "tail", "zero_ki", "zero_pd", "unbounded", "conditional",
                                  "limits", "reset", "reversal"])
def test_response(level, case, tmp_path):
    from neuron_sim.actuation.pd.implicit_pd_antiwindup import kernel as device

    histories = {}
    reference_history = None
    for frame, inputs in enumerate(_frames(case)):
        data = device.bind(**inputs)
        if frame == 0:
            kernel = device.build(nv=data.inertia.shape[1])
            state_index = kernel.reads.index("integral")
        if reference_history is not None:
            inputs["integral"] = reference_history
        reference = numpy_ref.run(**inputs)
        reference_history = reference.next_integral
        chunks = []
        for batch, args in enumerate(kernel.batches(data)):
            if frame:
                args = (*args[:state_index], histories[batch], *args[state_index + 1:])
            physical = _launch(level, kernel, args, tmp_path / f"{frame}-{batch}")
            histories[batch] = physical[-1]
            chunks.append(physical)
        outputs = tuple(np.concatenate(parts)[:data.nenv, 0, :, 0] for parts in zip(*chunks, strict=True))
        _check(outputs, reference, data)
        if case == "reversal":
            np.testing.assert_array_equal(outputs[1][:, 0], [1 if frame < 8 else -1, 1])
