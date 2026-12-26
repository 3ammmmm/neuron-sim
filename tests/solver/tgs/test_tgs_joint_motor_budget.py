"""Closed scalar trajectories and independent row-space TGS replay.

Replay both physical execution paths against the float32 reference traces.
"""

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from neuron_sim.solver.tgs.tgs_joint_motor_budget import reference as tgs_joint_motor_budget
from neuron_sim.solver.tgs.tgs_joint_motor_budget.reference import run


def _scalar(dtype, speed=0, command=8, force=1, limits=(-20, 20), kp=0, kd=0, response=1):
    return tgs_joint_motor_budget.run(
        np.zeros((1, 1), dtype), np.array([[speed]], dtype), [[response]], [[1]],
        0, command, kp, kd, force, limits, 1, 4, 3,
    )


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('direction', [-1, 1])
def test_whole_step_budget(dtype, direction):
    result = _scalar(dtype, command=direction * 8)
    np.testing.assert_array_equal(result.impulse, direction)
    np.testing.assert_array_equal(result.limit_impulse, 0)
    assert result.qvel.item() == result.qpos.item() == direction


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_batched_force_to_impulse(dtype):
    result = tgs_joint_motor_budget.run(
        np.zeros((2, 1), dtype), np.zeros((2, 1), dtype), [[[1]], [[2]]], [[[1]], [[-1]]],
        0, 10, 0, 0, [[2], [3]], (-10, 10), 0.5, 2, 2,
    )
    np.testing.assert_array_equal(result.impulse, [[[1, 1]], [[1.5, 1.5]]])
    np.testing.assert_array_equal(result.qvel, [[1], [-3]])
    np.testing.assert_array_equal(result.qpos, [[0.5], [-1.5]])


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_feedback_reversal(dtype):
    result = _scalar(dtype, command=1, kp=8, kd=1)
    np.testing.assert_array_equal(result.target[0, 0], [1, -2, 2, -2])
    np.testing.assert_array_equal(result.impulse[0, 0], [1, -1, 1, -1])
    assert result.qvel.item() == -1 and result.qpos.item() == 0


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('direction', [-1, 1])
def test_hit_reverse_release(dtype, direction):
    result = _scalar(dtype, command=direction, kp=8, kd=0.5, limits=(-0.25, 0.25))
    np.testing.assert_array_equal(result.impulse[0, 0], np.array([1, -1, 1, -1]) * direction)
    np.testing.assert_array_equal(result.active[0, 0, :, int(direction > 0)], [False, True, False, True])
    assert not result.active[0, 0, :, int(direction < 0)].any()
    assert result.qpos.item() == 0 and result.qvel.item() == -direction


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('direction', [-1, 1])
def test_release_does_not_refill(dtype, direction):
    limits = (0, 4) if direction == 1 else (-4, 0)
    result = _scalar(dtype, -direction, direction, 1.5, limits)
    np.testing.assert_array_equal(result.active.any(axis=-1)[0, 0], [True, False, False, False])
    np.testing.assert_array_equal(result.impulse, 1.5 * direction)
    assert result.qpos.item() == result.qvel.item() == 0.5 * direction


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('direction', [-1, 1])
def test_predictive_stop_without_motor(dtype, direction):
    result = _scalar(dtype, 2 * direction, force=0, limits=(-0.25, 0.25))
    np.testing.assert_array_equal(result.impulse, 0)
    np.testing.assert_array_equal(result.limit_impulse[0, 0], [-direction, -direction, 0, 0])
    assert result.qpos.item() == direction * 0.25 and result.qvel.item() == 0


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_locked(dtype):
    result = _scalar(dtype, 2, limits=(0, 0))
    assert result.active.all()
    np.testing.assert_array_equal(result.impulse, 0)
    np.testing.assert_array_equal(result.limit_impulse[0, 0], [-2, 0, 0, 0])
    assert result.qpos.item() == result.qvel.item() == 0


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_prescribed_motion(dtype):
    with np.errstate(all='raise'):
        result = _scalar(dtype, 0.5, response=0, limits=(-0.125, 0.125))
    assert result.no_response.all()
    np.testing.assert_array_equal(result.impulse, 0)
    np.testing.assert_array_equal(result.limit_impulse, 0)
    assert result.qpos.item() == result.qvel.item() == 0.5


def _replay(position, velocity, inverse, rows, params, bounds, steps, scans):
    coupling = rows @ inverse @ rows.T
    count = len(rows)
    total = np.zeros(count)
    traces = []
    for _ in range(steps):
        coordinate = rows @ position
        initial = rows @ velocity
        desired, command, gain, damping, budget = params.T
        target = command + gain * (desired - coordinate) - damping * initial
        margin = 4 * np.finfo(float).eps * (1 + abs(coordinate))
        active = np.column_stack((coordinate <= bounds[:, 0] + margin, coordinate >= bounds[:, 1] - margin))
        drive = np.zeros(count)
        reaction = np.zeros(count)
        for _ in range(scans):
            for index, diagonal in enumerate(coupling.diagonal()):
                if diagonal <= 0:
                    continue
                other = sum(coupling[index, col] * (drive[col] + reaction[col])
                            for col in range(count) if col != index)
                base = initial[index] + other
                low, high = (bounds[index] - coordinate[index]) * steps
                wanted = (min(high, max(low, target[index])) - base) / diagonal
                left = 0 if active[index, 0] else -budget[index] - total[index]
                right = 0 if active[index, 1] else budget[index] - total[index]
                drive[index] = min(right, max(left, wanted))
                after = base + diagonal * drive[index]
                reaction[index] = (max(0, low - after) + min(0, high - after)) / diagonal
        total += drive
        velocity += inverse @ rows.T @ (drive + reaction)
        position += velocity / steps
        traces.append((target, total.copy(), reaction, active))
    histories = (np.stack(field, axis=1) for field in zip(*traces, strict=True))
    return position, velocity, *histories, coupling.diagonal() <= 0


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('nenv,steps,scans', [(1, 1, 1), (7, 4, 1), (7, 4, 3), (129, 5, 2)])
@pytest.mark.parametrize('scalar', [True, False])
def test_replay(dtype, nenv, steps, scans, scalar):
    rng = np.random.default_rng(590)
    if scalar:
        rows = np.ones((1, 1), dtype)
        inverse = np.array([[0.75]], dtype)
    else:
        rows = np.array([[1, 0], [0.5, 1], [0, 0]], dtype)
        inverse = np.array([[1, 0.125], [0.125, 0.75]], dtype)
    size = (nenv, rows.shape[1])
    position = rng.uniform(-0.2, 0.2, size).astype(dtype)
    velocity = rng.uniform(-1, 1, size).astype(dtype)
    params = rng.uniform(-1, 1, (nenv, len(rows), 5)).astype(dtype)
    params[..., 2:] = np.abs(params[..., 2:])
    bounds = np.tile(np.array([-4, 4], dtype), (nenv, len(rows), 1))
    bounds[::3, 0, 1] = -0.375
    velocity[::3, 0] = 1
    params[::3, 0, 4] = 0.125
    inputs = position, velocity, inverse, rows, params, bounds
    saved = [value.astype(float) for value in inputs]
    result = tgs_joint_motor_budget.run(position, velocity, inverse, rows, *params.transpose(2, 0, 1),
                                        bounds, 1, steps, scans)
    for value, original in zip(inputs, saved, strict=True):
        np.testing.assert_array_equal(value, original)
    references = [_replay(saved[0][env], saved[1][env], saved[2], saved[3], saved[4][env], saved[5][env],
                          steps, scans) for env in range(nenv)]
    worst = 0
    for actual, values in zip(result, zip(*references, strict=True), strict=True):
        expected = np.stack(values)
        assert actual.shape == expected.shape
        if expected.dtype == np.bool_:
            assert actual.dtype == np.bool_
            np.testing.assert_array_equal(actual, expected)
        else:
            assert actual.dtype == dtype
            ratio = np.abs(actual.astype(float) - expected) / (16 * np.finfo(dtype).eps * (1 + np.abs(expected)))
            assert np.max(ratio) <= 1
            worst = max(worst, np.max(ratio))


def _inputs(case, nenv):
    coupled = case.startswith('coupled')
    dofs, motors = (2, 2) if coupled else (1, 1)
    direction = np.where(np.arange(nenv)[:, None] % 2, -1., 1.).astype(np.float32)
    state = (nenv, dofs)
    rows = (nenv, motors)
    data = SimpleNamespace(
        nenv=nenv, qpos=np.zeros(state, 'f'), qvel=np.zeros(state, 'f'),
        inv_mass=np.tile(np.eye(dofs, dtype='f'), (nenv, 1, 1)),
        jacobian=np.tile(np.eye(motors, dofs, dtype='f'), (nenv, 1, 1)),
        target_pos=np.zeros(rows, 'f'), target_speed=np.full(rows, 8., 'f') * direction,
        kp=np.zeros(rows, 'f'), kd=np.zeros(rows, 'f'), max_force=np.ones(rows, 'f'),
        limits=np.tile(np.array([-20, 20], 'f'), (*rows, 1)), timestep=np.ones(nenv, 'f'))
    if case == 'budget':
        data.max_force[:, 0] += np.arange(nenv) / 128
        data.timestep[:] = .5
    elif case == 'release':
        data.target_speed[:] = direction
        data.kp[:] = 8
        data.kd[:] = .5
        data.limits[:] = [-.25, .25]
    elif case == 'inward':
        data.qvel[:] = -direction
        data.target_speed[:] = direction
        data.max_force[:] = 1.5
        data.limits[::2, :, 0] = 0
        data.limits[1::2, :, 1] = 0
    elif case in ('coast', 'locked'):
        data.qvel[:] = 2 * direction
        data.limits[:] = [-.25, .25] if case == 'coast' else [0, 0]
        if case == 'coast':
            data.max_force[:] = 0
    elif case == 'prescribed':
        data.qvel[:] = .5 * direction
        data.inv_mass[::2] = 0
        data.inv_mass[1::2] = -1
        data.limits[:] = [-.125, .125]
    elif case == 'margin':
        data.qpos[:, 0] = 1 - np.arange(nenv) * np.finfo('f').eps * 2
        data.limits[..., 1] = 1
    elif coupled:
        rng = np.random.default_rng(159)
        data.inv_mass[:] = [[1, .125], [.125, .75]]
        data.jacobian[:] = [[1, 0], [.5, 1]]
        data.jacobian[1::3, 1, 0] = -.25
        data.inv_mass[2::3, 1, 1] = .9
        data.qpos[:] = rng.uniform(-.2, .2, state)
        data.qvel[:] = rng.uniform(-1, 1, state)
        data.target_pos[:] = rng.uniform(-1, 1, rows)
        data.target_speed[:] = direction * np.array([.75, -.625], 'f')
        data.kp[:] = rng.uniform(0, 1, rows)
        data.kd[:] = rng.uniform(0, .5, rows)
        data.max_force[:] = rng.uniform(.25, 2, rows)
        data.limits[::3, 0, 1] = -.375
        data.limits[1::3, 1, 0] = .25
        data.timestep[:] = .75
        if case == 'coupled_mixed':
            data.jacobian[::2, 0] = 0
            data.jacobian[1::2, 1] = 0
            data.timestep[:] = .4
    else:
        raise ValueError(case)
    return data


def _compiled(kernel, args, folder, monkeypatch):
    monkeypatch.setenv('NEURON_PLATFORM_TARGET_OVERRIDE', 'trn2')
    monkeypatch.setenv('NEURON_LOGICAL_NC_CONFIG', '1')
    from tests.support import compiled

    folder.mkdir()
    neff, outputs = compiled.compile_trn2(kernel.function, *args, artifacts_dir=str(folder), simulate_compiled=True)
    size = Path(neff).stat().st_size
    assert size > 0
    return outputs


@pytest.mark.parametrize('level', [pytest.param('nki', marks=pytest.mark.simulator),
                                   pytest.param('trn2', marks=pytest.mark.compiled)])
@pytest.mark.parametrize('case,nenv,steps,scans', [
    ('budget', 129, 4, 1), ('release', 7, 4, 2), ('inward', 7, 4, 1), ('coast', 7, 4, 1),
    ('locked', 1, 2, 2), ('prescribed', 7, 4, 1), ('margin', 7, 1, 1),
    ('coupled_once', 7, 1, 1), ('coupled_repeat', 7, 3, 3), ('coupled_mixed', 7, 2, 2),
])
def test_joint_motor(case, nenv, steps, scans, level, tmp_path, monkeypatch):
    from neuron_sim.runtime import conv as _conv
    from neuron_sim.solver.tgs.tgs_joint_motor_budget import kernel as tgs_joint_motor_budget
    from tests.support.kernel_contract_checks import simulator_only

    data = _inputs(case, nenv)
    kernel = tgs_joint_motor_budget.build(ndof=data.qpos.shape[1], nmotor=data.jacobian.shape[1],
                                          substeps=steps, iterations=scans)
    expected = run(data.qpos, data.qvel, data.inv_mass, data.jacobian, data.target_pos, data.target_speed,
                   data.kp, data.kd, data.max_force, data.limits, data.timestep[0], steps, scans)
    assert kernel.writes == expected._fields
    assert 0 < kernel.sbuf_peak <= _conv.CAPACITY
    batches = []
    for index, args in enumerate(kernel.batches(data)):
        if level == 'nki':
            with simulator_only():
                outputs = kernel.simulate_batch(*args)
        else:
            outputs = _compiled(kernel, args, tmp_path / str(index), monkeypatch)
        batches.append(outputs)
    assert len(batches) == (nenv + 127) // 128
    for name, parts, reference in zip(kernel.writes, zip(*batches, strict=True), expected, strict=True):
        actual = np.concatenate(parts).reshape(128 * len(batches), *reference.shape[1:])[:nenv]
        if reference.dtype == bool:
            assert actual.dtype == np.int32
            np.testing.assert_array_equal(actual, reference, err_msg=name)
        else:
            assert actual.dtype == reference.dtype == np.float32
            error = np.abs(actual.astype(float) - reference)
            ratio = error / (16 * np.finfo('f').eps * (1 + np.abs(reference.astype(float))))
            assert ratio.max() <= 1, name
            if name in ('impulse', 'limit_impulse'):
                np.testing.assert_array_equal(actual[expected.no_response], reference[expected.no_response])
            if case == 'prescribed' or (case == 'locked' and name in ('qpos', 'qvel', 'impulse')):
                np.testing.assert_array_equal(actual, reference, err_msg=name)
