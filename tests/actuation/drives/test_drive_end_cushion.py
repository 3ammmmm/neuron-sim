"""Exercise the standalone cushion on both NKI execution paths, and check closed-form release cases and
independent actuator-by-actuator loads of the reference."""

import math
from pathlib import Path

import numpy as np
import pytest
from numpy.polynomial import Polynomial

from neuron_sim.actuation.drives.drive_end_cushion import reference as numpy_ref
from neuron_sim.actuation.drives.drive_end_cushion import reference as drive_end_cushion


def _mixed(count):
    rng = np.random.default_rng(148)
    moment = rng.uniform(-1, 1, (count, 4, 3)).astype(np.float32)
    qvel = rng.uniform(-1, 1, (count, 3)).astype(np.float32)
    length = rng.uniform(-1, 1, (count, 4)).astype(np.float32)
    command = rng.uniform(-2, 2, length.shape).astype(np.float32)
    model = rng.uniform(0, 3, (5, 4, 2)).astype(np.float32)
    model[0] = [[-0.4, 0.5], [-0.2, 0.3], [0, 0], [-0.5, 0.1]]
    model[1, 1] = 0
    model[2, 2] = 0
    model[3:, 3] = 0
    enabled = rng.random(length.shape) > 0.2
    enabled[[0, -1]] = True
    length[0] = [-0.8, 0.9, 0.2, 0.0]
    length[-1] = [1, -1, -0.3, 0.75]
    moment[~enabled] = length[~enabled] = command[~enabled] = np.nan
    return (moment, qvel, length, command), model, enabled


def _compiled(inputs, model, enabled, tmp_path, monkeypatch):
    from neuron_sim.actuation.drives.drive_end_cushion import kernel as device
    from tests.support.compiled import compile_trn2

    count, _, nv = inputs[0].shape
    kernel = device.build(nv, *model, G=(count + 127) // 128)
    indices = np.arange(128 * kernel.G) % count
    mask = np.broadcast_to(enabled, inputs[2].shape).astype(np.int32)
    args = tuple(field[indices].reshape(shape) for field, shape in zip((*inputs, mask), kernel.shapes, strict=True))
    neff, outputs = compile_trn2(kernel.function, *args, artifacts_dir=str(tmp_path), simulate_compiled=True)
    assert Path(neff).stat().st_size > 0
    return device.CushionResult(*(field.reshape(len(indices), -1)[:count] for field in outputs))


def _check(actual, reference, moment, enabled):
    enabled = np.broadcast_to(enabled, reference.actuator_force.shape)
    arms = np.where(enabled[..., None], moment, 0).astype(float)
    terms = np.abs(arms * reference.actuator_force[..., None]).sum(axis=1)
    for name, got, expected in zip(reference._fields, actual, reference, strict=True):
        assert got.dtype == np.float32 and got.shape == expected.shape
        scale = terms if name == 'qfrc_actuator' else np.abs(expected.astype(float))
        ratio = np.abs(got.astype(float) - expected) / (16 * np.finfo(np.float32).eps * (1 + scale))
        worst = np.unravel_index(ratio.argmax(), ratio.shape)
        assert np.all(ratio <= 1), (name, worst, got[worst], expected[worst])
        if name != 'qfrc_actuator':
            np.testing.assert_array_equal(got[~enabled].view(np.uint32), expected[~enabled].view(np.uint32))
    assert np.all(actual.dissipated_power >= 0) and np.all(actual.stored_energy >= 0)


@pytest.fixture(params=['nki', pytest.param('trn2', marks=pytest.mark.compiled)])
def evaluate(request, tmp_path, monkeypatch):
    from tests.support import kernel_contract_checks as _testing
    from neuron_sim.actuation.drives.drive_end_cushion import kernel as device

    def execute(inputs, model, enabled):
        reference = numpy_ref.run(*inputs, *model, enabled=enabled)
        if request.param == 'trn2':
            actual = _compiled(inputs, model, enabled, tmp_path, monkeypatch)
        else:
            with _testing.simulator_only():
                actual = device.run(*inputs, *model, enabled=enabled)
        _check(actual, reference, inputs[0], enabled)
        return actual

    return execute


@pytest.mark.simulator
@pytest.mark.parametrize('count', [7, 129])
def test_shared_load(evaluate, count):
    result = evaluate(*_mixed(count))
    assert result.cushion_force[0, 0] > 0 > result.cushion_force[-1, 0]


@pytest.mark.simulator
@pytest.mark.parametrize('length,speed,push,energy,loss', [
    (-1.5, -1, 5, 0.625, 2), (2.5, 1, -5, 0.625, 2),
    (-1.5, 0.5, 1, 0.625, 1), (2.5, -0.5, -1, 0.625, 1),
    (-1.5, 2, 0, 0.625, 6), (2.5, -2, 0, 0.625, 6),
    (-1.5, 0, 3, 0.625, 0), (-1, -3, 0, 0, 0), (2, 3, 0, 0, 0), (0, 2, 0, 0, 0),
])
def test_damping(evaluate, length, speed, push, energy, loss):
    inputs = (np.ones((1, 1, 1), np.float32), np.array([[speed]], np.float32),
              np.array([[length]], np.float32), np.array([[-2]], np.float32))
    model = np.array([[[-1, 2]], [[4, 4]], [[8, 8]], [[2, 2]], [[4, 4]]], np.float32)
    result = evaluate(inputs, model, True)
    assert tuple(field.item() for field in result) == (speed, push, push - 2, push - 2, energy, loss)


@pytest.mark.simulator
def test_kernel_disabled(evaluate):
    inputs, model, _ = _mixed(7)
    for field in (inputs[0], inputs[2], inputs[3]):
        field.fill(np.nan)
    for field in evaluate(inputs, model, False):
        np.testing.assert_array_equal(field, 0)


def _single(dtype, length, velocity):
    return dict(actuator_moment=np.ones((1, 1, 1), dtype), qvel=np.array([[velocity]], dtype),
                actuator_length=np.array([[length]], dtype), command=np.array([[-2]], dtype),
                onset=np.array([[-1, 2]], dtype), stiffness=np.full((1, 2), 4, dtype),
                cubic=np.full((1, 2), 8, dtype), compression=np.full((1, 2), 2, dtype),
                rebound=np.full((1, 2), 4, dtype))


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('inward,edge', [(1, -1), (-1, 2)])
@pytest.mark.parametrize('rate,push,loss', [(1, 5, 2), (0, 3, 0), (-0.5, 1, 1), (-0.75, 0, 2.25), (-2, 0, 6)])
def test_entry_and_release(dtype, inward, edge, rate, push, loss):
    result = drive_end_cushion.run(**_single(dtype, edge - inward * 0.5, -inward * rate))
    assert result.cushion_force.item() == inward * push
    assert result.actuator_force.item() == result.qfrc_actuator.item() == inward * push - 2
    assert result.stored_energy.item() == 0.625
    assert result.dissipated_power.item() == loss


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('length,speed', [(-1, -3), (0, 2), (2, 3)])
def test_no_damping_in_free_stroke(dtype, length, speed):
    result = drive_end_cushion.run(**_single(dtype, length, speed))
    assert result.cushion_force.item() == result.stored_energy.item() == result.dissipated_power.item() == 0
    assert result.actuator_force.item() == result.qfrc_actuator.item() == -2


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_reference_disabled(dtype):
    inputs = _single(dtype, np.nan, 2)
    inputs['actuator_moment'].fill(np.nan)
    inputs['command'].fill(np.nan)
    for field in drive_end_cushion.run(**inputs, enabled=False):
        np.testing.assert_array_equal(field, 0)


def _reference(moment, qvel, length, command, model, enabled):
    velocity, cushion, force, energy, loss = (np.zeros(length.shape) for _ in range(5))
    load = np.zeros(qvel.shape)
    terms = np.zeros_like(load)
    for env, motor in np.ndindex(length.shape):
        if not enabled[env, motor]:
            continue
        gear = moment[env, motor]
        speed = math.fsum(gear * qvel[env])
        velocity[env, motor] = speed
        position = length[env, motor]
        lower, upper = model[0, motor]
        if position < lower or position > upper:
            side = int(position > upper)
            edge, linear, cubic, entering, leaving = model[:, motor, side]
            offset = position - edge
            potential = Polynomial([0, 0, linear / 2, 0, cubic / 4])
            energy[env, motor] = potential(offset)
            gradient = potential.deriv()(offset)
            drag = entering if offset * speed > 0 else leaving
            reaction = -gradient - drag * speed
            if reaction * offset < 0:
                cushion[env, motor] = reaction
            loss[env, motor] = -(gradient + cushion[env, motor]) * speed
        force[env, motor] = command[env, motor] + cushion[env, motor]
        for axis, arm in enumerate(gear):
            contribution = arm * force[env, motor]
            load[env, axis] += contribution
            terms[env, axis] += abs(contribution)
    return (velocity, cushion, force, load, energy, loss), terms


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('nenv', [1, 7, 129])
def test_eccentric_shared_load(dtype, nenv):
    rng = np.random.default_rng(48)
    angle = rng.uniform(-np.pi, np.pi, nenv)
    angle[0] = 0.25
    moment = rng.uniform(-1, 1, (nenv, 4, 2)).astype(dtype)
    length = rng.uniform(-1, 1, (nenv, 4)).astype(dtype)
    length[:, 0] = 0.8 * np.cos(angle)
    moment[:, 0, 0] = -0.8 * np.sin(angle)
    moment[:, 0, 1] = 0
    qvel = rng.uniform(-1, 1, (nenv, 2)).astype(dtype)
    command = rng.uniform(-2, 2, length.shape).astype(dtype)
    model = rng.uniform(0, 3, (5, 4, 2)).astype(dtype)
    model[0] = [[-0.4, 0.5], [-0.2, 0.3], [0, 0], [-0.5, 0.1]]
    model[1, 1] = 0
    model[2, 2] = 0
    model[3:, 3] = 0
    enabled = rng.random(length.shape) > 0.2
    enabled[0] = True
    if nenv > 1:
        enabled[-1, 1:] = False
    result = drive_end_cushion.run(moment, qvel, length, command, *model, enabled=enabled)
    expected, terms = _reference(moment.astype(float), qvel.astype(float), length.astype(float),
                                 command.astype(float), model.astype(float), enabled)
    worst = 0.0
    for actual, reference in zip(result, expected, strict=True):
        assert actual.dtype == dtype and actual.shape == reference.shape
        scale = terms if actual is result.qfrc_actuator else np.abs(reference)
        ratio = np.abs(actual.astype(float) - reference) / (16 * np.finfo(dtype).eps * (scale + 1))
        assert np.all(ratio <= 1), (ratio.max(), np.unravel_index(ratio.argmax(), ratio.shape))
        worst = max(worst, ratio.max())
        if actual is not result.qfrc_actuator:
            np.testing.assert_array_equal(actual[~enabled], 0)
    assert np.all(result.dissipated_power >= 0)
    assert np.all(result.stored_energy >= 0)
