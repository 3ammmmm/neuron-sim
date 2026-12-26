"""Independent momentum solves and history checks for one-way drives."""

from pathlib import Path

import numpy as np
import pytest

from neuron_sim.actuation.drives.overrunning_drive import reference as numpy_ref
from neuron_sim.actuation.drives.overrunning_drive import reference as overrunning_drive
from tests.support import compiled

BOUND = 16 * np.finfo(np.float32).eps


@pytest.fixture(scope="module")
def compiler():
    module = compiled.fresh()
    return module


@pytest.fixture(params=[pytest.param("nki", marks=pytest.mark.simulator),
                        pytest.param("trn2", marks=pytest.mark.compiled)])
def launch(request, tmp_path_factory):
    from neuron_sim.runtime import conv as _conv
    from tests.support import kernel_contract_checks as _testing
    from neuron_sim.actuation.drives.overrunning_drive import kernel as drive

    def run(model, data):
        kernel = drive.build(model)
        assert kernel.sbuf_peak <= _conv.CAPACITY
        if request.param == "nki":
            with _testing.simulator_only():
                result, info = _conv.run_segment(model, data, drive.BINDING.segment)
            assert info["instructions"]["DMA"] == kernel.instructions["DMA"] * ((data.nenv + 127) // 128)
            return result

        compiler = request.getfixturevalue("compiler")
        batches = []
        for args in kernel.batches(data):
            folder = tmp_path_factory.mktemp("drive")
            neff, outputs = compiler.compile_trn2(kernel.function, *args, artifacts_dir=str(folder),
                                                 simulate_compiled=True)
            size = Path(neff).stat().st_size
            assert size > 0
            batches.append(outputs)
        fields = {}
        for name, parts in zip(kernel.writes, zip(*batches, strict=True), strict=True):
            raw = np.concatenate(parts)[:, 0, 0, :][:data.nenv]
            if name in ("engaged", "history"):
                assert raw.dtype == np.int32 and ((raw == 0) | (raw == 1)).all()
                raw = raw.astype(bool)
            fields[name] = raw
        return data.replace(**fields)

    return run


def _advance(launch, model, actual, reference):
    dt = model.opt.timestep
    expected = numpy_ref.step(reference.rotor_velocity, reference.qvel, actual.motor_torque, actual.qfrc_applied,
                              actual.load_invweight, reference.history, dt, model.gear, model.rotor_inertia,
                              model.direction, model.torque_limit, enabled=actual.enabled, reset=actual.reset[:, 0])
    free_rotor = reference.rotor_velocity + dt * actual.motor_torque / model.rotor_inertia
    free_load = reference.qvel + dt * actual.qfrc_applied * actual.load_invweight
    thresholds = np.count_nonzero(abs(free_rotor - model.gear * free_load) < BOUND)
    assert thresholds * 100 <= actual.qvel.size
    result = launch(model, actual)
    assert not np.shares_memory(result.history, result.engaged)
    for name in expected._fields:
        got, want = getattr(result, name), getattr(expected, name)
        assert got.shape == want.shape and got.dtype == want.dtype
        if want.dtype == np.bool_:
            np.testing.assert_array_equal(got, want, strict=True)
        else:
            error = abs(got.astype(float) - want)
            ratio = np.max(error / (BOUND * (abs(want.astype(float)) + 1)))
            assert ratio <= 1, name
    for transmitted in (result.impulse, result.actuator_force, result.qfrc_actuator):
        np.testing.assert_array_equal(transmitted[~expected.engaged], 0)
    prescribed = actual.load_invweight == 0
    np.testing.assert_array_equal(result.qvel[prescribed], actual.qvel[prescribed])
    return result, expected


@pytest.mark.simulator
@pytest.mark.compiled
@pytest.mark.parametrize("nenv", [1, 7, 129])
def test_mixed_pairs(launch, nenv):
    from neuron_sim.actuation.drives.overrunning_drive import kernel as drive

    rng = np.random.default_rng(186 + nenv)
    shape = (nenv, 4)
    fields = rng.uniform(-2, 2, (5, *shape)).astype(np.float32)
    fields[4] = rng.uniform(.1, 2, shape)
    fields[4, ::3, 0] = 0
    previous = rng.random(shape) < .5
    enabled = rng.random(shape) < .8
    params = [np.array(values, np.float32) for values in (
        [2, -.5, -1.5, 1], [.5, 1.25, 2, .75], [1, -1, 1, -1], [12, .5, 5, 0])]
    model, data = drive.bind(*fields, previous, .17, *params, enabled=enabled, reset=np.arange(nenv) % 7 == 3)
    result, _ = _advance(launch, model, data, data)
    assert (result.impulse * model.direction >= 0).all()
    assert (abs(result.impulse) <= np.float32(model.opt.timestep) * model.torque_limit).all()
    assert not result.history[:, -1].any()


@pytest.mark.simulator
@pytest.mark.compiled
@pytest.mark.parametrize("sign", [1, -1])
def test_saturated_release_reversal(launch, sign):
    from neuron_sim.actuation.drives.overrunning_drive import kernel as drive

    zero = np.zeros((1, 1), np.float32)
    params = [np.array([value], np.float32) for value in (-2, .5, sign, 2)]
    model, state = drive.bind(zero + sign * 8, zero, zero, zero, zero + .25, zero.astype(bool), .5, *params)
    reference = state
    for motor, applied, enabled, transfer in (
        (0, 0, True, 1), (0, -32, True, 0), (-12, 0, True, 0), (16, 0, False, 0), (2, 0, True, 1),
    ):
        state = state.replace(motor_torque=zero + sign * motor, qfrc_applied=zero + sign * applied,
                              enabled=np.full(zero.shape, enabled))
        state, reference = _advance(launch, model, state, reference)
        assert state.impulse.item() == sign * transfer
        assert state.history.item() == bool(transfer)
        if not transfer:
            assert state.actuator_force.item() == state.qfrc_actuator.item() == 0


@pytest.mark.simulator
@pytest.mark.compiled
def test_history_hold_reset_tail(launch):
    from neuron_sim.actuation.drives.overrunning_drive import kernel as drive

    zero = np.zeros((129, 4), np.float32)
    rotor = zero + 4
    rotor[[0, 1, 2, 3, 128], 0] = [2, 2, -2, 2, 2]
    params = [np.full(4, value, np.float32) for value in (1, 1, 1, 8)]
    model, state = drive.bind(rotor, zero, zero, zero, zero + 1, zero.astype(bool), .25, *params)
    state, reference = _advance(launch, model, state, state)
    motor = zero + 12
    motor[[0, 1, 2, 3, 128], 0] = [0, 0, 8, 0, 0]
    reset = np.zeros_like(zero, bool)
    reset[1] = True
    enabled = np.ones_like(reset)
    enabled[0, 0] = False
    state = state.replace(motor_torque=motor, enabled=enabled, reset=reset)
    state, _ = _advance(launch, model, state, reference)
    indices = [0, 1, 2, 3, 128]
    np.testing.assert_array_equal(state.history[indices, 0], [False, False, False, True, True])
    np.testing.assert_array_equal(state.impulse[indices, 0], 0)


def _reference(data, model, dt, previous, enabled, reset):
    gear, inertia, direction, limit = (field.astype(float) for field in model)
    expected = np.empty((5, *previous.shape))
    engaged = np.zeros_like(previous)
    thresholds = 0
    for env, axis in np.ndindex(previous.shape):
        rotor, load, motor, applied, mobility = (float(field[env, axis]) for field in data)
        mass, arm, sign = inertia[axis], gear[axis], direction[axis]
        momentum = mass * rotor + dt * motor
        free_load = load + dt * applied * mobility
        matrix = [[mass, 0, 1], [0, 1, -arm * mobility], [1, -arm, 0]]
        locked_rotor, locked_load, required = np.linalg.solve(matrix, [momentum, free_load, 0])
        slip = sign * (momentum / mass - arm * free_load)
        available = enabled[env, axis] and limit[axis] > 0
        if available and abs(slip) < 16 * np.finfo(np.float32).eps:
            thresholds += 1
        active = available and (slip > 0 or (slip == 0 and previous[env, axis] and not reset[env]))
        engaged[env, axis] = active
        if active and slip > 0 and abs(required) <= dt * limit[axis]:
            rotor, load, impulse = locked_rotor, locked_load, required
        else:
            impulse = sign * dt * limit[axis] if active and slip > 0 else 0.
            rotor = (momentum - impulse) / mass
            load = free_load + arm * mobility * impulse
        expected[:, env, axis] = rotor, load, impulse, impulse / dt, arm * impulse / dt
    assert thresholds * 100 <= previous.size
    return expected, engaged


def _check(result, expected, engaged, dtype):
    for mask in (result.engaged, result.history):
        np.testing.assert_array_equal(mask, engaged, strict=True)
    assert not np.shares_memory(result.history, result.engaged)
    fields = result.rotor_velocity, result.qvel, result.impulse, result.actuator_force, result.qfrc_actuator
    for field in fields:
        assert field.shape == engaged.shape and field.dtype == dtype
    actual = np.stack(fields).astype(float)
    bound = 16 * np.finfo(dtype).eps * (np.abs(expected) + 1)
    ratio = np.max(np.abs(actual - expected) / bound)
    assert ratio <= 1
    np.testing.assert_array_equal(actual[2:, ~engaged], 0)


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('nenv', [1, 7, 129])
def test_reference_mixed_pairs(dtype, nenv):
    rng = np.random.default_rng(86)
    shape = (nenv, 4)
    model = tuple(np.array(values, dtype) for values in (
        [2, -0.5, -1.5, 1], [0.5, 1.25, 2, 0.75], [1, -1, 1, -1], [12, 0.5, 5, 0],
    ))
    data = rng.uniform(-2, 2, (5, *shape)).astype(dtype)
    data[4] = rng.uniform(0.1, 2, shape)
    data[4, ::4, 0] = 0
    previous = rng.random(shape) < 0.5
    enabled = rng.random(shape) < 0.8
    reset = np.arange(nenv) % 7 == 3
    if nenv == 129:
        data[:4, :4, 0] = 0
        previous[:4, 0] = [True, False, True, True]
        enabled[:4, 0] = [True, True, False, True]
    data.setflags(write=False)
    previous.setflags(write=False)
    dt = 0.25
    expected, engaged = _reference(data, model, dt, previous, enabled, reset)
    result = overrunning_drive.step(*data, previous, dt, *model, enabled=enabled, reset=reset)
    _check(result, expected, engaged, dtype)
    assert np.all(result.impulse * model[2] >= 0)
    assert np.all(abs(result.impulse) <= dt * model[3])
    free_rotor = data[0] + dt * data[2] / model[1]
    free_load = data[1] + dt * data[3] * data[4]
    np.testing.assert_array_equal(result.rotor_velocity[~engaged], free_rotor[~engaged])
    np.testing.assert_array_equal(result.qvel[~engaged], free_load[~engaged])
    fixed = data[4] == 0
    np.testing.assert_array_equal(result.qvel[fixed], data[1, fixed])
    if nenv == 129:
        np.testing.assert_array_equal(result.history[:4, 0], [True, False, False, False])
        np.testing.assert_array_equal(result.impulse[:4, 0], 0)


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('sign', [1, -1])
def test_reversals(dtype, sign):
    model = tuple(np.array([value], dtype) for value in (1, 1, sign, 16))
    rotor = np.zeros((1, 1), dtype)
    load = np.zeros_like(rotor)
    previous = np.zeros_like(rotor, bool)
    for motor, applied, enabled, transfer in (
        (8, 0, True, 1), (0, 12, True, 0), (-16, 0, True, 0), (32, 0, True, 0.5),
        (-8, 0, True, 0), (24, 0, True, 2), (8, 0, False, 0), (0, 0, True, 1),
    ):
        data = (rotor, load, np.full_like(rotor, sign * motor), np.full_like(load, sign * applied),
                np.ones_like(load))
        expected, engaged = _reference(data, model, 0.25, previous, np.array([[enabled]]), [False])
        result = overrunning_drive.step(*data, previous, 0.25, *model, enabled=enabled)
        _check(result, expected, engaged, dtype)
        assert result.impulse.item() == sign * transfer
        assert result.history.item() == (transfer != 0)
        rotor, load, previous = result.rotor_velocity, result.qvel, result.history


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('sign', [1, -1])
def test_saturated_then_overrun(dtype, sign):
    model = tuple(np.array([value], dtype) for value in (-2, 0.5, sign, 2))
    rotor = np.array([[sign * 8]], dtype)
    zero = np.zeros_like(rotor)
    mobility = np.full_like(rotor, 0.25)
    first = overrunning_drive.step(rotor, zero, zero, zero, mobility, zero.astype(bool), 0.5, *model)
    assert first.engaged.item()
    assert first.impulse.item() == sign
    assert first.rotor_velocity.item() == sign * 6
    assert first.qvel.item() == -sign * 0.5
    assert first.qfrc_actuator.item() == -sign * 4
    applied = np.full_like(rotor, -sign * 32)
    second = overrunning_drive.step(first.rotor_velocity, first.qvel, zero, applied, mobility,
                                    first.history, 0.5, *model)
    assert not second.engaged.item() and not second.history.item()
    assert second.impulse.item() == second.actuator_force.item() == second.qfrc_actuator.item() == 0
    assert second.rotor_velocity.item() == sign * 6
    assert second.qvel.item() == -sign * 4.5
