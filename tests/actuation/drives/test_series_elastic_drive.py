"""Independent two-velocity solves and discrete impulse checks.

Compare independent trajectories with both NKI execution paths.
"""

from itertools import count
from pathlib import Path

import numpy as np
import pytest

from neuron_sim.actuation.drives.series_elastic_drive import reference as series_elastic_drive
from neuron_sim.actuation.drives.series_elastic_drive import reference as numpy_ref
from tests.support import compiled as compiled_support


def _check(actual, reference, scale=None):
    assert actual.shape == reference.shape
    if scale is None:
        scale = np.abs(reference)
    bound = 16 * np.finfo(actual.dtype).eps * (1 + scale)
    ratio = np.max(np.abs(actual.astype(float) - reference) / bound)
    assert ratio <= 1


def _matrix_step(state, ctrl, applied, inverse, dt, model, reset):
    gear, inertia, stiffness, damping, limits = [field.astype(float) for field in model]
    result = np.empty((6, *ctrl.shape))
    for env, axis in np.ndindex(ctrl.shape):
        rotor, stretch, load = (0., 0., 0.) if reset[env] else state[:, env, axis]
        lower, upper = limits[axis]
        motor = min(upper, max(lower, float(ctrl[env, axis])))
        arm = gear[axis]
        mass = inertia[axis]
        mobility = float(inverse[env, axis])
        preload = stiffness[axis] * stretch
        implicit = dt * (damping[axis] + dt * stiffness[axis])
        matrix = [[mass + implicit, -arm * implicit],
                  [-mobility * arm * implicit, 1 + mobility * arm**2 * implicit]]
        rhs = [mass * rotor + dt * (motor - preload),
               load + dt * mobility * (float(applied[env, axis]) + arm * preload)]
        rotor, load = np.linalg.solve(matrix, rhs)
        relative = rotor - arm * load
        stretch += dt * relative
        force = stiffness[axis] * stretch + damping[axis] * relative
        result[:, env, axis] = rotor, stretch, load, motor, force, arm * force
    return result


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('nenv', [1, 7, 129])
def test_coupled_trajectory(dtype, nenv):
    rng = np.random.default_rng(845)
    shape = (nenv, 3)
    model = tuple(np.array(values, dtype) for values in (
        [2, -1.5, 0.5], [0.25, 1.5, 0.75], [8, 4, 0], [0.5, 1, 0.25],
        [[-1, 0.75], [-0.5, 1.5], [-1, 1]],
    ))
    dt = 1 / 32
    inverse = rng.uniform(0.25, 2, shape).astype(dtype)
    inverse[1::3, 0] = 0
    state = rng.uniform(-0.5, 0.5, (3, *shape)).astype(dtype)
    state.setflags(write=False)
    reference = state.astype(float)
    for tick in range(12):
        ctrl = rng.uniform(-3, 3, shape).astype(dtype)
        applied = rng.uniform(-1, 1, shape).astype(dtype)
        reset = (np.arange(nenv) % 4 == 0) & (tick == 5)
        before = np.where(reset[None, :, None], 0, reference)
        expected = _matrix_step(reference, ctrl, applied, inverse, dt, model, reset)
        result = series_elastic_drive.step(*state, ctrl, applied, inverse, dt, *model, reset=reset)
        for actual, target in zip(result, expected, strict=True):
            assert actual.dtype == dtype
            _check(actual, target)
        np.testing.assert_array_equal(result.motor_torque, expected[3])
        np.testing.assert_array_equal(result.qvel[1::3, 0], expected[2, 1::3, 0])

        gear, inertia = model[:2]
        rotor_start = np.where(reset[:, None], 0, state[0])
        load_start = np.where(reset[:, None], 0, state[2])
        rotor_balance = inertia * (result.rotor_velocity - rotor_start) - dt * result.motor_torque
        load_balance = result.qvel - load_start - dt * inverse * applied
        reaction = -dt * result.actuator_force
        transfer = dt * inverse * gear * result.actuator_force
        rotor_scale = inertia * (abs(expected[0]) + abs(before[0])) + dt * (abs(expected[3]) + abs(expected[4]))
        load_scale = abs(expected[2]) + abs(before[2]) + dt * inverse * (abs(applied) + abs(expected[5]))
        _check(rotor_balance - reaction, np.zeros(shape), rotor_scale)
        _check(load_balance - transfer, np.zeros(shape), load_scale)
        reference = expected[:3]
        state = result[:3]


def _pair(dtype, *, gear=2, stiffness=8, damping=0, inverse=1, dt=0.25, reset=False):
    data = [np.array([[value]], dtype) for value in (1, 0.5, -0.25, 3, -1, inverse)]
    params = [np.array([value], dtype) for value in (gear, 0.5, stiffness, damping)]
    return series_elastic_drive.step(*data, dt, *params, np.array([[-2, 1]], dtype), reset=reset)


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_fixed_load(dtype):
    result = _pair(dtype, inverse=0, reset=True)
    np.testing.assert_array_equal(np.array(result).ravel(), [0.25, 0.0625, 0, 1, 0.5, 1])


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_prescribed_load(dtype):
    result = _pair(dtype, inverse=0)
    assert result.qvel.item() == -0.25
    assert result.actuator_force.item() == 4
    assert result.rotor_velocity.item() == -0.5
    assert result.deflection.item() == 0.5


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_reverse_transmission(dtype):
    result = _pair(dtype, gear=-2)
    assert result.actuator_force.item() == 1.25
    assert result.qfrc_actuator.item() == -2.5
    assert result.qvel.item() == -1.125


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_disconnected_spring(dtype):
    result = _pair(dtype, stiffness=0)
    np.testing.assert_array_equal(np.array(result).ravel(), [1.5, 1.125, -0.5, 1, 0, 0])


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_pure_damper(dtype):
    result = _pair(dtype, stiffness=0, damping=1)
    assert result.actuator_force.item() == 1
    assert result.qvel.item() == 0
    assert result.rotor_velocity.item() == 1


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_instantaneous_force(dtype):
    result = _pair(dtype, dt=0, damping=2)
    np.testing.assert_array_equal(np.array(result).ravel(), [1, 0.5, -0.25, 1, 7, 14])


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_reset_before_motor_impulse(dtype):
    result = _pair(dtype, reset=True, gear=0)
    np.testing.assert_array_equal(np.array(result).ravel(), [0.25, 0.0625, -0.25, 1, 0.5, 0])


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('invalid', [dict(dt=-1), dict(inverse=-1), dict(stiffness=-1),
                                     dict(damping=-1), dict(gear=np.nan), dict(reset=1)])
def test_invalid_parameters(dtype, invalid):
    with pytest.raises(ValueError):
        _pair(dtype, **invalid)


@pytest.fixture(params=['level1', 'level2'])
def launch(request, tmp_path):
    from neuron_sim.actuation.drives.series_elastic_drive import kernel as drive
    from tests.support.kernel_contract_checks import simulator_only

    if request.param == 'level1':
        def simulate(kernel, data):
            with simulator_only():
                result = kernel.simulate(data)
            return drive.SeriesElasticResult(*(getattr(result, name) for name in kernel.writes))
        return simulate

    compiler = compiled_support.fresh()
    batches = count()

    def compiled(kernel, data):
        chunks = []
        for args in kernel.batches(data):
            folder = tmp_path / str(next(batches))
            folder.mkdir()
            neff, outputs = compiler.compile_trn2(kernel.function, *args, artifacts_dir=str(folder),
                                                  simulate_compiled=True)
            size = Path(neff).stat().st_size
            assert size > 0
            assert len(outputs) == 6
            assert all(field.shape == args[0].shape for field in outputs)
            chunks.append(outputs)
        return drive.SeriesElasticResult(*(np.concatenate(parts).reshape(-1, data.qvel.shape[1])[:data.nenv]
                                           for parts in zip(*chunks, strict=True)))
    return compiled


def reference(state, ctrl, applied, mobility, dt, params, reset, selected):
    rows = []
    for env in range(len(ctrl)):
        row = slice(env, env + 1)
        fields = [field[row] for field in (*state, ctrl, applied, mobility)]
        if selected[env]:
            result = numpy_ref.step(*fields, dt, *(field[env] for field in params), reset=reset[env])
        else:
            result = (*fields[:3], *(np.zeros_like(fields[0]) for _ in range(3)))
        rows.append(result)
    return numpy_ref.SeriesElasticResult(*(np.concatenate(parts) for parts in zip(*rows, strict=True)))


def check(actual, expected, state, mobility, selected, reset, dt):
    from neuron_sim.actuation.drives.series_elastic_drive import kernel as drive

    for name, got, want in zip(drive.BINDING.writes, actual, expected, strict=True):
        assert got.shape == want.shape and got.dtype == want.dtype == np.float32
        error = abs(got.astype(float) - want)
        ratio = error / (16 * np.finfo(np.float32).eps * (abs(want.astype(float)) + 1))
        assert ratio.max() <= 1, name
    for torque in actual[3:]:
        np.testing.assert_array_equal(torque[~selected].view(np.uint32), 0)
    np.testing.assert_array_equal(actual.motor_torque, expected.motor_torque)
    fixed = (mobility == 0) & ~(reset & selected)[:, None]
    np.testing.assert_array_equal(actual.qvel[fixed].view(np.uint32), state[2][fixed].view(np.uint32))
    for got, old in zip(actual[:3], state, strict=True):
        held = ~selected | ((dt == 0) & ~reset)
        np.testing.assert_array_equal(got[held].view(np.uint32), old[held].view(np.uint32))


@pytest.mark.simulator
@pytest.mark.compiled
@pytest.mark.parametrize('case,nenv', [('forward', 1), ('reverse', 7), ('fixed', 7), ('saturation', 7),
                                      ('zero_dt', 7), ('unload', 7), ('heterogeneous', 129)])
def test_joint_response(launch, case, nenv):
    from neuron_sim.actuation.drives.series_elastic_drive import kernel as drive

    rng = np.random.default_rng(145)
    shape = (nenv, 3)
    state = tuple(rng.uniform(-0.5, 0.5, (3, *shape)).astype(np.float32))
    state[2][0, 0] = -0.
    expected_state = tuple(field.copy() for field in state)
    mobility = rng.uniform(0.25, 1.75, shape).astype(np.float32)
    mobility[::4, 1] = 0
    if case == 'fixed':
        mobility.fill(0)
    dt = 0. if case == 'zero_dt' else 0.03125
    params = [np.tile(np.array(field, np.float32), (nenv, 1)) for field in
              ([2, 1.25, 0.75], [0.25, 1.5, 0.8], [8, 4, 0], [0.5, 0, 1])]
    params.append(np.tile(np.array([[-1, 0.5], [-0.25, 1], [-1, 1]], np.float32), (nenv, 1, 1)))
    if case == 'reverse':
        params[0] *= -1
    if case == 'heterogeneous':
        for field in params:
            field *= rng.uniform(0.5, 1.5, field.shape).astype(np.float32)
        params[0][::2] *= -1
    kernel = drive.build(nu=3, G=2 if case == 'unload' else 1)
    for tick in range(5 if case == 'unload' else 1):
        ctrl, applied = rng.uniform(-2, 2, (2, *shape)).astype(np.float32)
        if case in ('saturation', 'unload'):
            ctrl[:] = [9, -9, 0.25]
            if tick:
                ctrl.fill(0)
                applied.fill(0)
        selected = (np.arange(nenv) + tick) % 5 != 2
        reset = (np.arange(nenv) % 6 == 2) | ((np.arange(nenv) == 3) & (tick == 2))
        expected = reference(expected_state, ctrl, applied, mobility, dt, params, reset, selected)
        model = params if case == 'heterogeneous' else [field[0] for field in params]
        data = drive.bind(*state, ctrl, applied, mobility, dt, *model, reset=reset, selected=selected)
        actual = launch(kernel, data)
        check(actual, expected, state, mobility, selected, reset, dt)
        if case == 'saturation':
            np.testing.assert_array_equal(actual.motor_torque[0], [0.5, -0.25, 0.25])
            assert abs(actual.actuator_force[selected]).max() > 1
        if case == 'unload' and tick:
            assert not actual.motor_torque.any() and actual.actuator_force[selected].any()
        state, expected_state = actual[:3], expected[:3]


@pytest.mark.simulator
def test_level1_reverse_impulses():
    from neuron_sim.actuation.drives.series_elastic_drive import kernel as drive
    from tests.support.kernel_contract_checks import simulator_only

    fields = [np.array([[value]], np.float32) for value in (1, 0.5, -0.25, 3, -1, 1)]
    model = [np.array([value], np.float32) for value in (-2, 0.5, 8, 0)]
    with simulator_only():
        result = drive.step(*fields, 0.25, *model, np.array([[-2, 1]], np.float32))
    np.testing.assert_array_equal(np.asarray(result).ravel(), [0.875, 0.15625, -1.125, 1, 1.25, -2.5])
