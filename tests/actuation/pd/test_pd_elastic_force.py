"""Independent end-state momentum, spring, kinematic and control equations, then every actual device state
replayed against the float32 implicit controller."""

from pathlib import Path

import numpy as np
import pytest

from neuron_sim.actuation.pd.pd_elastic_force import reference as pd_elastic_force
from neuron_sim.actuation.pd.pd_elastic_force import reference as numpy_ref


def _case(dtype, nenv=1):
    scale = (1 + np.arange(nenv) % 13 / 32).astype(dtype)[:, None]
    return dict(
        inertia=scale[..., None] * np.array([[2, -.5], [-.5, 1.5]], dtype),
        qvel=scale * np.array([.125, -.25], dtype), qfrc_applied=scale * np.array([-.5, .25], dtype),
        rotor_velocity=scale * np.array([.25, .375, -.125], dtype),
        deflection=scale * np.array([.0625, -.125, .25], dtype), axis=np.array([1, 0, 1]),
        gear=[2, 1.5, -1], rotor_inertia=[.75, 1, .5], stiffness=[4, 2, 3], damping=[.25, .5, .125],
        target_force=scale * np.array([1, -.75, -.5], dtype), kp=[1, .5, .75], kd=[.5, .25, .25],
        timestep=scale[:, 0] / 32, integral=scale * np.array([.125, -.25, .0625], dtype),
        ki=[.75, 1, .5], backcalc=[1, .5, .25], integral_min=-.5, integral_max=.5,
        torque_min=[-.75, -.5, -.75], torque_max=[.625, .75, 1.5],
    )


def _reference(data):
    mass = data['inertia']
    nenv, nv = mass.shape[:2]
    axis = data['axis']
    nu = len(axis)
    slots = {key: np.broadcast_to(np.asarray(value, mass.dtype), (nenv, nu)).astype(float)
             for key, value in data.items() if key not in ('axis', 'inertia', 'qvel', 'qfrc_applied', 'timestep')}
    identity = np.eye(nu)
    zero = np.zeros_like(identity)
    empty = np.zeros((nu, nv))
    rows = []
    for env in range(nenv):
        row = {key: values[env] for key, values in slots.items()}
        dt = float(data['timestep'][env])
        inertia = mass[env].astype(float)
        velocity = data['qvel'][env].astype(float)
        external = data['qfrc_applied'][env].astype(float)
        rotor = row['rotor_velocity']
        stretch = row['deflection']
        gear = row['gear']
        moment = np.diag(gear) @ np.eye(nv)[axis]
        motor_mass = np.diag(row['rotor_inertia'])
        spring = np.diag(row['stiffness'])
        damper = np.diag(row['damping'])
        measured = gear * (spring @ stretch + damper @ (rotor - moment @ velocity))
        gain = np.diag(row['kp'])
        drag = np.diag(row['kd'])
        bias = np.where(row['ki'] > 0, np.clip(row['integral'], row['integral_min'], row['integral_max']), 0)
        system = np.block([
            [motor_mass, empty, zero, dt * identity, -dt * identity],
            [empty.T, inertia, empty.T, -dt * moment.T, empty.T],
            [-dt * identity, dt * moment, identity, zero, zero],
            [-damper, damper @ moment, -spring, identity, zero],
            [drag, empty, zero, gain, identity],
        ])
        rhs = np.concatenate((motor_mass @ rotor, inertia @ velocity + dt * external, stretch,
                              np.zeros(nu), (identity + gain) @ (row['target_force'] / gear) + bias))
        request = np.linalg.solve(system, rhs)[-nu:]
        motor = np.clip(request, row['torque_min'], row['torque_max'])
        system[-nu:, :-nu] = 0
        rhs[-nu:] = motor
        solution = np.linalg.solve(system, rhs)
        end_rotor, load, end_stretch, force, _ = np.split(solution, [nu, nu + nv, 2 * nu + nv, 3 * nu + nv])
        load_force = gear * force
        history = row['integral'].copy()
        for slot in range(nu):
            if row['ki'][slot] > 0:
                error = (row['target_force'][slot] - load_force[slot]) / gear[slot]
                update = bias[slot] + dt * row['ki'][slot] * error
                update -= dt * row['backcalc'][slot] * (request[slot] - motor[slot])
                history[slot] = max(row['integral_min'][slot], min(update, row['integral_max'][slot]))
        rows.append((measured, request, motor, request != motor, end_rotor, end_stretch, load,
                     force, load_force, moment.T @ force, history))
    return tuple(np.stack(column) for column in zip(*rows, strict=True))


def _check(data):
    expected = _reference(data)
    actual = pd_elastic_force.step(**data)
    dtype = data['inertia'].dtype
    unit = 16 * np.finfo(dtype).eps
    near = np.zeros_like(expected[3])
    for key in ('torque_min', 'torque_max'):
        limit = np.asarray(data[key], dtype=dtype).astype(float)
        near |= abs(expected[1] - limit) < unit * (1 + abs(limit))
    assert near.sum() <= .01 * near.size
    worst = 0
    for name, value, reference in zip(actual._fields, actual, expected, strict=True):
        assert value.shape == reference.shape
        if name == 'saturated':
            assert value.dtype == bool
            np.testing.assert_array_equal(value[~near], reference[~near])
        else:
            assert value.dtype == dtype
            ratio = abs(value.astype(float) - reference) / (unit * (1 + abs(reference)))
            assert np.all(ratio <= 1), (name, ratio.max())
            worst = max(worst, ratio.max())
    return actual


@pytest.mark.parametrize('dtype', [np.float64, np.float32])
@pytest.mark.parametrize('nenv', [1, 7, 129])
@pytest.mark.parametrize('limited', [False, True])
def test_joint_equations(dtype, nenv, limited):
    data = _case(dtype, nenv)
    if not limited:
        data.update(torque_min=-8, torque_max=8)
    result = _check(data)
    assert result.saturated.any() == limited
    assert not result.saturated[:, 2].any()


@pytest.mark.parametrize('dtype', [np.float64, np.float32])
def test_actual_force_after_clipping(dtype):
    data = _case(dtype)
    data.update(torque_min=0, torque_max=0, backcalc=0)
    stopped = _check(data)
    np.testing.assert_array_equal(stopped.motor_torque, 0)
    assert stopped.load_force[0, 0] > 0
    data.update(torque_min=-8, torque_max=8)
    free = _check(data)
    assert stopped.load_force[0, 0] < free.load_force[0, 0]
    assert stopped.next_integral[0, 0] > free.next_integral[0, 0]


@pytest.mark.parametrize('dtype', [np.float64, np.float32])
def test_constant_preload(dtype):
    data = _case(dtype)
    data.update(qvel=np.zeros((1, 2), dtype), rotor_velocity=0, integral=0, torque_min=-2, torque_max=2,
                target_force=[.5, -.375, -.75], qfrc_applied=np.array([[.375, .25]], dtype))
    result = _check(data)
    np.testing.assert_array_equal(result.load_force, [data['target_force']])
    np.testing.assert_array_equal(result.next_integral, 0)
    np.testing.assert_array_equal(result.qvel, 0)
    np.testing.assert_array_equal(result.rotor_velocity, 0)


@pytest.mark.parametrize('dtype', [np.float64, np.float32])
def test_zero_gains(dtype):
    data = _case(dtype, 129)
    scale = (1 + np.arange(129, dtype=dtype)[:, None] / 32)
    data['target_force'] = scale * np.array([1, -.75, -.5], dtype)
    data.update(kp=0, kd=0, ki=0)
    result = _check(data)
    np.testing.assert_array_equal(result.unlimited_torque, data['target_force'] / np.array(data['gear'], dtype))
    np.testing.assert_array_equal(result.saturated, result.unlimited_torque != result.motor_torque)
    np.testing.assert_array_equal(result.next_integral, data['integral'])


@pytest.mark.parametrize('dtype', [np.float64, np.float32])
@pytest.mark.parametrize('stiffness,damping', [(0, .5), (4, 0), (0, 0)])
def test_passive_elements(dtype, stiffness, damping):
    data = _case(dtype, 7)
    data.update(stiffness=stiffness, damping=damping)
    result = _check(data)
    if not stiffness and not damping:
        np.testing.assert_array_equal(result.qfrc_actuator, 0)


@pytest.mark.parametrize('dtype', [np.float64, np.float32])
def test_saturation_recovery(dtype):
    data = _case(dtype, 129)
    data.update(integral_min=-.25, integral_max=.25, target_force=[4, -3, -1])
    for frame in range(16):
        if frame == 6:
            data['target_force'] = [0, 0, 0]
        result = _check(data)
        if frame < 6:
            assert result.saturated[:, :2].all()
        elif frame < 12:
            np.testing.assert_array_equal(result.motor_torque[:, 0], data['torque_min'][0])
            assert not result.saturated[:, 1].any()
        elif frame == 12:
            assert 0 < result.saturated[:, 0].sum() < 129
        else:
            assert not result.saturated.any()
        data.update(qvel=result.qvel, rotor_velocity=result.rotor_velocity, deflection=result.deflection,
                    integral=result.next_integral)


@pytest.mark.parametrize('dtype', [np.float64, np.float32])
def test_zero_step(dtype):
    data = _case(dtype, 7)
    data['timestep'].fill(0)
    result = _check(data)
    for name in ('qvel', 'rotor_velocity', 'deflection'):
        np.testing.assert_array_equal(getattr(result, name), data[name])
    np.testing.assert_array_equal(result.load_force, result.measured_force)


@pytest.mark.parametrize('dtype', [np.float64, np.float32])
@pytest.mark.parametrize('key,value', [('axis', [0, 2, 1]), ('gear', 0), ('rotor_inertia', 0),
                                       ('damping', -1), ('kp', -1), ('torque_max', -2)])
def test_invalid_parameters(dtype, key, value):
    data = _case(dtype)
    data[key] = value
    with pytest.raises(ValueError):
        pd_elastic_force.step(**data)


BOUND = 16 * np.finfo(np.float32).eps


def _compiled(leaf, data, folder):
    from neuron_sim.actuation.pd.pd_elastic_force import kernel

    from tests.support import compiled

    compiler = compiled.fresh()
    chunks = []
    for number, args in enumerate(leaf.batches(data)):
        path = folder / str(number)
        path.mkdir(parents=True)
        neff, outputs = compiler.compile_trn2(leaf.function, *args, artifacts_dir=str(path), simulate_compiled=True)
        assert Path(neff).stat().st_size > 0
        assert outputs[3].dtype == np.int32 and np.isin(outputs[3], [0, 1]).all()
        chunks.append(outputs)
    return kernel.ElasticForceResult(*(
        np.concatenate(parts).reshape(-1, *getattr(data, name).shape[1:])[:data.nenv].astype(getattr(data, name).dtype)
        for name, parts in zip(leaf.writes, zip(*chunks, strict=True), strict=True)
    ))


def _compare(case, actual):
    expected = numpy_ref.step(**case)
    near = np.zeros_like(expected.saturated)
    for name in ('torque_min', 'torque_max'):
        limit = np.asarray(case[name], np.float32)
        near |= abs(expected.unlimited_torque - limit) < BOUND * (abs(limit) + 1)
    assert near.mean() <= .01
    for name in expected._fields:
        got, want = getattr(actual, name), getattr(expected, name)
        assert got.shape == want.shape and got.dtype == want.dtype
        if name == 'saturated':
            np.testing.assert_array_equal(got, want)
        else:
            ratio = abs(got.astype(np.float64) - want) / (BOUND * (abs(want.astype(np.float64)) + 1))
            worst = np.unravel_index(ratio.argmax(), ratio.shape)
            assert ratio.max() <= 1, (name, worst, got[worst], want[worst])
    np.testing.assert_array_equal(actual.motor_torque, np.clip(actual.unlimited_torque,
                                  np.float32(case['torque_min']), np.float32(case['torque_max'])))
    frozen = np.broadcast_to(np.asarray(case['ki']) == 0, expected.next_integral.shape)
    np.testing.assert_array_equal(actual.next_integral[frozen], expected.next_integral[frozen])


@pytest.mark.parametrize('device', [pytest.param('nki', marks=pytest.mark.simulator),
                                    pytest.param('trn2', marks=pytest.mark.compiled)])
@pytest.mark.parametrize('scenario,nenv,frames', [
    ('preload', 1, 1), ('shared', 129, 1), ('free', 7, 1), ('frozen', 7, 1),
    ('release', 7, 3), ('reset', 7, 3), ('stationary', 7, 1),
])
def test_step(device, scenario, nenv, frames, tmp_path):
    from neuron_sim.runtime import conv as _conv
    from tests.support import kernel_contract_checks as _testing
    from neuron_sim.actuation.pd.pd_elastic_force import kernel

    case = _case(np.float32, nenv)
    if scenario == 'preload':
        case.update(qvel=0, rotor_velocity=0, damping=0, target_force=0, qfrc_applied=0)
    elif scenario == 'shared':
        case['target_force'][-1] = [-2, 3, 1]
    elif scenario == 'free':
        case.update(torque_min=-np.inf, torque_max=np.inf, axis=[0, 0, 0], gear=[-1.3, 2.1, .8])
    elif scenario == 'frozen':
        case.update(ki=[0, 1, 0], kp=0, kd=0, integral=[1, -.8, -.9], target_force=[.5, -.3, .25])
    elif scenario == 'release':
        case.update(target_force=[4, -3, -1], integral_min=-.25, integral_max=.25)
    elif scenario == 'stationary':
        case.update(timestep=0, stiffness=0)
    leaf = kernel.build(nv=case['inertia'].shape[1], axis=case['axis'])
    assert leaf.sbuf_peak <= _conv.CAPACITY
    for frame in range(frames):
        if scenario == 'release' and frame == 1:
            case['target_force'] = [0, 0, 0]
        if scenario == 'reset' and frame == 1:
            case['integral'] = case['integral'].copy()
            case['integral'][[1, 5]] = 0
        data = kernel.bind(**case)
        if device == 'nki':
            with _testing.simulator_only():
                actual = leaf.simulate(data)
        else:
            actual = _compiled(leaf, data, tmp_path / str(frame))
        _compare(case, actual)
        if scenario == 'release':
            assert np.all(actual.saturated[:, 1] == (frame == 0))
        if scenario == 'preload':
            np.testing.assert_array_equal(actual.measured_force, [[.5, -.375, -.75]])
        if scenario == 'stationary':
            for name in ('qvel', 'rotor_velocity', 'deflection'):
                np.testing.assert_array_equal(getattr(actual, name), case[name])
        case.update(qvel=actual.qvel, rotor_velocity=actual.rotor_velocity, deflection=actual.deflection,
                    integral=actual.next_integral)


@pytest.mark.simulator
def test_nki_rejects_stale_history(monkeypatch):
    from neuron_sim.runtime import conv as _conv
    from tests.support import kernel_contract_checks as _testing
    from neuron_sim.actuation.pd.pd_elastic_force import kernel

    issue = _conv.Context.issue

    def stale(cx, op, dst, left, right=None):
        if op == 'copy_if' and dst == cx.fields['next_integral'] and left == cx.fields['integral']:
            return issue(cx, 'copy', dst, left)
        return issue(cx, op, dst, left, right)

    monkeypatch.setattr(_conv.Context, 'issue', stale)
    case = _case(np.float32, 7)
    with _testing.simulator_only():
        wrong = kernel.step(**case)
    with pytest.raises(AssertionError, match='next_integral'):
        _compare(case, wrong)
