"""Exercise the same standalone chain batches in NKI and trn2 instruction simulation.

Independent dense dynamics and discrete angular momentum checks.
"""

from itertools import count
from pathlib import Path

import numpy as np
import pytest

from neuron_sim.actuation.drives.drive_torsion_chain import reference as numpy_ref
from neuron_sim.actuation.drives.drive_torsion_chain import reference as drive_torsion_chain


@pytest.fixture(params=[pytest.param('nki', marks=pytest.mark.simulator),
                        pytest.param('trn2', marks=pytest.mark.compiled)])
def advance(request, monkeypatch, tmp_path):
    from neuron_sim.actuation.drives.drive_torsion_chain import kernel as chain
    from neuron_sim.runtime import conv as _conv

    if request.param == 'trn2':
        monkeypatch.setenv('NEURON_PLATFORM_TARGET_OVERRIDE', 'trn2')
        monkeypatch.setenv('NEURON_LOGICAL_NC_CONFIG', '1')
        from tests.support import compiled as compiled_support

        launches = count()

        def compiled(kernel, *args):
            folder = tmp_path / str(next(launches))
            folder.mkdir()
            neff, outputs = compiled_support.compile_trn2(kernel.function, *args, artifacts_dir=str(folder),
                                                          simulate_compiled=True)
            assert Path(neff).stat().st_size > 0
            return outputs

        monkeypatch.setattr(_conv.Kernel, 'simulate_batch', compiled)

    def checked(data):
        expected = numpy_ref.step(**data)
        actual = chain.step(**data)
        assert actual._fields == expected._fields
        peak = 0.
        for name, got, want in zip(actual._fields, actual, expected, strict=True):
            assert got.dtype == want.dtype == np.float32 and got.shape == want.shape
            reference = want.astype(np.float64)
            ratio = abs(got - reference) / (16 * np.finfo(np.float32).eps * (1 + abs(reference)))
            index = np.unravel_index(ratio.argmax(), ratio.shape)
            assert ratio[index] <= 1, (name, index, got[index], want[index], ratio[index])
            peak = max(peak, ratio[index])
        fixed = np.broadcast_to(data['fixed'], actual.qvel.shape)
        opened = ~np.broadcast_to(data['connected'], actual.twist.shape)
        np.testing.assert_array_equal(actual.qvel[fixed], 0)
        np.testing.assert_array_equal(actual.support_torque[~fixed], 0)
        np.testing.assert_array_equal(actual.segment_torque[opened], 0)
        np.testing.assert_array_equal(actual.dissipation[opened], 0)
        np.testing.assert_array_equal(actual.load_velocity, actual.qvel[:, -1])
        np.testing.assert_array_equal(actual.load_torque, actual.segment_torque[:, -1])
        assert np.all(actual.dissipation >= 0)
        return actual

    return checked


def _inputs(nenv=7, nodes=4):
    rng = np.random.default_rng(146 + nodes + nenv)

    def sample(shape):
        return rng.uniform(-0.75, 0.75, shape).astype(np.float32)

    return dict(qvel=sample((nenv, nodes)), twist=sample((nenv, nodes - 1)), load_angle=sample(nenv),
                end_torque=sample((nenv, 2)), timestep=1 / 32, inertia=np.linspace(.5, 2, nodes, dtype=np.float32),
                stiffness=np.linspace(7, 2, nodes - 1, dtype=np.float32),
                damping=np.linspace(.2, 1.5, nodes - 1, dtype=np.float32), fixed=False, connected=True)


@pytest.mark.parametrize('nenv,nodes', [(1, 2), (7, 6), (129, 4)])
def test_mixed_chain(advance, nenv, nodes):
    data = _inputs(nenv, nodes)
    fixed = np.zeros_like(data['qvel'], bool)
    connected = np.ones_like(data['twist'], bool)
    fixed[1::3, 0] = True
    fixed[2::4, -1] = True
    fixed[3::5, 1] = True
    connected[1::4, -1] = False
    connected[2::3, 0] = False
    data['qvel'][fixed] = 0
    advance(dict(data, fixed=fixed, connected=connected))


@pytest.mark.parametrize('side', [0, 1])
def test_isolation(advance, side):
    data = _inputs(2)
    for name in ('qvel', 'twist', 'load_angle', 'end_torque'):
        data[name][1] = data[name][0]
    data['end_torque'][1, side] += 9
    data['twist'][1, 1] += 5
    result = advance(dict(data, connected=[True, False, True]))
    isolated = slice(2, 4) if side == 0 else slice(0, 2)
    np.testing.assert_array_equal(result.qvel[0, isolated], result.qvel[1, isolated])
    assert result.qvel[0, 3 * side] != result.qvel[1, 3 * side]
    assert result.twist[1, 1] != data['twist'][1, 1]


@pytest.mark.parametrize('endpoint', [0, -1])
def test_boundary_exchange(advance, endpoint):
    data = _inputs()
    data['qvel'][:, endpoint] = 0
    data['fixed'] = np.arange(4) == endpoint % 4
    result = advance(data)
    sign = 1 if endpoint == 0 else -1
    reaction = sign * result.segment_torque[:, endpoint] - data['end_torque'][:, endpoint]
    np.testing.assert_array_equal(result.support_torque[:, endpoint], reaction)
    if endpoint == -1:
        np.testing.assert_array_equal(result.load_angle, data['load_angle'])


@pytest.mark.parametrize('mode', ['spring', 'damper', 'fixed', 'zero_dt'])
def test_limits(advance, mode):
    data = _inputs()
    if mode == 'fixed':
        data['fixed'] = True
        data['qvel'].fill(0)
    elif mode == 'zero_dt':
        data['timestep'] = 0
    else:
        data['damping' if mode == 'spring' else 'stiffness'].fill(0)
    result = advance(data)
    if mode in ('fixed', 'zero_dt'):
        for name in ('qvel', 'twist', 'load_angle'):
            np.testing.assert_array_equal(getattr(result, name), data[name])
    if mode != 'damper':
        np.testing.assert_array_equal(result.dissipation, 0)


def test_rollout(advance):
    data = _inputs()
    for tick in range(6):
        if tick == 2:
            data['connected'] = [True, False, True]
            data['end_torque'] = -data['end_torque'][:, ::-1]
        if tick == 4:
            data['connected'] = True
        result = advance(data)
        data.update(qvel=result.qvel, twist=result.twist, load_angle=result.load_angle)


def _check(actual, expected, dtype, scale=None):
    assert actual.shape == expected.shape
    if scale is None:
        scale = abs(expected)
    ratio = np.max(abs(actual.astype(float) - expected) / (16 * np.finfo(dtype).eps * (1 + scale)))
    assert ratio <= 1


def _dense(state, ends, dt, model, fixed, connected):
    inertia, stiffness, damping = (field.astype(float) for field in model)
    velocity, twist, load = (field.astype(float) for field in state)
    incidence = -np.diff(np.eye(inertia.size), axis=0)
    results = []
    for env, initial in enumerate(velocity):
        external = np.zeros_like(initial)
        external[[0, -1]] = ends[env]
        spring = np.diag(stiffness * connected[env])
        damper = np.diag(damping * connected[env])
        matrix = np.diag(inertia) + dt * incidence.T @ (damper + dt * spring) @ incidence
        rhs = inertia * initial + dt * (external - incidence.T @ spring @ twist[env])
        free = ~fixed[env]
        final = np.zeros_like(initial)
        final[free] = np.linalg.solve(matrix[np.ix_(free, free)], rhs[free])
        speed = incidence @ final
        stretch = twist[env] + dt * speed
        torque = spring @ stretch + damper @ speed
        reaction = np.where(fixed[env], incidence.T @ torque - external, 0)
        results.append((final, stretch, load[env] + dt * final[-1], final[-1], torque[-1],
                        torque, reaction, dt * speed * (damper @ speed)))
    return tuple(np.stack(values) for values in zip(*results, strict=True))


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('nenv', [1, 7, 129])
@pytest.mark.parametrize('constrained', [False, True])
def test_dense_reversal(dtype, nenv, constrained):
    rng = np.random.default_rng(4601)
    model = tuple(np.array(values, dtype) for values in (
        [0.5, 2, 1.25, 0.75], [7, 3, 5], [0.25, 1.5, 0.75],
    ))
    dt = 1 / 32
    fixed = np.zeros((nenv, 4), bool)
    connected = np.ones((nenv, 3), bool)
    if constrained:
        fixed[::2, 1] = True
        fixed[1::4, -1] = True
        fixed[3::5, 0] = True
        connected[2::3, 1] = False
        connected[4::5, -1] = False
    state = tuple(rng.uniform(-0.5, 0.5, shape).astype(dtype) for shape in ((nenv, 4), (nenv, 3), (nenv,)))
    state[0][fixed] = 0
    ends = rng.uniform(0.5, 2, (nenv, 2)).astype(dtype)
    ends[:, 1] *= -1
    for tick in range(8):
        if tick == 4:
            ends *= -1
        for field in (*state, *model):
            field.setflags(write=False)
        expected = _dense(state, ends, dt, model, fixed, connected)
        result = drive_torsion_chain.step(*state, ends, dt, *model, fixed=fixed, connected=connected)
        for actual, target in zip(result, expected, strict=True):
            assert actual.dtype == dtype
            _check(actual, target, dtype)
        np.testing.assert_array_equal(result.qvel[fixed], 0)
        np.testing.assert_array_equal(result.support_torque[~fixed], 0)
        np.testing.assert_array_equal(result.segment_torque[~connected], 0)
        np.testing.assert_array_equal(result.dissipation[~connected], 0)
        assert np.all(result.dissipation >= 0)
        inertia = model[0].astype(float)
        before = state[0].astype(float) * inertia
        after = result.qvel.astype(float) * inertia
        impulse = dt * (ends.astype(float).sum(axis=1) + result.support_torque.astype(float).sum(axis=1))
        scale = (abs(before) + abs(expected[0] * inertia)).sum(axis=1)
        scale += dt * (abs(ends.astype(float)).sum(axis=1) + abs(expected[6]).sum(axis=1))
        _check((after - before).sum(axis=1), impulse, dtype, scale)
        state = result[:3]


def _chain(dtype, nodes=4):
    return dict(qvel=np.zeros((1, nodes), dtype), twist=np.zeros((1, nodes - 1), dtype),
                load_angle=np.zeros(1, dtype), end_torque=np.zeros((1, 2), dtype), timestep=0.125,
                inertia=np.arange(1, nodes + 1, dtype=dtype), stiffness=np.full(nodes - 1, 4, dtype),
                damping=np.ones(nodes - 1, dtype))


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('speed', [-2, 0, 1.5])
def test_rigid_corotation(dtype, speed):
    data = _chain(dtype, 9)
    data['qvel'][:] = speed
    result = drive_torsion_chain.step(**data)
    np.testing.assert_array_equal(result.qvel, data['qvel'])
    np.testing.assert_array_equal(result.load_angle, speed * data['timestep'])
    for field in (result.twist, result.segment_torque, result.support_torque, result.dissipation):
        np.testing.assert_array_equal(field, 0)


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_uniform_acceleration(dtype):
    data = _chain(dtype)
    data['end_torque'][0, 0] = 10
    data['twist'][0] = [2.25, 1.75, 1]
    result = drive_torsion_chain.step(**data)
    speed = 10 * data['timestep'] / data['inertia'].astype(float).sum()
    _check(result.qvel, np.full((1, 4), speed), dtype)
    _check(result.twist, data['twist'].astype(float), dtype)
    _check(result.segment_torque, np.array([[9., 7., 4.]]), dtype)
    _check(result.dissipation, np.zeros((1, 3)), dtype)


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_energy_account(dtype):
    data = _chain(dtype)
    data['qvel'][0] = [1, 0, -1, 2]
    data['twist'][0] = [0.25, -0.5, 1]
    data['end_torque'][0] = [-2, 1]
    result = drive_torsion_chain.step(**data, fixed=[False, True, False, False])
    loss = result.dissipation.astype(float).sum(axis=1)
    for initial, final, weight in ((data['qvel'], result.qvel, data['inertia']),
                                   (data['twist'], result.twist, data['stiffness'])):
        start = initial.astype(float)
        end = final.astype(float)
        loss += (0.5 * weight.astype(float) * (end**2 - start**2 + (end - start)**2)).sum(axis=1)
    work = data['timestep'] * (data['end_torque'] * result.qvel[:, [0, -1]].astype(float)).sum(axis=1)
    _check(loss, work, dtype)


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize(('spring', 'damper'), [(4, 0), (0, 2), (4, 2)])
def test_internal_impulse_pair(dtype, spring, damper):
    data = _chain(dtype, 2)
    data['stiffness'][:] = spring
    data['damping'][:] = damper
    data['twist'][:] = 0.5
    data['qvel'][0] = [1, -0.5]
    result = drive_torsion_chain.step(**data)
    dt = data['timestep']
    feedback = damper + dt * spring
    torque = (0.5 * spring + 1.5 * feedback) / (1 + 1.5 * dt * feedback)
    _check(result.load_torque, np.array([torque]), dtype)
    _check(result.qvel, np.array([[1 - dt * torque, -0.5 + dt * torque / 2]]), dtype)
    _check(result.qvel.astype(float) @ np.array([1., 2.]), np.zeros(1), dtype)


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_open_isolates_subchains(dtype):
    data = _chain(dtype)
    data['twist'][0, 1] = 3
    data['end_torque'][0, 0] = -4
    result = drive_torsion_chain.step(**data, connected=[True, False, True])
    assert result.qvel[0, 1] < 0
    assert result.twist[0, 1] < 3
    np.testing.assert_array_equal(result.qvel[:, 2:], 0)
    np.testing.assert_array_equal(result.segment_torque[:, 1:], 0)
    np.testing.assert_array_equal(result.dissipation[:, 1:], 0)


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_all_fixed(dtype):
    data = _chain(dtype)
    data['twist'][0] = [1, -0.5, 0.25]
    data['end_torque'][0] = [2, -3]
    result = drive_torsion_chain.step(**data, fixed=True)
    np.testing.assert_array_equal(result.support_torque, [[2, -6, 3, 2]])
    np.testing.assert_array_equal(result.qvel, 0)
    np.testing.assert_array_equal(result.twist, data['twist'])
    np.testing.assert_array_equal(result.dissipation, 0)


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_zero_step(dtype):
    data = _chain(dtype)
    data['timestep'] = 0
    data['qvel'][0] = [1, 0, -1, 2]
    data['twist'][:] = 0.5
    result = drive_torsion_chain.step(**data)
    for field in ('qvel', 'twist', 'load_angle'):
        np.testing.assert_array_equal(getattr(result, field), data[field])
    np.testing.assert_array_equal(result.segment_torque, [[3, 3, -1]])
    np.testing.assert_array_equal(result.dissipation, 0)


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize(('field', 'value'), [('inertia', 0), ('damping', -1), ('stiffness', -1),
                                            ('twist', np.nan), ('end_torque', np.inf)])
def test_invalid_data(dtype, field, value):
    data = _chain(dtype)
    data[field].flat[0] = value
    with pytest.raises(ValueError):
        drive_torsion_chain.step(**data)
