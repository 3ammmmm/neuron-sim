"""Analytic joint projections and independent dense constraint-space replay.

Two independent execution levels against the reference's complete float32 histories.
"""

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from neuron_sim.solver.tgs.tgs_polynomial_joint.reference import tgs_polynomial_joint
from neuron_sim.solver.tgs.tgs_polynomial_joint.reference import tgs_polynomial_joint as reference
from tests.support import compiled


@pytest.mark.parametrize('dtype', [np.float64, np.float32])
@pytest.mark.parametrize('slope,cap', [(2, np.inf), (-2, np.inf), (2, 0.25), (-2, 0.125), (0, np.inf), (1, 0)])
def test_linear_projection(dtype, slope, cap):
    position = np.array([[1.5, -0.25]], dtype)
    velocity = np.array([[-1, 2]], dtype)
    result = tgs_polynomial_joint(position, velocity, [1, 0.25], [[0, 1]], [0.5, slope, 0, 0, 0],
                                  0.5, 1, 4, cap, qpos0=[0.5, -0.5])
    error = 0.5 - slope * 0.25
    response = 1 + slope**2 / 4
    impulse = min(cap, max(-cap, (-2 * error + 1 + 2 * slope) / response))
    speed = np.array([-1 + impulse, 2 - slope * impulse / 4])
    expected = (error, slope, response, impulse, [1.5, -0.25] + 0.5 * speed, speed)
    for field, value in zip(result, expected, strict=True):
        assert field.dtype == dtype
        np.testing.assert_array_equal(field[0, :, 0], np.atleast_1d(value))


@pytest.mark.parametrize('dtype', [np.float64, np.float32])
def test_constant_with_moving_second_joint(dtype):
    result = tgs_polynomial_joint(np.array([[0, 1]], dtype), np.array([[0, -2]], dtype),
                                  [0.5, 2], [[0, 1]], [0.5, 0, 0, 0, 0], 1, 2, 3)
    np.testing.assert_array_equal(result.derivative, 0)
    np.testing.assert_array_equal(result.response, 0.5)
    np.testing.assert_array_equal(result.impulse, [[[2, -2]]])
    np.testing.assert_array_equal(result.qvel, [[[1, 0], [-2, -2]]])
    np.testing.assert_array_equal(result.qpos, [[[0.5, 0.5], [0, -1]]])


@pytest.mark.parametrize('dtype', [np.float64, np.float32])
@pytest.mark.parametrize('direction', [-1, 1])
def test_cross_stationary_point(dtype, direction):
    result = tgs_polynomial_joint(np.array([[0.25, -0.5 * direction]], dtype), np.array([[-1, direction]], dtype),
                                  1, [[0, 1]], [0, 0, 1, 0, 0], 1.5, 3, 2)
    np.testing.assert_array_equal(result.derivative, [[[-direction, 0, direction]]])
    np.testing.assert_array_equal(result.error, [[[0, -0.25, -0.25]]])
    np.testing.assert_array_equal(result.response, [[[2, 1, 2]]])
    np.testing.assert_array_equal(result.impulse, [[[0, 1.5, 0.5]]])
    np.testing.assert_array_equal(result.qvel, [[[-1, 0.5, 1], [direction, direction, direction / 2]]])
    np.testing.assert_array_equal(result.qpos, [[[-0.25, 0, 0.5], [0, direction / 2, 0.75 * direction]]])


@pytest.mark.parametrize('dtype', [np.float64, np.float32])
def test_disabled_and_no_response(dtype):
    position = np.array([[1, 0], [1, 0], [1, 0]], dtype)
    velocity = np.array([[1, -1], [1, -1], [1, 0]], dtype)
    with np.errstate(all='raise'):
        result = tgs_polynomial_joint(position, velocity, [[1, 1], [0, 0], [0, 1]], [[0, 1]],
                                      [0, 0, 1, 0, 0], 1, 2, 3, eq_active=[[False], [True], [True]])
    for field in result[:4]:
        np.testing.assert_array_equal(field[0], 0)
    np.testing.assert_array_equal(result.error[:, 0], [[0, 0], [1, 1.25], [1, 1.5]])
    np.testing.assert_array_equal(result.response, 0)
    np.testing.assert_array_equal(result.impulse, 0)
    np.testing.assert_array_equal(result.qvel, np.repeat(velocity[..., None], 2, axis=-1))
    np.testing.assert_array_equal(result.qpos, position[..., None] + velocity[..., None] * [0.5, 1])


def _replay(position, velocity, weights, pairs, coeff, active, cap, duration, steps, sweeps):
    mass_inv = np.diag(weights)
    history = []
    for _ in range(steps):
        jacobian = np.zeros((len(pairs), len(position)))
        error = np.zeros(len(pairs))
        derivative = np.zeros(len(pairs))
        for row, (left, right) in enumerate(pairs):
            if active[row]:
                argument = position[right]
                error[row] = position[left] - sum(term * argument**power for power, term in enumerate(coeff[row]))
                derivative[row] = sum(power * coeff[row, power] * argument**(power - 1) for power in range(1, 5))
                jacobian[row, left], jacobian[row, right] = 1, -derivative[row]
        gram = jacobian @ mass_inv @ jacobian.T
        rhs = -error / duration - jacobian @ velocity
        impulse = np.zeros(len(pairs))
        for _ in range(sweeps):
            for row in range(len(pairs)):
                if gram[row, row]:
                    impulse[row] = 0
                    free = (rhs[row] - gram[row] @ impulse) / gram[row, row]
                    impulse[row] = min(cap[row], max(-cap[row], free))
        velocity = velocity + mass_inv @ jacobian.T @ impulse
        position = position + duration * velocity
        history.append((error, derivative, gram.diagonal(), impulse, position, velocity))
    return tuple(np.stack(field, axis=-1) for field in zip(*history, strict=True))


@pytest.mark.parametrize('dtype', [np.float64, np.float32])
@pytest.mark.parametrize('nenv', [1, 129])
@pytest.mark.parametrize('sweeps', [1, 3])
def test_shared_continuous_steps(dtype, nenv, sweeps):
    rng = np.random.default_rng(84)
    position = rng.uniform(-0.5, 0.5, (nenv, 4)).astype(dtype)
    velocity = rng.uniform(-0.75, 0.75, position.shape).astype(dtype)
    weights = rng.uniform(0.75, 1.5, position.shape).astype(dtype)
    pairs = [(0, 1), (1, 2), (3, 1)]
    coeff = np.array([[0.125, -0.5, 0.75, 0.25, -0.125], [-0.25, 0.5, 0, -0.5, 0.25],
                      [0, 0.25, -0.25, 0, 0.5]], dtype)
    active = np.ones((nenv, 3), bool)
    active[1::3, 1] = False
    cap = np.array([0.25, 0.5, np.inf], dtype)
    original = position.copy(), velocity.copy()
    replay = [_replay(position[env].astype(float), velocity[env].astype(float), weights[env].astype(float),
                      pairs, coeff.astype(float), active[env], cap, 0.5, 6, sweeps) for env in range(nenv)]
    expected = tuple(np.stack(field) for field in zip(*replay, strict=True))
    state = position, velocity
    for start in (0, 3):
        result = tgs_polynomial_joint(*state, weights, pairs, coeff, 1.5, 3, sweeps, cap, active)
        for name, actual, history in zip(result._fields, result, expected, strict=True):
            reference = history[..., start:start + 3]
            assert actual.dtype == dtype and actual.shape == reference.shape
            ratio = np.abs(actual - reference) / (16 * np.finfo(dtype).eps * (1 + np.abs(reference)))
            assert ratio.max() <= 1, (name, ratio.max())
        for field in result[:4]:
            np.testing.assert_array_equal(field[~active], 0)
        assert np.all(np.abs(result.impulse) <= cap[None, :, None])
        state = result.qpos[..., -1], result.qvel[..., -1]
    np.testing.assert_array_equal(position, original[0])
    np.testing.assert_array_equal(velocity, original[1])


@pytest.fixture(scope="module")
def compiler():
    return compiled.fresh()


def _case(case):
    if case in ("forward", "reverse"):
        direction = 1 if case == "forward" else -1
        return (np.array([[.25, -.5 * direction]], np.float32), np.array([[-1, direction]], np.float32),
                dict(inv_mass=1, joint_ids=[[0, 1]], polycoef=[0, 0, 1, 0, 0], timestep=1.5,
                     substeps=3, iterations=2))
    if case == "inactive":
        return (np.array([[1, 0], [1, 0], [1, 0]], np.float32), np.array([[1, -1], [1, -1], [1, 0]], np.float32),
                dict(inv_mass=[[1, 1], [0, 0], [0, 1]], joint_ids=[[0, 1]], polycoef=[0, 0, 1, 0, 0],
                     timestep=1, substeps=2, iterations=2, eq_active=[[False], [True], [True]]))
    nenv = 129 if case == "tail" else 7
    rng = np.random.default_rng(184)
    position = rng.uniform(-.4, .4, (nenv, 3)).astype(np.float32)
    velocity = rng.uniform(-.3, .3, position.shape).astype(np.float32)
    pairs = [[2, 0], [0, 1]] if case == "shared" else [[1, 2], [0, 2]]
    coeff = rng.uniform(-.5, .5, (nenv, 2, 5)).astype(np.float32)
    cap = rng.uniform(.1, .7, (nenv, 2)).astype(np.float32)
    cap[0] = [0, np.inf]
    active = rng.random((nenv, 2)) > .15
    active[-1] = True
    return (position, velocity,
            dict(inv_mass=rng.uniform(.5, 1.5, position.shape).astype(np.float32), joint_ids=pairs,
                 polycoef=coeff, timestep=1., substeps=2, iterations=2, max_impulse=cap, eq_active=active,
                 qpos0=rng.uniform(-.1, .1, position.shape).astype(np.float32)))


def _bound(level, compiler, folder, position, velocity, params):
    from neuron_sim.runtime import conv as _conv
    from neuron_sim.solver.tgs.tgs_polynomial_joint import kernel as device
    from tests.support import kernel_contract_checks as _testing

    nenv, ndof = position.shape
    nrow, steps = np.shape(params["joint_ids"])[-2], params["substeps"]
    kernel = device.build(ndof=ndof, nrow=nrow, substeps=steps, iterations=params["iterations"])
    assert kernel.writes == ("error", "derivative", "response", "impulse", "qpos", "qvel")
    assert 0 < kernel.sbuf_peak <= _conv.CAPACITY
    assert kernel.instructions["DMA"] == 15
    data = SimpleNamespace(nenv=nenv, qpos_in=position, qvel_in=velocity)
    for name, shape, default in (("joint_ids", (nrow, 2), None), ("inv_mass", (ndof,), None),
                                 ("polycoef", (nrow, 5), None), ("timestep", (), None), ("qpos0", (ndof,), 0),
                                 ("eq_active", (nrow,), True), ("max_impulse", (nrow,), np.inf)):
        setattr(data, name, np.broadcast_to(params.get(name, default), (nenv, *shape)))
    batches = []
    for batch, args in enumerate(kernel.batches(data)):
        if level == "nki":
            with _testing.simulator_only():
                batches.append(kernel.simulate_batch(*args))
            continue
        artifacts = folder / str(batch)
        artifacts.mkdir(parents=True)
        neff, outputs = compiler.compile_trn2(kernel.function, *args, artifacts_dir=str(artifacts),
                                              simulate_compiled=True)
        assert Path(neff).stat().st_size > 0
        batches.append(outputs)
    assert len(batches) == (nenv + 127) // 128
    return tuple(np.concatenate(parts)[:nenv, 0] for parts in zip(*batches, strict=True))


def _check(actual, expected, exact):
    for name, result, target in zip(expected._fields, actual, expected, strict=True):
        assert result.shape == target.shape and result.dtype == target.dtype == np.float32
        assert np.isfinite(result).all()
        difference = np.abs(result.astype(np.float64) - target)
        ratio = difference / (16 * np.finfo(np.float32).eps * (1 + np.abs(target.astype(np.float64))))
        assert ratio.max() <= 1, name
        if exact:
            np.testing.assert_array_equal(result.view(np.uint32), target.view(np.uint32))
    no_response = expected.response == 0
    for field, result in zip(expected[2:4], actual[2:4], strict=True):
        np.testing.assert_array_equal(result[no_response].view(np.uint32), field[no_response].view(np.uint32))


@pytest.mark.compiled
@pytest.mark.parametrize("level", [pytest.param("nki", marks=pytest.mark.simulator), "trn2"])
@pytest.mark.parametrize("case", ["forward", "reverse", "inactive", "shared", "tail", "continuation"])
def test_history(case, level, compiler, tmp_path):
    from neuron_sim.solver.tgs.tgs_polynomial_joint import kernel as device
    from tests.support import kernel_contract_checks as _testing

    position, velocity, params = _case(case)
    state = position, velocity
    for frame in range(2 if case == "continuation" else 1):
        expected = reference(position, velocity, **params)
        if level == "nki":
            with _testing.simulator_only():
                actual = device.tgs_polynomial_joint(*state, **params)
        else:
            actual = _bound(level, compiler, tmp_path / str(frame), *state, params)
        _check(actual, expected, case == "inactive")
        if case in ("forward", "reverse"):
            direction = 1 if case == "forward" else -1
            np.testing.assert_array_equal(actual[1][0, 0], [-direction, 0, direction])
        position, velocity = expected.qpos[..., -1], expected.qvel[..., -1]
        state = actual[4][..., -1], actual[5][..., -1]


@pytest.mark.compiled
@pytest.mark.parametrize("level", [pytest.param("nki", marks=pytest.mark.simulator), "trn2"])
def test_runtime_pairs(level, compiler, tmp_path):
    position = np.array([[.5, -.25, 1], [.5, -.25, 1]], np.float32)
    velocity = np.array([[-.5, .25, 1], [-.5, .25, 1]], np.float32)
    pairs = [[[1, 0]], [[0, 2]]]
    params = dict(inv_mass=[.5, 1, 0], polycoef=[.25, -.5, 0, 0, 0], timestep=.25, substeps=1, iterations=1)
    actual = _bound(level, compiler, tmp_path, position, velocity, dict(params, joint_ids=pairs))
    for env, pair in enumerate(pairs):
        expected = reference(position[env:env + 1], velocity[env:env + 1], joint_ids=pair, **params)
        _check(tuple(field[env:env + 1] for field in actual), expected, False)
    np.testing.assert_array_equal(actual[5][:, 2, 0], velocity[:, 2])
