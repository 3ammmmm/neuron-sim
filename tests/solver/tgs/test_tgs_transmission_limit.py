"""Closed-form stops and an independent row-space TGS replay.

Shared float32 reference checks for both NKI execution levels.

Compare the trn2 compiler's instruction simulation, including every tail batch.
"""

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from neuron_sim.solver.tgs.tgs_transmission_limit.reference import tgs_transmission_limit
from neuron_sim.solver.tgs.tgs_transmission_limit.reference import tgs_transmission_limit as reference
from tests.support import compiled


@pytest.mark.parametrize('dtype', [np.float64, np.float32])
@pytest.mark.parametrize('length,arm,velocity,cap,expected', [
    (1, 2, -2, np.inf, (0, -1, 1)),
    (1, 2, 2, np.inf, (2, 1, -1)),
    (1, -2, 2, np.inf, (0, 1, 1)),
    (1, -2, -2, np.inf, (2, -1, -1)),
    (0, 2, 1, np.inf, (1, 1, 0)),
    (2, 2, 1, np.inf, (2, 0, -1)),
    (1, 2, 0, np.inf, (1, 0, 0)),
    (-1, 2, 0, np.inf, (0, 1, 1)),
    (3, 2, 0, np.inf, (2, -1, -1)),
    (1, 2, -2, 0.25, (-0.75, -1.75, 0.25)),
    (1, 2, 2, 0.5, (2.5, 1.5, -0.5)),
    (1, 2, -2, 0, (-1, -2, 0)),
])
def test_single_dof(dtype, length, arm, velocity, cap, expected):
    result = tgs_transmission_limit(np.array([[length]], dtype), np.array([[[arm]]], dtype),
                                    np.array([[velocity]], dtype), 0.5, 0, 2, 0.5, 1, 3, cap)
    end, speed, impulse = expected
    for field, value in zip(result, (end, arm * speed, speed, 2, impulse, [impulse, 0, 0]), strict=True):
        assert field.dtype == dtype
        np.testing.assert_array_equal(field.ravel(), np.atleast_1d(value))


@pytest.mark.parametrize('dtype', [np.float64, np.float32])
def test_switch_sides(dtype):
    result = tgs_transmission_limit(np.array([[-1]], dtype), np.ones((1, 1, 1), dtype),
                                    np.zeros((1, 1), dtype), 1, 0, 1, 2, 4, 2)
    np.testing.assert_array_equal(result.actuator_length, [[[0, 1, 1, 1]]])
    np.testing.assert_array_equal(result.qvel, [[[2, 2, 0, 0]]])
    np.testing.assert_array_equal(result.impulse, [[[2, 0, -2, 0]]])


@pytest.mark.parametrize('dtype', [np.float64, np.float32])
@pytest.mark.parametrize('sign', [-1, 1])
def test_late_stop(dtype, sign):
    result = tgs_transmission_limit(np.zeros((1, 1), dtype), np.ones((1, 1, 1), dtype),
                                    np.array([[sign]], dtype), 1, -0.75, 0.75, 1.5, 3, 2)
    np.testing.assert_array_equal(result.actuator_length, sign * np.array([[[0.5, 0.75, 0.75]]]))
    np.testing.assert_array_equal(result.qvel, sign * np.array([[[1, 0.5, 0]]]))
    np.testing.assert_array_equal(result.impulse, -sign * np.array([[[0, 0.5, 0.5]]]))


@pytest.mark.parametrize('dtype', [np.float64, np.float32])
def test_shared_release(dtype):
    result = tgs_transmission_limit(np.zeros((1, 2), dtype), np.ones((1, 2, 1), dtype),
                                    np.array([[-1]], dtype), 1, [0, 1], 3, 1, 1, 3)
    np.testing.assert_array_equal(result.delta[0, :, 0], [[1, -1, 0], [1, 1, 0]])
    np.testing.assert_array_equal(result.impulse, [[[0], [2]]])
    np.testing.assert_array_equal(result.qvel, [[[1]]])
    np.testing.assert_array_equal(result.actuator_length, [[[1], [1]]])


@pytest.mark.parametrize('dtype', [np.float64, np.float32])
def test_no_response(dtype):
    with np.errstate(all='raise'):
        result = tgs_transmission_limit(np.array([[3, 0]], dtype), np.array([[[0, 0], [0, -2]]], dtype),
                                        np.array([[1, 2]], dtype), [1, 0], 0, 1, 1, 2, 3)
    for field in (result.response, result.impulse, result.delta):
        np.testing.assert_array_equal(field, 0)
    np.testing.assert_array_equal(result.qvel, [[[1, 1], [2, 2]]])
    np.testing.assert_array_equal(result.actuator_velocity, [[[0, 0], [-4, -4]]])
    np.testing.assert_array_equal(result.actuator_length, [[[3, 3], [-2, -4]]])


@pytest.mark.parametrize('dtype', [np.float64, np.float32])
def test_empty_rows(dtype):
    velocity = np.array([[1, 2], [3, 4]], dtype)
    result = tgs_transmission_limit(np.empty((2, 0), dtype), np.empty((2, 0, 2), dtype),
                                    velocity, 1, 0, 1, 1, 3, 2)
    np.testing.assert_array_equal(result.qvel, np.repeat(velocity[..., None], 3, axis=-1))
    assert result.delta.shape == (2, 0, 3, 2)


def _replay(length, moment, velocity, weights, lower, upper, timestep, substeps, iterations, cap):
    mass_inv = np.diag(weights)
    coupling = moment @ mass_inv @ moment.T
    duration = timestep / substeps
    rows = len(length)
    history = []
    for _ in range(substeps):
        predicted = length + duration * (moment @ velocity)
        total = np.zeros(rows)
        changes = np.zeros((rows, iterations))
        for sweep in range(iterations):
            for row in range(rows):
                slope = duration * coupling[row, row]
                if not slope:
                    continue
                offset = predicted[row] + duration * sum(coupling[row, other] * total[other]
                                                          for other in range(rows) if other != row)
                if offset < lower[row]:
                    value = min(cap[row], (lower[row] - offset) / slope)
                elif offset > upper[row]:
                    value = max(-cap[row], (upper[row] - offset) / slope)
                else:
                    value = 0.0
                changes[row, sweep] = value - total[row]
                total[row] = value
        velocity = velocity + mass_inv @ moment.T @ total
        speed = moment @ velocity
        length = length + duration * speed
        history.append((length, speed, velocity, total, changes))
    lengths, speeds, velocities, impulses, deltas = (np.stack(column, axis=1) for column in zip(*history, strict=True))
    return lengths, speeds, velocities, coupling.diagonal(), impulses, deltas


@pytest.mark.parametrize('dtype', [np.float64, np.float32])
@pytest.mark.parametrize('nenv,substeps,iterations', [(1, 1, 1), (7, 3, 4), (129, 4, 3)])
def test_two_steps(dtype, nenv, substeps, iterations):
    rng = np.random.default_rng(55)
    length = rng.uniform(-0.4, 0.4, (nenv, 3)).astype(dtype)
    velocity = rng.uniform(-1, 1, (nenv, 4)).astype(dtype)
    weights = rng.uniform(0.5, 1.5, velocity.shape).astype(dtype)
    weights[:, -1] = 0
    lower = rng.uniform(-0.5, -0.1, length.shape).astype(dtype)
    upper = rng.uniform(0.1, 0.5, length.shape).astype(dtype)
    cap = rng.uniform(0.1, 0.8, length.shape).astype(dtype)
    for step in range(2):
        moment = rng.uniform(-0.5, 0.5, (nenv, 3, 4)).astype(dtype)
        moment[:, :, :3] += (-1)**step * np.eye(3, dtype=dtype)
        arrays = (length, moment, velocity, weights, lower, upper, cap)
        original = [field.copy() for field in arrays]
        expected = [_replay(*(field[env].astype(np.float64) for field in arrays[:-1]),
                            1.0, substeps, iterations, cap[env].astype(np.float64)) for env in range(nenv)]
        result = tgs_transmission_limit(*arrays[:-1], 1.0, substeps, iterations, cap)
        for field, before in zip(arrays, original, strict=True):
            np.testing.assert_array_equal(field, before)
        for name, values in zip(result._fields, zip(*expected, strict=True), strict=True):
            actual = getattr(result, name)
            reference = np.stack(values)
            assert actual.dtype == dtype and actual.shape == reference.shape
            ratio = np.abs(actual - reference) / (16 * np.finfo(dtype).eps * (1 + np.abs(reference)))
            assert ratio.max() <= 1, (name, np.unravel_index(ratio.argmax(), ratio.shape))
        np.testing.assert_array_equal(result.qvel[:, -1], np.repeat(velocity[:, -1:], substeps, axis=1))
        length, velocity = result.actuator_length[..., -1], result.qvel[..., -1]


CASES = ('lower', 'upper', 'negative-arm', 'late-lower', 'late-upper', 'switch', 'capped-reversal',
         'disabled', 'unbounded', 'locked', 'release', 'no-response', 'prescribed', 'frame-1', 'frame-7', 'frame-129')


def _array(values):
    return np.asarray(values, np.float32)


def _inputs(case):
    if case.startswith('frame-'):
        nenv = int(case.split('-')[1])
        rng = np.random.default_rng(155)

        def sample(low, high, *shape):
            return rng.uniform(low, high, (nenv, *shape)).astype(np.float32)

        moment = sample(-.4, .4, 2, 3)
        moment += np.eye(2, 3, dtype=np.float32)
        weights = sample(.5, 1.5, 3)
        weights[:, -1] = 0
        return (sample(-.5, .5, 2), moment, sample(-1, 1, 3), weights, sample(-.5, -.1, 2), sample(.1, .5, 2),
                1., 3, 2, sample(.1, .8, 2))
    if case == 'release':
        return _array([[0, 0]]), _array([[[1], [1]]]), _array([[-1]]), 1, [0, 1], 3, 2, 2, 3, np.inf
    if case in ('no-response', 'prescribed'):
        arm = 0 if case == 'no-response' else 1
        return _array([[3, 0]]), _array([[[arm, 0], [0, -2]]]), _array([[1, 2]]), [1, 0], 0, 1, 1, 2, 2, np.inf
    length, arm, speed, low, high, cap, steps = {
        'lower': (1, 2, -2, 0, 2, np.inf, 1),
        'upper': (1, 2, 2, 0, 2, np.inf, 1),
        'negative-arm': (1, -2, 2, 0, 2, .125, 2),
        'late-lower': (0, 1, -1, -.75, .75, np.inf, 3),
        'late-upper': (0, 1, 1, -.75, .75, np.inf, 3),
        'switch': (-1, 1, 0, 0, 1, np.inf, 4),
        'capped-reversal': (-1, 1, -1, 0, 1, 1.5, 4),
        'disabled': (1, 2, -2, 0, 2, 0, 2),
        'unbounded': (2, -1, 3, -np.inf, np.inf, np.inf, 2),
        'locked': (0, 1, 3, .5, .5, np.inf, 2),
    }[case]
    return _array([[length]]), _array([[[arm]]]), _array([[speed]]), 1, low, high, steps * .5, steps, 2, cap


def _compare(actual, expected, exact):
    assert actual._fields == expected._fields
    for name, result, target in zip(expected._fields, actual, expected, strict=True):
        assert result.shape == target.shape and result.dtype == target.dtype == np.float32, name
        assert np.isfinite(result).all(), name
        error = np.abs(result.astype(np.float64) - target) / (16 * np.finfo(np.float32).eps * (1 + np.abs(target)))
        peak = error.max(initial=0.)
        assert peak <= 1, (name, np.unravel_index(error.argmax(), error.shape), peak)
        if exact:
            np.testing.assert_array_equal(result.view(np.uint32), target.view(np.uint32), err_msg=name)


def check_case(case, run):
    args = _inputs(case)
    snapshots = [np.copy(value) for value in args]
    expected = reference(*args)
    actual = run(*args)
    _compare(actual, expected, case in ('no-response', 'prescribed', 'disabled', 'unbounded'))
    for value, before in zip(args, snapshots, strict=True):
        np.testing.assert_array_equal(value, before)
    if case.startswith('frame-'):
        moment = -args[1][:, ::-1].copy()

        def advance(func, previous):
            return func(previous.actuator_length[..., -1], moment, previous.qvel[..., -1], *args[3:])

        second = advance(run, actual)
        _compare(second, advance(reference, expected), False)
        for trace in (actual, second):
            np.testing.assert_array_equal(trace.qvel[:, -1], np.repeat(args[2][:, -1:], args[7], axis=1))
    elif case == 'release':
        np.testing.assert_array_equal(actual.delta[0, :, 0], [[1, -1, 0], [1, 1, 0]])
        np.testing.assert_array_equal(actual.actuator_length[0], [[1, 2], [1, 2]])
    elif case == 'capped-reversal':
        np.testing.assert_array_equal(actual.impulse[0, 0], [1.5, 1, 0, -1])
    elif case == 'switch':
        np.testing.assert_array_equal(actual.impulse[0, 0], [2, 0, -2, 0])
    elif case.startswith('late-'):
        np.testing.assert_array_equal(np.abs(actual.actuator_length[0, 0]), [.5, .75, .75])


@pytest.mark.simulator
@pytest.mark.parametrize('case', CASES)
def test_simulated(case):
    from neuron_sim.solver.tgs.tgs_transmission_limit.kernel import tgs_transmission_limit as simulate

    check_case(case, simulate)


@pytest.mark.simulator
@pytest.mark.parametrize('nenv,rows,nv', [(7, 0, 2), (1, 2, 0), (0, 2, 1)])
def test_empty_axes(nenv, rows, nv):
    from neuron_sim.solver.tgs.tgs_transmission_limit.kernel import tgs_transmission_limit as simulate

    args = (np.zeros((nenv, rows), 'f'), np.zeros((nenv, rows, nv), 'f'), np.ones((nenv, nv), 'f'),
            1, 0, 1, 1., 2, 1)
    _compare(simulate(*args), reference(*args), True)


@pytest.fixture(scope='module')
def compiler():
    return compiled.fresh()


@pytest.mark.compiled
@pytest.mark.parametrize('case', CASES)
def test_compiled(case, compiler, tmp_path):
    launches = []

    def run(length, moment, velocity, weights, lower, upper, timestep, substeps, iterations, cap):
        from neuron_sim.solver.tgs.tgs_transmission_limit import kernel as limits

        nenv, rows = length.shape
        nv = velocity.shape[1]
        kernel = limits.build(nrow=rows, nv=nv, timestep=timestep, substeps=substeps, iterations=iterations)
        data = SimpleNamespace(nenv=nenv, actuator_length=length, actuator_moment=moment, qvel=velocity,
                               inv_mass=np.broadcast_to(weights, velocity.shape),
                               lower=np.broadcast_to(lower, length.shape), upper=np.broadcast_to(upper, length.shape),
                               max_impulse=np.broadcast_to(cap, length.shape))
        batches = []
        for args in kernel.batches(data):
            folder = tmp_path / str(len(launches))
            folder.mkdir()
            neff, outputs = compiler.compile_trn2(kernel.function, *args, artifacts_dir=str(folder),
                                                  simulate_compiled=True)
            assert Path(neff).stat().st_size > 0
            assert compiler.instruction_counts(folder)
            launches.append(neff)
            batches.append(outputs)
        assert len(batches) == (nenv + 127) // 128
        shapes = ((rows, substeps), (rows, substeps), (nv, substeps), (rows,),
                  (rows, substeps), (rows, substeps, iterations))
        fields = [np.concatenate(parts).reshape(-1, *shape)[:nenv]
                  for parts, shape in zip(zip(*batches, strict=True), shapes, strict=True)]
        return limits.TransmissionLimitTrace(*fields)

    check_case(case, run)
