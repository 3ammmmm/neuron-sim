"""Check the velocity sweep against scalar elimination in dense row space, then exercise the kernel's five ports through both NKI and compiled trn2 simulation."""

from types import SimpleNamespace

import numpy as np
import pytest

from neuron_sim.solver.pgs.pgs_joint_rows.reference import pgs_joint_rows
from neuron_sim.solver.pgs.pgs_joint_rows.reference import JointRows
from neuron_sim.solver.pgs.pgs_joint_rows.reference import pgs_joint_rows as reference
from tests.constraint.core.test_efc_jac import compile_program


@pytest.fixture(params=[np.float32, np.float64])
def dtype(request):
    return request.param


def _batch(dtype, nenv):
    rng = np.random.default_rng(381)
    velocity = rng.integers(-8, 9, (nenv, 3, 6)).astype(dtype) / 8
    jac = np.zeros((nenv, 4, 3, 6), dtype=dtype)
    jac[:, [0, 2], 0, 2] = 1
    jac[:, [0, 1], 1, 3] = 1
    jac[:, [1, 2], 0, 4] = 1
    jac[:, 3, 2, 1] = 1
    response = jac * np.array([0.5, 1.5, 0], dtype=dtype)[None, None, :, None]
    target = rng.integers(-16, 17, (nenv, 4)).astype(dtype) / 8
    seed = rng.integers(-8, 9, (nenv, 4)).astype(dtype) / 8
    lower = np.full_like(seed, -np.inf)
    upper = np.full_like(seed, np.inf)
    lower[:, 1] = upper[:, 2] = 0
    active = np.ones_like(seed, dtype=bool)
    valid = active.copy()
    active[1::5, 1] = False
    active[2::5] = False
    valid[3::5, :2] = False
    return velocity, jac, response, target, lower, upper, active, seed, valid


def _dense(velocity, jac, response, target, lower, upper, active, seed, valid, order, iterations):
    nrow = len(order)
    jac = jac.reshape(nrow, -1)
    response = response.reshape(nrow, -1)
    matrix = jac @ response.T
    rhs = target - jac @ velocity.ravel()
    live = active & (matrix.diagonal() > 0)
    history = np.zeros((iterations + 1, nrow))
    for row in range(nrow):
        if live[row] and valid[row] and np.isfinite(seed[row]):
            history[0, row] = min(upper[row], max(lower[row], seed[row]))
    for step in range(iterations):
        current = history[step + 1]
        current[:] = history[step]
        for row in order:
            if live[row]:
                other = sum(matrix[row, col] * current[col] for col in range(nrow) if col != row)
                root = (rhs[row] - other) / matrix[row, row]
                current[row] = min(upper[row], max(lower[row], root))
    final = history[-1]
    exit_vel = velocity + (final @ response).reshape(velocity.shape)
    residual = np.where(live, matrix @ final - rhs, 0)
    outputs = final, exit_vel, residual, history[1:], np.diff(history, axis=0)
    residual_scale = abs(jac) @ abs(exit_vel.ravel()) + abs(target)
    delta_scale = abs(history[1:]) + abs(history[:-1])
    return outputs, residual_scale, delta_scale


@pytest.mark.parametrize('nenv', [1, 7, 129])
@pytest.mark.parametrize('iterations', [0, 1, 5])
@pytest.mark.parametrize('order', [(0, 1, 2, 3), (2, 3, 1, 0)])
def test_dense_sweep(dtype, nenv, iterations, order, record_property):
    inputs = _batch(dtype, nenv)
    for array in inputs:
        array.flags.writeable = False
    reference = [array.astype(float) if array.dtype.kind == 'f' else array for array in inputs]
    expected, residual_scale, delta_scale = zip(
        *(_dense(*env, order, iterations) for env in zip(*reference, strict=True)), strict=True
    )
    result = pgs_joint_rows(*inputs, order, iterations)
    for name, actual, field in zip(result._fields, result, zip(*expected, strict=True), strict=True):
        assert actual.dtype == dtype
        reference_field = np.stack(field)
        if dtype == np.float64:
            np.testing.assert_array_equal(actual, reference_field)
            continue
        scale = abs(reference_field) + 1
        if name == 'residual':
            scale = max(1, iterations) * (np.stack(residual_scale) + 1)
        elif name == 'round_delta':
            scale = np.arange(1, iterations + 1)[None, :, None] * (np.stack(delta_scale) + 1)
        ratio = abs(actual - reference_field) / (16 * np.finfo(np.float32).eps * scale)
        worst = ratio.max(initial=0)
        record_property(name, float(worst))
        assert worst <= 1
    dead = ~inputs[6]
    dead[:, 3] = True
    np.testing.assert_array_equal(result.impulse[dead], 0)
    np.testing.assert_array_equal(result.residual[dead], 0)
    np.testing.assert_array_equal(result.round_delta.swapaxes(1, 2)[dead], 0)
    np.testing.assert_array_equal(result.round_impulse.swapaxes(1, 2)[dead], 0)
    np.testing.assert_array_equal(result.cvel[:, 2], inputs[0][:, 2])


def test_shared_velocity(dtype):
    inputs = _batch(dtype, 1)
    velocity, _, _, target, _, _, active, seed, _ = inputs
    velocity.fill(0)
    target[:] = [2, 4, 0, 0]
    active[:, 2:] = False
    seed.fill(0)
    result = pgs_joint_rows(*inputs, range(4), 1)
    np.testing.assert_array_equal(result.round_delta, [[[1, 1.25, 0, 0]]])
    np.testing.assert_array_equal(result.residual, [[1.875, 0, 0, 0]])


@pytest.mark.parametrize('row, sign', [(1, 1), (2, -1)])
def test_release_limit(dtype, row, sign):
    inputs = _batch(dtype, 1)
    velocity, _, _, target, _, _, active, seed, _ = inputs
    velocity.fill(0)
    active[:] = False
    active[:, [0, row]] = True
    target.fill(0)
    target[:, row] = -4 * sign
    seed.fill(0)
    seed[:, row] = sign
    result = pgs_joint_rows(*inputs, [1, 2, 0, 3], 1)
    assert result.round_delta[0, 0, row] == -sign
    np.testing.assert_array_equal(result.impulse, 0)
    np.testing.assert_array_equal(result.cvel, 0)
    assert result.residual[0, row] == 4 * sign


def test_warm_start_invalidation(dtype):
    inputs = _batch(dtype, 7)
    velocity, jac, response, target, _, _, active, seed, valid = inputs
    active[:] = True
    valid[:] = True
    seed[:] = [-2, 1, -3, 5]
    seed[0] = [np.nan, -1, 2, 5]
    seed[1] = [np.inf, np.nan, -np.inf, 5]
    valid[2] = False
    active[3] = False
    jac[3] = response[3] = target[3] = np.nan
    response[4] = 0
    result = pgs_joint_rows(*inputs, range(4), 0)
    np.testing.assert_array_equal(result.impulse[:5], 0)
    np.testing.assert_array_equal(result.cvel[:5], velocity[:5])
    np.testing.assert_array_equal(result.impulse[5:], [[-2, 1, -3, 0]] * 2)
    assert np.isfinite(result.residual).all()
    np.testing.assert_array_equal(result.residual[3:5], 0)


def test_reactivated_row_discards_stale_seed(dtype):
    inputs = _batch(dtype, 1)
    velocity, _, _, target, _, _, active, seed, valid = inputs
    velocity.fill(0)
    target[:] = [0, 4, 0, 0]
    active[:] = [False, True, False, False]
    seed.fill(0)
    first = pgs_joint_rows(*inputs, range(4), 1)
    seed[:] = first.impulse
    assert seed[0, 1] == 2
    active.fill(False)
    disabled = pgs_joint_rows(*inputs, range(4), 2)
    np.testing.assert_array_equal(disabled.cvel, 0)
    np.testing.assert_array_equal(disabled.impulse, 0)
    valid[:] = active
    active[:, 1] = True
    target[:, 1] = 1
    restarted = pgs_joint_rows(*inputs, range(4), 1)
    np.testing.assert_array_equal(restarted.round_delta, [[[0, 0.5, 0, 0]]])
    np.testing.assert_array_equal(restarted.impulse, [[0, 0.5, 0, 0]])


def test_empty_rows(dtype):
    velocity, *rows = _batch(dtype, 7)
    result = pgs_joint_rows(velocity, *(array[:, :0] for array in rows), [], 3)
    np.testing.assert_array_equal(result.cvel, velocity)
    assert result.round_delta.shape == result.round_impulse.shape == (7, 3, 0)
    assert result.impulse.shape == result.residual.shape == (7, 0)


@pytest.mark.parametrize('order, iterations', [([0, 0, 2, 3], 1), ([0, 1, 2], 1), (range(4), -1)])
def test_invalid_scan(order, iterations):
    with pytest.raises(ValueError):
        pgs_joint_rows(*_batch(np.float32, 1), order, iterations)


FORWARD = (0, 1, 2, 3)
PERMUTED = (2, 3, 1, 0)


@pytest.fixture(params=['level1', 'level2'])
def launch(request, tmp_path):
    from tests.support import kernel_contract_checks as _testing

    def run(kernel, args, frame, batch):
        if request.param == 'level1':
            with _testing.simulator_only(), np.errstate(invalid='ignore'):
                return kernel.simulate_batch(*args)
        folder = tmp_path / f'{frame}-{batch}'
        folder.mkdir()
        outputs, seconds, counts = compile_program(kernel, args, folder)
        assert counts
        return outputs

    return run


def _check(inputs, order, steps, result):
    expected = reference(*inputs, order, steps)
    velocity, jac, response, target, lower, upper, active, _, _ = inputs
    live = active & (np.einsum('erbi,erbi->er', jac, response) > 0)
    for name, actual, field in zip(JointRows._fields, result, expected, strict=True):
        assert actual.shape == field.shape and actual.dtype == field.dtype == np.float32
        assert np.isfinite(actual).all() and np.isfinite(field).all()
        values = field.astype(np.float64)
        scale = abs(values) + 1
        if name == 'residual':
            products = jac.astype(np.float64) * expected.cvel[:, None]
            terms = abs(products).sum(axis=(2, 3)) + abs(target)
            scale = max(1, steps) * (np.where(live, terms, 0.) + 1)
        elif name == 'round_delta' and steps:
            seed = reference(*inputs, order, 0).impulse
            previous = np.concatenate((seed[:, None], expected.round_impulse[:, :-1]), axis=1)
            scale = abs(previous.astype(np.float64)) + abs(expected.round_impulse.astype(np.float64)) + 1
            scale *= np.arange(1, steps + 1)[None, :, None]
        error = abs(actual - values)
        ratio = error / (16 * np.finfo(np.float32).eps * scale)
        assert ratio.max(initial=0) <= 1, name
        if name == 'cvel':
            untouched = ~np.any(live[..., None, None] & (response != 0), axis=1)
            np.testing.assert_array_equal(actual[untouched], velocity[untouched])
        else:
            by_row = actual.swapaxes(1, 2) if actual.ndim == 3 else actual
            np.testing.assert_array_equal(by_row[~live], 0.)
        if name in ('impulse', 'round_impulse'):
            bounds = (lower[:, None], upper[:, None]) if field.ndim == 3 else (lower, upper)
            endpoint = (field == bounds[0]) | (field == bounds[1])
            np.testing.assert_array_equal(actual[endpoint], field[endpoint])


def _run(kernel, inputs, order, steps, launch, frame=0):
    from neuron_sim.runtime import conv as _conv

    nenv, nbody, _ = inputs[0].shape
    rows = len(order)
    data = SimpleNamespace(nenv=nenv, **dict(zip(kernel.reads, inputs, strict=True)))
    assert kernel.writes == JointRows._fields
    assert 0 < kernel.sbuf_peak <= _conv.CAPACITY
    chunks = {name: [] for name in kernel.output_names}
    for batch, args in enumerate(kernel.batches(data)):
        outputs = launch(kernel, args, frame, batch)
        if not isinstance(outputs, tuple):
            outputs = (outputs,)
        for name, output in zip(kernel.output_names, outputs, strict=True):
            chunks[name].append(output)
    assert len(chunks['cvel']) == (nenv + 128 * kernel.G - 1) // (128 * kernel.G)
    fields = []
    for name, shape in zip(kernel.writes, [(rows,), (nbody, 6), (rows,), (steps, rows), (steps, rows)], strict=True):
        if name in chunks:
            fields.append(np.concatenate(chunks[name]).reshape(-1, *shape)[:nenv])
        else:
            assert 0 in shape
            fields.append(np.empty((nenv, *shape), np.float32))
    result = JointRows(*fields)
    _check(inputs, order, steps, result)
    return result


@pytest.mark.simulator
@pytest.mark.compiled
@pytest.mark.parametrize('nenv, group, order, steps', [
    (1, 1, FORWARD, 1), (1, 1, FORWARD, 5), (7, 1, PERMUTED, 1), (7, 2, FORWARD, 5),
    (129, 1, PERMUTED, 5), (129, 2, FORWARD, 1), (7, 1, PERMUTED, 0),
])
def test_mixed_scan(launch, nenv, group, order, steps):
    from neuron_sim.solver.pgs.pgs_joint_rows import kernel as pgs_joint_rows

    inputs = _batch(np.float32, nenv)
    velocity, jac, response, target, lower, upper, active, seed, valid = inputs
    if nenv == 1:
        velocity.fill(0)
        target[:] = [2, 4, 0, 0]
        active[:, 2:] = False
        seed.fill(0)
    else:
        active[0] = True
        seed[0] = [np.nan, np.inf, -np.inf, 5]
        jac[2] = response[2] = target[2] = np.nan
        response[4] = 0
        response[5, 0] *= -1
        lower[5, 1] = upper[5, 1] = .375
        seed[5, 2] = 3
        valid[6] = False
        if nenv > 7:
            response[7:] *= np.float32(.85)
            active[-1] = True
            target[-1] = [3, 5, -4, 1]
    kernel = pgs_joint_rows.build(G=group, nbody=3, order=order, iterations=steps)
    result = _run(kernel, inputs, order, steps, launch)
    if nenv == 1:
        np.testing.assert_array_equal(result.round_delta[0, 0], [1, 1.25, 0, 0])
        if steps > 1:
            np.testing.assert_array_equal(result.round_impulse[0, 1], [.0625, 1.953125, 0, 0])
            np.testing.assert_array_equal(result.round_delta[0, 1], [-.9375, .703125, 0, 0])
    elif not steps:
        np.testing.assert_array_equal(result.impulse[[0, 2, 4, 6]], 0.)
    elif nenv > 128:
        assert not np.array_equal(result.impulse[0], result.impulse[-1])


@pytest.mark.simulator
@pytest.mark.compiled
def test_reverse_shared_axis(launch):
    from neuron_sim.solver.pgs.pgs_joint_rows import kernel as pgs_joint_rows

    velocity = np.zeros((1, 1, 6), np.float32)
    jac = np.zeros((1, 2, 1, 6), np.float32)
    jac[0, 0, 0, [2, 3]] = 1
    jac[0, 1, 0, [3, 4]] = 1
    response = jac * np.array([0, 0, .5, 1.5, .5, 0], np.float32)
    target = np.array([[2, 4]], np.float32)
    active = np.ones_like(target, bool)
    inputs = (velocity, jac, response, target, np.array([[-np.inf, 0]], np.float32),
              np.full_like(target, np.inf), active, np.zeros_like(target), active)
    order = (1, 0)
    kernel = pgs_joint_rows.build(nbody=1, order=order, iterations=5)
    result = _run(kernel, inputs, order, 5, launch)
    np.testing.assert_array_equal(result.round_impulse[0, :2], [[-.5, 2], [-.78125, 2.375]])
    np.testing.assert_array_equal(result.round_delta[0, 1], [-.28125, .375])


@pytest.mark.simulator
@pytest.mark.compiled
def test_disable_restart_and_release(launch):
    from neuron_sim.solver.pgs.pgs_joint_rows import kernel as pgs_joint_rows

    inputs = _batch(np.float32, 3)
    velocity, _, _, target, _, _, active, seed, valid = inputs
    velocity.fill(0)
    active[:] = False
    active[0, 1] = active[1, 1] = active[2, 2] = True
    valid[:] = True
    seed.fill(0)
    seed[1, 1], seed[2, 2] = 1, -1
    target.fill(0)
    target[0, 1], target[1, 1], target[2, 2] = 4, -4, 4
    kernel = pgs_joint_rows.build(nbody=3, order=PERMUTED, iterations=1)
    first = _run(kernel, inputs, PERMUTED, 1, launch)
    np.testing.assert_array_equal(first.round_delta[:, 0], [[0, 2, 0, 0], [0, -1, 0, 0], [0, 0, 1, 0]])
    seed[:] = first.impulse
    active.fill(False)
    disabled = _run(kernel, inputs, PERMUTED, 1, launch, 1)
    np.testing.assert_array_equal(disabled.cvel, 0.)
    valid[:] = active
    active[:, 1] = True
    target[:, 1] = 1
    restarted = _run(kernel, inputs, PERMUTED, 1, launch, 2)
    np.testing.assert_array_equal(restarted.round_delta[:, 0, 1], .5)


@pytest.mark.simulator
@pytest.mark.compiled
def test_kernel_empty_rows(launch):
    from neuron_sim.solver.pgs.pgs_joint_rows import kernel as pgs_joint_rows

    velocity, *rows = _batch(np.float32, 7)
    inputs = (velocity, *(array[:, :0] for array in rows))
    kernel = pgs_joint_rows.build(nbody=3, order=(), iterations=5)
    _run(kernel, inputs, (), 5, launch)
