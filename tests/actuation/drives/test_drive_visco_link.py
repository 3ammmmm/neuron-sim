"""Float32 history feedback through NKI and the compiled trn2 program.

Closed-form relaxation and independent scalar work balances.
"""

import math
from decimal import Decimal, localcontext
from pathlib import Path

import numpy as np
import pytest

from neuron_sim.actuation.drives.drive_visco_link import reference as numpy_ref
from neuron_sim.actuation.drives.drive_visco_link.reference import step
from tests.support import compiled


@pytest.fixture(params=[pytest.param('nki', marks=pytest.mark.simulator),
                        pytest.param('trn2', marks=pytest.mark.compiled)])
def execute(request, tmp_path):
    from tests.support import kernel_contract_checks as _testing
    from neuron_sim.actuation.drives.drive_visco_link import kernel as drive_visco_link

    if request.param == 'nki':
        def simulate(*args, **kwargs):
            with _testing.simulator_only():
                return drive_visco_link.step(*args, **kwargs)

        return simulate

    compiler = compiled.fresh()

    def launch(kernel, *args):
        folder = tmp_path / f'batch{len(list(tmp_path.iterdir()))}'
        folder.mkdir()
        neff, outputs = compiler.compile_trn2(kernel.function, *args, artifacts_dir=str(folder), simulate_compiled=True)
        assert Path(neff).stat().st_size > 0
        return outputs

    return lambda *args, **kwargs: drive_visco_link.step(*args, **kwargs, launch=launch)


def _check(actual, expected):
    assert actual._fields == expected._fields
    for name, got, want in zip(expected._fields, actual, expected, strict=True):
        assert got.shape == want.shape and got.dtype == want.dtype == np.float32
        np.testing.assert_array_equal(np.isfinite(got), np.isfinite(want))
        finite = np.isfinite(want)
        np.testing.assert_array_equal(got[~finite], want[~finite])
        reference = want.astype(np.float64)
        error = np.abs(got - reference)
        bound = 16 * np.finfo(np.float32).eps * (1 + np.abs(reference))
        assert (error[finite] <= bound[finite]).all(), (name, (error / bound).max())
    np.testing.assert_array_equal(actual.drive_force, -actual.load_force, strict=True)
    assert (actual.stored_energy >= 0).all() and (actual.dissipated_energy >= 0).all()


@pytest.mark.simulator
@pytest.mark.compiled
@pytest.mark.parametrize('nenv', [1, 7, 129])
def test_cycle(execute, nenv):
    rng = np.random.default_rng(140 + nenv)
    motion = rng.uniform(-.4, .4, (4, nenv, 2)).astype(np.float32)
    speed = rng.uniform(.2, 1., (nenv, 2)).astype(np.float32)
    branch = np.array([[1., 2., 3., 4.], [.75, 0., 3., 2.]], np.float32)
    times = np.array([[.01, .0625, .4, 2.], [.125, np.nan, 1., .25]], np.float32)
    history = rng.uniform(-.5, .5, (nenv, 2, 4)).astype(np.float32)
    reference = history.copy()
    for index, direction in enumerate((1, 1, 0, -1)):
        motion[2] = motion[3] + direction * speed
        enabled = np.ones(history.shape, bool)
        if index in (1, 2):
            enabled[::-3, 0, 1::2] = False
            enabled[-1, 1] = False
        reset = np.zeros(nenv, bool)
        if index == 2:
            reset[::5] = True
        branch[0, 2] += .125
        times[1, 3] *= 1.25
        args = (*motion, [2., 0.], branch, times, .0625)
        before = history.copy()
        actual = execute(*args, history, enabled=enabled, reset=reset)
        expected = numpy_ref.step(*args, reference, enabled=enabled, reset=reset)
        _check(actual, expected)
        np.testing.assert_array_equal(history, before)
        frozen = ~enabled | (branch == 0)
        start = np.where(reset[:, None, None], (motion[0] - motion[1])[..., None], before)
        np.testing.assert_array_equal(actual.branch_strain[frozen], start[frozen], strict=True)
        history, reference = actual.branch_strain, expected.branch_strain
        motion[:2] += .0625 * motion[2:]


@pytest.mark.simulator
@pytest.mark.compiled
@pytest.mark.parametrize('case', ['preload', 'instant', 'opposed', 'slow', 'disabled', 'empty'])
def test_limits(execute, case):
    drive = np.array([[3.], [-1.]], np.float32)
    zero = np.zeros_like(drive)
    history = np.array([[[2., -1.]], [[-.5, .75]]], np.float32)
    model = (1., [[1., 2.]], [1., 2.], 1.)
    enabled, reset = True, False
    if case == 'preload':
        history = None
        enabled = [False, True]
    elif case == 'instant':
        model = (*model[:3], 0.)
        reset = [True, False]
    elif case == 'opposed':
        drive = zero
    elif case == 'slow':
        model = (0., [[2.]], 4096., 1.)
        history = zero[..., None]
    elif case == 'disabled':
        model = (1., [[1., 2.]], [np.nan, -1.], .1)
        enabled, reset = False, [False, True]
        history[0, 0, 1] = np.nan
    elif case == 'empty':
        model = (1., np.empty((1, 0)), 1., .25)
        history = None
    args = (drive, zero, zero, drive, *model, history)
    expected = numpy_ref.step(*args, enabled=enabled, reset=reset)
    actual = execute(*args, enabled=enabled, reset=reset)
    _check(actual, expected)
    if case in ('instant', 'disabled'):
        np.testing.assert_array_equal(actual.branch_strain, expected.branch_strain, strict=True)
        np.testing.assert_array_equal(actual.dissipated_energy, 0.)


def _reference_check(actual, expected, dtype):
    assert actual.dtype == dtype and actual.shape == expected.shape
    bound = 16 * np.finfo(dtype).eps * (1 + np.abs(expected))
    ratio = np.max(np.abs(actual.astype(float) - expected) / bound)
    assert ratio <= 1


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('elapsed', [0., 0.125, 1., 1000.])
def test_constant_strain(dtype, elapsed):
    position = np.array([[1.5, -0.5]], dtype=dtype)
    zero = np.zeros_like(position)
    stiffness = np.array([[2, 1, 3], [1, 4, 2]], dtype=dtype)
    times = np.array([0.0625, 0.5, 8], dtype=dtype)
    result = step(position, zero, zero, zero, 2, stiffness, times, elapsed)
    stretch = position.astype(float)
    decay = np.exp(-elapsed / times.astype(float))
    expected = stretch[..., None] * decay
    force = stretch * (2 + stiffness @ decay)
    stored = 0.5 * stretch**2 * (2 + stiffness @ decay**2)
    lost = 0.5 * stretch**2 * (stiffness @ (1 - decay**2))
    for actual, reference in zip(result, (expected, -force, force, stored, lost), strict=True):
        _reference_check(actual, reference, dtype)


def _scalar_step(endpoints, model, history, enabled, dt):
    drive, load, motor_speed, load_speed = endpoints.astype(float)
    spring, stiffness, times = (field.astype(float) for field in model)
    state = history.astype(float)
    force, energy, loss = np.zeros((3, *drive.shape))
    for env, axis in np.ndindex(drive.shape):
        speed = motor_speed[env, axis] - load_speed[env, axis]
        final = drive[env, axis] - load[env, axis] + speed * dt
        loads = [spring[axis] * final]
        stored = [spring[axis] * final**2 / 2]
        heat = []
        for index, modulus in enumerate(stiffness[axis]):
            if not enabled[env, axis, index] or modulus == 0:
                continue
            time = times[axis, index]
            start = state[env, axis, index]
            steady = speed * time
            end = steady + (start - steady) * math.exp(-dt / time)
            state[env, axis, index] = end
            loads.append(modulus * end)
            stored.append(modulus * end**2 / 2)
            work = modulus * speed * time * (speed * dt + start - end)
            heat.append(work + modulus * (start**2 - end**2) / 2)
        force[env, axis] = math.fsum(loads)
        energy[env, axis] = math.fsum(stored)
        loss[env, axis] = math.fsum(heat)
    return state, -force, force, energy, loss


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('nenv', [1, 7, 129])
def test_load_hold_unload(dtype, nenv):
    rng = np.random.default_rng(4040)
    model = (np.array([0, 2, 0.5], dtype=dtype),
             np.array([[2, 1, 3, 4], [0, 2, 1, 3], [1, 2, 3, 0]], dtype=dtype),
             np.array([[.01, .1, .5, 2], [0, .25, .125, 1], [1, .25, .04, 0]], dtype=dtype))
    endpoints = np.zeros((4, nenv, 3), dtype=dtype)
    endpoints[:2] = rng.uniform(-.25, .25, endpoints[:2].shape)
    speed = rng.uniform(.125, .75, (nenv, 3)).astype(dtype)
    common = rng.uniform(-.25, .25, (nenv, 3)).astype(dtype)
    history = rng.uniform(-.25, .25, (nenv, 3, 4)).astype(dtype)
    dt = 0.0625
    for direction in [1]*4 + [0]*5 + [-1]*4:
        endpoints[2] = common + direction * speed
        endpoints[3] = common
        enabled = rng.random(history.shape) > .15
        expected = _scalar_step(endpoints, model, history, enabled, dt)
        result = step(*endpoints, *model, dt, history, enabled=enabled)
        for actual, reference in zip(result, expected, strict=True):
            _reference_check(actual, reference, dtype)
        frozen = ~enabled | (model[1] == 0)
        np.testing.assert_array_equal(result.branch_strain[frozen], history[frozen], strict=True)
        np.testing.assert_array_equal(result.drive_force, -result.load_force, strict=True)
        assert np.all(result.dissipated_energy >= 0)
        history = result.branch_strain
        endpoints[:2] += dt * endpoints[2:]


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_opposed_history(dtype):
    zero = np.zeros((1, 1), dtype=dtype)
    history = np.array([[[2, -1]]], dtype=dtype)
    result = step(zero, zero, zero, zero, 0, [[1, 2]], [1, 2], 1, history)
    _reference_check(result.load_force, np.array([[2 * (math.exp(-1) - math.exp(-.5))]]), dtype)
    _reference_check(result.stored_energy, np.array([[2 * math.exp(-2) + math.exp(-1)]]), dtype)
    np.testing.assert_array_equal(history, [[[2, -1]]])


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_reset_freeze_resume(dtype):
    drive = np.array([[2], [-1]], dtype=dtype)
    zero = np.zeros_like(drive)
    history = np.array([[[5, 6, 7]], [[1, 2, 3]]], dtype=dtype)
    model = (1, [[2, 3, 0]], [1, 2, 0])
    paused = step(drive, zero, zero, zero, *model, 1, history, enabled=False, reset=[True, False])
    np.testing.assert_array_equal(paused.branch_strain, [[[2, 2, 2]], [[1, 2, 3]]])
    np.testing.assert_array_equal(paused.load_force, drive, strict=True)
    np.testing.assert_array_equal(paused.stored_energy, [[2], [.5]])
    np.testing.assert_array_equal(paused.dissipated_energy, 0)
    resumed = step(drive, zero, zero, zero, *model, 0, paused.branch_strain)
    np.testing.assert_array_equal(resumed.branch_strain, paused.branch_strain, strict=True)
    np.testing.assert_array_equal(resumed.load_force, [[12], [7]])
    np.testing.assert_array_equal(resumed.stored_energy, [[12], [7.5]])
    np.testing.assert_array_equal(resumed.dissipated_energy, 0)
    fresh = step(drive, zero, zero, zero, *model, 1, history, reset=[False, True])
    _reference_check(fresh.branch_strain, np.array([[[5/math.e, 6/math.sqrt(math.e), 7]],
                                                    [[-1/math.e, -1/math.sqrt(math.e), -1]]]), dtype)


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_slow_branch_from_relaxed_state(dtype):
    drive = np.array([[3]], dtype=dtype)
    zero = np.zeros_like(drive)
    result = step(drive, zero, zero, drive, 0, [[2]], 4096, 1, zero[..., None])
    with localcontext() as context:
        context.prec = 40
        time = Decimal(4096)
        strain = -3 * time * (1 - (-1 / time).exp())
        work = -6 * time * (-3 - strain)
        heat = work - strain**2
    _reference_check(result.load_force, np.array([[2 * float(strain)]]), dtype)
    _reference_check(result.dissipated_energy, np.array([[float(heat)]]), dtype)


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_no_branches(dtype):
    drive = np.array([[1, -2]], dtype=dtype)
    zero = np.zeros_like(drive)
    result = step(drive, zero, zero, drive, [2, 0], np.empty((2, 0)), [], .5)
    assert result.branch_strain.shape == (1, 2, 0)
    np.testing.assert_array_equal(result.load_force, [[1, 0]])
    np.testing.assert_array_equal(result.stored_energy, [[.25, 0]])
    np.testing.assert_array_equal(result.dissipated_energy, 0)


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('model', [(-1, [[1]], 1, 1), (0, [[-1]], 1, 1), (0, [[1]], 0, 1), (0, [[1]], 1, -1)])
def test_invalid_material_or_time(dtype, model):
    zero = np.zeros((1, 1), dtype=dtype)
    with pytest.raises(ValueError):
        step(zero, zero, zero, zero, *model)
