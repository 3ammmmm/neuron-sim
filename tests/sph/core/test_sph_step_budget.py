"""Run the same stability plans through NKI and trn2 BIR simulation."""

import math
from pathlib import Path

import numpy as np
import pytest

from neuron_sim.sph.core.sph_step_budget.reference import sph_step_budget
from neuron_sim.sph.core.sph_step_budget.reference import sph_step_budget as numpy_ref
from tests.support import compiled


@pytest.fixture(params=[np.float32, np.float64])
def dtype(request):
    return request.param


def _enumerate(fields, valid, dt, budget):
    acoustic, force, viscous = (np.full(valid.shape, np.inf) for _ in range(3))
    limits = np.full(len(valid), np.inf)
    counts = np.zeros(len(valid), dtype=np.int64)
    durations = np.zeros(len(valid))
    active = np.zeros(len(valid), dtype=bool)
    for env, row in enumerate(valid):
        for particle, enabled in enumerate(row):
            if not enabled:
                continue
            active[env] = True
            index = env, particle
            length, sound, speed, accel, viscosity = (float(field[index]) for field in fields)
            if sound or speed:
                acoustic[index] = length / (4 * (sound + speed))
            if accel:
                force[index] = math.sqrt(length / accel) / 4
            if viscosity:
                viscous[index] = length * length / (8 * viscosity)
            limits[env] = min(limits[env], acoustic[index], force[index], viscous[index])
        if active[env] and dt[env] > 0:
            steps = 1
            while steps * limits[env] < float(dt[env]):
                steps += 1
            counts[env] = steps
            durations[env] = float(dt[env]) / steps
    return dict(acoustic_dt=acoustic, acceleration_dt=force, viscous_dt=viscous,
                dt_limit=limits, substeps=counts, substep_dt=durations,
                has_particles=active, over_budget=counts > budget)


def _check(fields, valid, dt, budget):
    reference = _enumerate(fields, valid, dt, budget)
    with np.errstate(all='raise'):
        result = sph_step_budget(*fields, valid, dt, budget)
    dtype = fields[0].dtype
    assert result.keys() == reference.keys()
    for name, expected in reference.items():
        actual = result[name]
        if expected.dtype.kind != 'f' or dtype == np.float64:
            np.testing.assert_array_equal(actual, expected, strict=True)
            continue
        assert actual.dtype == dtype
        finite = np.isfinite(expected)
        np.testing.assert_array_equal(np.isposinf(actual), ~finite)
        error = np.abs(actual[finite].astype(float) - expected[finite])
        bound = 16 * np.finfo(np.float32).eps * (1 + np.abs(expected[finite]))
        ratio = np.max(error / bound, initial=0)
        assert ratio <= 1
    assert np.all(result['substep_dt'] <= result['dt_limit'])
    return result


@pytest.mark.parametrize(('sound', 'speed', 'accel', 'viscosity', 'limit'), [
    (3, 5, 4, 1, 1 / 32),
    (0, 2, 64, 1, 1 / 32),
    (1, 1, 4, 8, 1 / 64),
    (2, 2, 16, 2, 1 / 16),
    (0, 0, 0, 0, np.inf),
], ids=['acoustic', 'acceleration', 'viscous', 'tie', 'rest'])
def test_limits(dtype, sound, speed, accel, viscosity, limit):
    fields = np.array([1, sound, speed, accel, viscosity], dtype=dtype)[:, None, None]
    result = _check(fields, np.array([[True]]), np.array([0.375], dtype=dtype), 6)
    np.testing.assert_array_equal(result['dt_limit'], [limit])


@pytest.mark.parametrize('budget', [0, 2, 3, 5])
def test_last_substep(dtype, budget):
    result = sph_step_budget(np.ones((1, 2), dtype), 1, 0, 0, 0, [[True, True]], 0.5625, budget)
    np.testing.assert_array_equal(result['substeps'], [3])
    np.testing.assert_array_equal(result['over_budget'], [budget < 3])
    elapsed = sum(float(result['substep_dt'][0]) for _ in range(result['substeps'][0]))
    assert elapsed == 0.5625


def test_rounded_integer_quotient(dtype):
    limit = dtype(0.81 if dtype == np.float32 else 0.11)
    dt = dtype(4.05 if dtype == np.float32 else 0.55)
    assert dt / limit == 5 and dt / dtype(5) > limit
    result = sph_step_budget(np.array([[4 * limit]], dtype), 1, 0, 0, 0, [[True]], dt, 5)
    np.testing.assert_array_equal(result['substeps'], [6])
    np.testing.assert_array_equal(result['substep_dt'], [dt / dtype(6)])
    np.testing.assert_array_equal(result['over_budget'], [True])


def test_inactive_and_zero_time(dtype):
    valid = np.array([[True, False], [False, False], [True, False], [True, False]])
    fields = np.zeros((5, 4, 2), dtype=dtype)
    fields[0] = 1
    fields[1, 2:, 0] = 8
    fields[:, ~valid] = np.nan
    fields[:, 3, 1] = [0.001, 1e4, 1e4, 1e4, 1e4]
    result = _check(fields, valid, np.array([1, 1, 0, 0.125], dtype), 3)
    np.testing.assert_array_equal(result['substeps'], [1, 0, 0, 4])
    np.testing.assert_array_equal(result['has_particles'], [True, False, True, True])


def test_reference_no_slots(dtype):
    _check(np.empty((5, 7, 0), dtype), np.empty((7, 0), bool), np.ones(7, dtype), 1)


@pytest.mark.parametrize('nenv', [1, 7, 129])
def test_batch_permutation(dtype, nenv):
    rng = np.random.default_rng(7823)
    fields = rng.uniform(0.25, 2, (5, nenv, 11)).astype(dtype)
    fields[3] *= 16
    fields[4] *= 0.5
    valid = rng.random((nenv, 11)) > 0.3
    valid[3::9] = False
    dt = rng.uniform(0.01, 0.8, nenv).astype(dtype)
    original = _check(fields, valid, dt, 12)
    env = rng.permutation(nenv)
    particle = rng.permutation(11)
    shuffled = _check(fields[:, env][:, :, particle], valid[env][:, particle], dt[env], 12)
    for name, values in original.items():
        expected = values[env] if values.ndim == 1 else values[env][:, particle]
        np.testing.assert_array_equal(shuffled[name], expected, strict=True)


@pytest.mark.parametrize(('index', 'value'), [(0, 0), (1, -1), (2, np.nan), (3, np.inf), (4, -1)])
def test_bad_active_input(dtype, index, value):
    fields = np.ones((5, 1, 1), dtype)
    fields[index] = value
    with pytest.raises(ValueError):
        sph_step_budget(*fields, [[True]], 1, 2)


def _compare(actual, expected, level):
    assert actual.keys() == expected.keys()
    for name, reference in expected.items():
        values = actual[name]
        assert values.shape == reference.shape and values.dtype == reference.dtype
        if reference.dtype != np.float32:
            np.testing.assert_array_equal(values, reference, err_msg=name)
            continue
        finite = np.isfinite(reference)
        np.testing.assert_array_equal(values[~finite], reference[~finite], err_msg=name)
        np.testing.assert_array_equal(values[reference == 0], 0, err_msg=name)
        target = reference[finite].astype(np.float64)
        ratio = np.abs(values[finite] - target) / ((np.abs(target) + 1) * 16 * np.finfo(np.float32).eps)
        worst = ratio.max(initial=0.)
        assert worst <= 1, name


def _compiled(args, tmp_path):
    from neuron_sim.sph.core.sph_step_budget import kernel

    compiler = compiled.namespace()
    nenv, particles = args[0].shape
    leaf = kernel.build(particles)
    data = kernel._inputs(*args)
    chunks = {name: [] for name in leaf.writes}
    for batch, inputs in enumerate(leaf.batches(data)):
        folder = tmp_path / str(batch)
        folder.mkdir()
        neff, outputs = compiler["compile_trn2"](leaf.function, *inputs, artifacts_dir=str(folder),
                                                 simulate_compiled=True)
        assert Path(neff).stat().st_size > 0
        log = (folder / "log-neuron-cc.txt").read_text()
        assert "--target trn2" in log and "--lnc 1" in log and "bir_sim finished" in log
        for name, output in zip(leaf.writes, outputs, strict=True):
            if name in ("acoustic_dt", "acceleration_dt", "viscous_dt"):
                assert output.shape == (128, 1, 1, max(1, particles))
                output = output[:, 0, 0, :particles]
            else:
                assert output.shape == (128, 1, 1, 1)
                output = output[:, 0, 0, 0]
            if name in ("has_particles", "over_budget", "substeps"):
                assert output.dtype == np.int32
                if name != "substeps":
                    assert np.all((output == 0) | (output == 1))
                output = output.astype(np.int64 if name == "substeps" else bool)
            chunks[name].append(output)
    assert len(chunks["dt_limit"]) == (nenv + 127) // 128
    return {name: np.concatenate(parts)[:nenv] for name, parts in chunks.items()}


@pytest.fixture(params=[pytest.param("nki", marks=pytest.mark.simulator),
                        pytest.param("trn2", marks=pytest.mark.compiled)])
def check(request, tmp_path):
    from neuron_sim.sph.core.sph_step_budget import kernel
    from tests.support.kernel_contract_checks import simulator_only

    def run(*args):
        expected = numpy_ref(*args)
        if request.param == "nki":
            with simulator_only():
                actual = kernel.sph_step_budget(*args)
        else:
            actual = _compiled(args, tmp_path)
        _compare(actual, expected, request.param)
        return actual

    return run


@pytest.mark.parametrize("sound,speed,acceleration,viscosity,limit", [
    (3, 1, 1, .125, .0625),
    (1, 0, 64, .5, .03125),
    (0, 1, 4, 8, .015625),
    (1, 1, 4, 1, .125),
], ids=["acoustic", "acceleration", "viscous", "tie"])
def test_dominant(check, sound, speed, acceleration, viscosity, limit):
    result = check(np.ones((1, 1), np.float32), sound, speed, acceleration, viscosity, [[True]], .375, 3)
    assert result["substeps"][0] == .375 / limit


def test_disabled_pollution(check):
    valid = np.array([[True, False, False], [False] * 3, [True, False, True], [True, False, False]])
    fields = np.zeros((5, 4, 3), np.float32)
    fields[0] = 1
    fields[1, 2:, 0] = 8
    fields[:, ~valid] = np.nan
    fields[:, 3, 1] = [.001, 1e4, 1e4, 1e4, 1e4]
    result = check(*fields, valid, [1, 1, 0, .125], 3)
    np.testing.assert_array_equal(result["substeps"], [1, 0, 0, 4])
    np.testing.assert_array_equal(result["over_budget"], [False, False, False, True])


def test_no_slots(check):
    check(np.empty((7, 0), np.float32), 1, 2, 3, 4, np.empty((7, 0), bool), 1, 0)


def test_rounding_and_budget(check):
    result = check(np.array([[3.24], [1], [1]], np.float32), 1, 0, 0, 0, np.ones((3, 1), bool),
                   [4.05, 1.25, 1.3125], 5)
    np.testing.assert_array_equal(result["substeps"], [6, 5, 6])
    np.testing.assert_array_equal(result["over_budget"], [True, False, True])


@pytest.mark.parametrize("shuffle", [False, True])
def test_permutation_and_tail(check, shuffle):
    rng = np.random.default_rng(7823)
    fields = rng.uniform(.25, 2, (5, 129, 11)).astype(np.float32)
    fields[3] *= 16
    fields[4] *= .5
    valid = rng.random((129, 11)) > .3
    valid[3::9] = False
    dt = rng.uniform(.01, .8, 129).astype(np.float32)
    if shuffle:
        env = rng.permutation(129)
        particle = rng.permutation(11)
        fields, valid, dt = fields[:, env][:, :, particle], valid[env][:, particle], dt[env]
    check(*fields, valid, dt, 12)
