"""Independent end-state and constraint multiplier equations for implicit PD, then level one and shared float32
projection cases, and level two: the actual physical trn2 compiler-simulation outputs."""

import json
from itertools import count
from pathlib import Path

import numpy as np
import pytest

from neuron_sim.actuation.pd.pd_constraint_projection import reference as pd_constraint_projection
from neuron_sim.actuation.pd.pd_constraint_projection import reference as numpy_ref
from tests.support.fixtures import _TEST_ASSETS

FLOAT64 = json.loads((_TEST_ASSETS / "tolerances.json").read_text())["measured"]["float64_floor"]


def _inputs(dtype, rows, nenv=1):
    def batch(values):
        return np.repeat(np.array(values, dtype=dtype)[None], nenv, axis=0)

    return dict(
        mass_response=batch([[2, 0.5, -0.25], [0.5, 1, 0.125], [-0.25, 0.125, 1.5]]),
        efc_J=batch(rows).reshape(nenv, -1, 3), qpos_error=batch([0.5, -1, 0.25]),
        qvel_error=batch([1, 0.25, -0.75]), qvel=batch([-0.5, 1, 0.5]),
        kp=batch([5, 3, 8]), kd=batch([1, 2, 0.5]), timestep=batch(0.125),
    )


def _reference(mass_response, efc_J, qpos_error, qvel_error, qvel, kp, kd, timestep):
    """Unknowns: position advance, final velocity, drive and row force."""
    nv = qvel.size
    nrow = len(efc_J)
    identity = np.eye(nv)
    zero = np.zeros_like(identity)
    empty = np.zeros((nv, nrow))
    system = np.block([
        [identity, -timestep * identity, zero, empty],
        [zero, identity, -timestep * mass_response, -timestep * mass_response @ efc_J.T],
        [np.diag(kp), np.diag(kd), identity, empty],
        [empty.T, efc_J, empty.T, np.zeros((nrow, nrow))],
    ])
    rhs = np.concatenate([np.zeros(nv), qvel, kp * qpos_error + kd * (qvel_error + qvel), efc_J @ qvel])
    if nrow and np.linalg.matrix_rank(efc_J) < nrow:
        solution = np.linalg.lstsq(system, rhs, rcond=None)[0]
    else:
        solution = np.linalg.solve(system, rhs)
    _, end_vel, drive, multipliers = np.split(solution, [nv, 2 * nv, 3 * nv])
    delta = end_vel - qvel
    return delta, drive, efc_J.T @ multipliers, efc_J @ delta


def _check(inputs):
    original = {key: value.copy() for key, value in inputs.items()}
    result = pd_constraint_projection.step(**inputs)
    for key in inputs:
        np.testing.assert_array_equal(inputs[key], original[key])
    dtype = inputs["mass_response"].dtype
    rows = [_reference(**{key: value[index].astype(np.float64) for key, value in inputs.items()})
            for index in range(len(inputs["mass_response"]))]
    expected = [np.stack(field) for field in zip(*rows, strict=True)]
    for name, actual, reference in zip(("delta", "drive", "reaction", "residual"), result, expected, strict=True):
        assert actual.shape == reference.shape and actual.dtype == dtype
        scale = np.abs(reference) + 1
        if name == "residual":
            scale = (np.abs(inputs["efc_J"].astype(float)) @ np.abs(expected[0][..., None]))[..., 0] + 1
        limit = 16 * np.finfo(np.float32).eps if dtype == np.float32 else FLOAT64
        ratio = np.max(np.abs(actual - reference) / (limit * scale), initial=0.)
        assert ratio <= 1, (name, ratio)
    delta, _, _, residual = result
    np.testing.assert_array_equal(residual, (inputs["efc_J"] @ delta[..., None])[..., 0])
    return result


@pytest.mark.parametrize("dtype", [np.float64, np.float32])
@pytest.mark.parametrize("rows", [
    [[1, 0, 0]], [[1, -2, 1]], [[1, 1, 0], [0, 1, -2]],
    [[1, 1, 0], [0, 1, -2], [1, 2, -2]], [[0, 0, 0], [1, -2, 1], [-2, 4, -2], [1, -2, 1]],
])
def test_free_direction(dtype, rows):
    delta, _, reaction, _ = _check(_inputs(dtype, rows))
    assert np.any(delta) and np.any(reaction)


@pytest.mark.parametrize("dtype", [np.float64, np.float32])
def test_coupled_axis_projection(dtype):
    inputs = _inputs(dtype, [[1, 0, 0]])
    inputs["kp"].fill(0)
    inputs["kd"][:] = [0, 1, 0]
    delta, drive, reaction, _ = _check(inputs)
    assert drive[0, 1] > 0 and reaction[0, 0] < 0
    assert delta[0, 1] > 0 and delta[0, 2] > 0


@pytest.mark.parametrize("dtype", [np.float64, np.float32])
@pytest.mark.parametrize("rows", [[], [[0, 0, 0]]])
def test_unconstrained(dtype, rows):
    delta, _, reaction, residual = _check(_inputs(dtype, rows))
    assert np.any(delta)
    np.testing.assert_array_equal(reaction, 0)
    np.testing.assert_array_equal(residual, 0)


@pytest.mark.parametrize("dtype", [np.float64, np.float32])
def test_locked(dtype):
    inputs = _inputs(dtype, [[1, 2, 0], [0, 1, 1], [1, 0, -1], [0, 2, 2]])
    delta, drive, reaction, residual = _check(inputs)
    np.testing.assert_array_equal(delta, 0)
    np.testing.assert_array_equal(residual, 0)
    assert np.all(drive != 0)
    np.testing.assert_array_equal(reaction, -drive)


@pytest.mark.parametrize("dtype", [np.float64, np.float32])
@pytest.mark.parametrize("kp,kd", [(0, 0), (0, 4), (6, 0)])
def test_gain_limits(dtype, kp, kd):
    inputs = _inputs(dtype, [[1, -1, 0]])
    inputs["kp"].fill(kp)
    inputs["kd"].fill(kd)
    inputs["qvel"].fill(0)
    result = _check(inputs)
    if not kp and not kd:
        for field in result:
            np.testing.assert_array_equal(field, 0)


@pytest.mark.parametrize("dtype", [np.float64, np.float32])
def test_two_steps(dtype):
    inputs = _inputs(dtype, [[1, 1, -1]])
    delta, *_ = _check(inputs)
    inputs["qvel"] += delta
    inputs["qvel_error"] -= delta
    inputs["qpos_error"] -= inputs["timestep"][:, None] * inputs["qvel"]
    next_delta, *_ = _check(inputs)
    assert np.any(next_delta != delta)


@pytest.mark.parametrize("dtype", [np.float64, np.float32])
def test_mixed_batch(dtype):
    inputs = _inputs(dtype, np.eye(3), 129)
    rng = np.random.default_rng(56)
    inputs["efc_J"][1::4] = 0
    inputs["efc_J"][2::4] = [[1, 2, 1], [2, 4, 2], [0, 0, 0]]
    inputs["efc_J"][3::4] = [[1, 0, 1], [1, 1, 0], [2, 1, 1]]
    inputs["mass_response"] *= rng.uniform(0.5, 2, (129, 1, 1)).astype(dtype)
    inputs["timestep"][:] = rng.uniform(0.02, 0.25, 129)
    for name in ("qpos_error", "qvel_error", "qvel"):
        inputs[name][:] = rng.uniform(-1, 1, (129, 3))
    delta, drive, reaction, _ = _check(inputs)
    np.testing.assert_array_equal(delta[::4], 0)
    np.testing.assert_array_equal(reaction[::4], -drive[::4])
    np.testing.assert_array_equal(reaction[1::4], 0)


@pytest.mark.parametrize("dtype", [np.float64, np.float32])
def test_indefinite_response(dtype):
    inputs = _inputs(dtype, [[1, 0, 0]])
    inputs["mass_response"][0, 0, 0] = 0
    with pytest.raises(ValueError, match="positive definite"):
        pd_constraint_projection.step(**inputs)


CASES = {
    "empty": [],
    "zero": [[0, 0, 0]],
    "axis": [[1, 0, 0]],
    "oblique": [[1, -2, 1]],
    "pair": [[1, 1, 0], [0, 1, -2]],
    "dependent": [[1, 1, 0], [0, 1, -2], [1, 2, -2]],
    "tall": [[0, 0, 0], [1, -2, 1], [-2, 4, -2], [1, -2, 1]],
    "locked": [[1, 2, 0], [0, 1, 1], [1, 0, -1], [0, 2, 2]],
    "zero_gain": [[1, -1, 0]],
    "position": [[1, -1, 0]],
    "velocity": [[1, -1, 0]],
    "blocked_drive": [[1, 0, 0]],
    "coupled": [[1, 0, 0]],
    "dynamic": [[1, 1, -1]],
    "mixed": np.eye(3),
    "scales": [[1, 1, 0], [0, 1, -2]],
    "cutoff": np.eye(3),
    "scalar": [[1]],
    "two_dof": [[1, -2]],
}


def inputs_for(case):
    if case in ("scalar", "two_dof"):
        jac = np.asarray(CASES[case], np.float32)[None]
        nv = jac.shape[2]
        response = np.eye(nv, dtype=np.float32)[None] + np.float32(.25)
        return dict(mass_response=response, efc_J=jac, qpos_error=.75, qvel_error=-.25,
                    qvel=.5, kp=3, kd=1, timestep=.125)
    nenv = 129 if case in ("axis", "mixed") else 7 if case in ("dynamic", "scales", "cutoff") else 1
    inputs = _inputs(np.float32, CASES[case], nenv)
    jac = inputs["efc_J"]
    if case in ("axis", "mixed"):
        rng = np.random.default_rng(56)
        inputs["mass_response"] *= rng.uniform(.5, 2, (nenv, 1, 1)).astype(np.float32)
        inputs["timestep"][:] = rng.uniform(.02, .25, nenv)
        for name in ("qpos_error", "qvel_error", "qvel"):
            inputs[name][:] = rng.uniform(-1, 1, (nenv, 3))
    if case == "mixed":
        jac[1::4] = 0
        jac[2::4] = [[1, 2, 1], [2, 4, 2], [0, 0, 0]]
        jac[3::4] = [[1, 0, 1], [1, 1, 0], [2, 1, 1]]
    if case == "scales":
        jac *= np.exp2(np.arange(-60, 61, 20, dtype=np.float32))[:, None, None]
    if case == "cutoff":
        inputs["mass_response"][:] = np.eye(3)
        jac[:, 2, 2] = np.arange(7) * np.finfo(np.float32).eps
    if case in ("zero_gain", "velocity", "blocked_drive", "coupled"):
        inputs["kp"].fill(0)
    if case in ("zero_gain", "position"):
        inputs["kd"].fill(0)
    if case == "coupled":
        inputs["kd"][:] = [0, 1, 0]
    if case == "blocked_drive":
        inputs["kd"][:] = [1, 0, 0]
    return inputs


def check(case, inputs, actual):
    from neuron_sim.actuation.pd.pd_constraint_projection import kernel

    expected = numpy_ref.step(**inputs)
    ratios = []
    for name, value, ref in zip(kernel.BINDING.writes, actual, expected, strict=True):
        assert value.dtype == np.float32 and value.shape == ref.shape
        assert np.isfinite(value).all()
        scale = np.abs(ref.astype(float)) + 1
        if name == "residual":
            scale = (np.abs(inputs["efc_J"].astype(float)) @ np.abs(expected[0][..., None]))[..., 0] + 1
        ratio = np.abs(value.astype(float) - ref) / (16 * np.finfo(np.float32).eps * scale)
        worst = float(ratio.max(initial=0))
        assert worst <= 1, (case, name, worst, np.unravel_index(ratio.argmax(), ratio.shape))
        ratios.append(worst)
    delta, drive, reaction, residual = actual
    if case in ("empty", "zero", "mixed"):
        inactive = ~inputs["efc_J"].any(axis=(1, 2))
        np.testing.assert_array_equal(reaction[inactive].view(np.uint32), 0)
        np.testing.assert_array_equal(residual[inactive].view(np.uint32), 0)
    if case in ("locked", "mixed", "blocked_drive", "cutoff", "scalar"):
        fixed = np.all(expected[0] == 0, axis=1)
        assert fixed.any() and np.any(drive[fixed])
        np.testing.assert_array_equal(delta[fixed].view(np.uint32), 0)
        np.testing.assert_array_equal(residual[fixed].view(np.uint32), 0)
        np.testing.assert_array_equal(reaction[fixed], -drive[fixed])
        for value, ref in zip(actual, expected, strict=True):
            np.testing.assert_array_equal(value[fixed].view(np.uint32), ref[fixed].view(np.uint32))
    if case == "zero_gain":
        for value in actual:
            np.testing.assert_array_equal(value.view(np.uint32), 0)
    if case == "coupled":
        assert delta[0, 2] > 0 and reaction[0, 0] < 0


def exercise(case, run):
    from neuron_sim.actuation.pd.pd_constraint_projection import kernel

    inputs = inputs_for(case)
    _, nrow, nv = inputs["efc_J"].shape
    program = kernel.build(nv=nv, nrow=nrow)
    assert program.sbuf_peak <= 212984
    before = run(program, kernel.bind(**inputs))
    check(case, inputs, before)
    if case == "dynamic":
        inputs["qpos_error"][-1, 0] += 1
        inputs["qvel_error"][-1, 2] -= 2
        after = run(program, kernel.bind(**inputs))
        check(case, inputs, after)
        for old, new in zip(before, after, strict=True):
            np.testing.assert_array_equal(old[:-1], new[:-1])
        assert np.any(before[0][-1] != after[0][-1])


def simulate(program, data):
    from tests.support import kernel_contract_checks as _testing

    for name in program.writes:
        getattr(data, name).fill(np.nan)
    with _testing.simulator_only():
        result = program.simulate(data)
    return tuple(getattr(result, name) for name in program.writes)


@pytest.mark.simulator
@pytest.mark.parametrize("case", CASES)
def test_projection(case):
    exercise(case, simulate)


@pytest.mark.simulator
def test_step_broadcast():
    from tests.support import kernel_contract_checks as _testing
    from neuron_sim.actuation.pd.pd_constraint_projection import kernel

    inputs = inputs_for("two_dof")
    with _testing.simulator_only():
        actual = kernel.step(**inputs)
    check("two_dof", inputs, actual)


@pytest.mark.compiled
@pytest.mark.parametrize("case", CASES)
def test_compiled_projection(case, tmp_path, monkeypatch):
    from tests.support import compiled as compiled_support

    launches = count()

    def compiled(program, data):
        chunks = {name: [] for name in program.writes}
        for args in program.batches(data):
            folder = tmp_path / str(next(launches))
            folder.mkdir()
            neff, outputs = compiled_support.compile_trn2(program.function, *args, artifacts_dir=str(folder),
                                                          simulate_compiled=True)
            assert Path(neff).stat().st_size > 0
            for name, tile in zip(program.output_names, outputs, strict=True):
                width = getattr(data, name).shape[1]
                assert tile.shape == (128, program.G, width, 1) and tile.dtype == np.float32
                chunks[name].append(tile.reshape(-1, width))
        if not data.efc_J.shape[1]:
            assert "residual" not in program.output_names
            chunks["residual"].append(np.empty((data.nenv, 0), np.float32))
        return tuple(np.concatenate(parts)[:data.nenv] for parts in chunks.values())

    exercise(case, compiled)
