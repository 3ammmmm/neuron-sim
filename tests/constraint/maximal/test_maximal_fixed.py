"""Float32 fixed-pair projections and physical batch checks shared by both levels.

The lowered trn2 program runs on each physical batch, including the tail.
Independent spatial Jacobian and dense projection for fixed frames.
"""

from pathlib import Path
from types import SimpleNamespace

import mujoco
import numpy as np
import pytest

from neuron_sim.constraint.maximal.maximal_fixed.reference import _factor, run
from tests.support.fixtures import assert_fields

CASES = ("single", "dense", "tail", "prescribed0", "prescribed1", "rigid", "centered", "half", "bias",
         "linear", "angular", "rank1", "rank2", "rank3", "cutoff", "mixed", "nonfinite")
CUTOFF_SWEEP = np.arange(64 * 6, 64 * 6 + 57, dtype=np.float32)


def inputs_for(case):
    count = {"single": 1, "tail": 129, "half": 4}.get(case, 7)
    data = _inputs(np.float32, count)
    if case == "cutoff":
        extra = _inputs(np.float32, len(CUTOFF_SWEEP))
        data = {key: np.concatenate((field, extra[key])) for key, field in data.items()}
    if case.startswith("prescribed"):
        side = int(case[-1])
        data["inv_mass"][:, side] = 0
        data["inv_inertia"][:, side] = 0
        data["velocity"][0, side, 0] = -0.
    elif case == "rigid":
        data["local_quat"][:] = [1, 0, 0, 0]
        data["xquat"][:] = [[0, 0, 0, 1], [0, 0, 1, 0]]
        data["ref_quat"][:] = [0, 1, 0, 0]
        data["local_pos"][:] = [[1, 0, 0], [0, 1, 0]]
        data["ref_pos"][:] = [0, 0, 1]
        data["xpos"][:] = [[0, 0, 0], [-1, -1, 1]]
        data["omega"][:] = [1, 2, 3]
        data["velocity"][:] = [[1, 2, 3], [6, -2, 4]]
    elif case in ("centered", "cutoff"):
        data["local_pos"].fill(0)
        data["ref_pos"].fill(0)
        data["ref_quat"][:] = [1, 0, 0, 0]
        if case == "cutoff":
            data["inv_mass"].fill(1)
            data["inv_inertia"][:] = np.eye(3)
            eps = np.finfo(np.float32).eps
            data["inv_inertia"][:3, :, 2, 2] = np.array([5, 6, 7])[:, None] * eps
            data["inv_inertia"][count:, :, 2, 2] = CUTOFF_SWEEP[:, None] * eps
            data["omega"][:3, :, 2] = 0
            data["beta"][:3] = 0
    elif case == "half":
        data["local_quat"][:] = data["xquat"][:] = [1, 0, 0, 0]
        data["ref_quat"][:] = [[0, 0, -3, 0], [0, 0, 3, 0], [0, 1, -1, 0], [0, -1, 1, 0]]
    elif case == "bias":
        data["velocity"].fill(0)
        data["omega"].fill(0)
        data["ref_quat"] *= -3
    elif case in ("linear", "angular"):
        data["beta"].fill(0)
        data["xquat"][:] = [1, 0, 0, 0]
        data["local_pos"][:] = [[1, 0, 0], [0, 0, 0]]
        data["ref_pos"].fill(0)
        data["inv_inertia"][:] = np.eye(3)
        data["inv_mass"].fill(1)
        data["velocity"].fill(0)
        data["omega"].fill(0)
        if case == "linear":
            data["velocity"][:, 1, 1] = 1
        else:
            data["omega"][:, 1, 2] = 1
    elif case.startswith("rank"):
        axes = np.random.default_rng(124).normal(size=(count, 3, int(case[-1]))).astype(np.float32)
        data["inv_mass"].fill(0)
        data["inv_inertia"][:, 0] = axes @ axes.swapaxes(-1, -2)
        data["inv_inertia"][:, 1] = 0
    elif case in ("mixed", "tail"):
        data["valid"][1] = False
        data["dt"][1] = 0
        data["inv_mass"][2:4] = 0
        data["inv_inertia"][2] = 0
        data["inv_inertia"][4] = np.diag([1, 0, 1])
        data["inv_inertia"][5] = 0
        data["omega"][1:6, 0, 1] = -0.
    elif case == "nonfinite":
        data["velocity"][1, 0, 0] = np.nan
        data["xpos"][3, 1, 0] = np.inf
        data["valid"][5] = False
        data["dt"][5] = np.nan
        data["omega"][5, 1, 2] = np.nan
    return data


def float_error(name, actual, target, residual_rows=None):
    assert actual.dtype == target.dtype == np.float32
    finite = np.isfinite(target)
    np.testing.assert_array_equal(np.isfinite(actual), finite)
    np.testing.assert_array_equal(actual[~finite], target[~finite])
    if residual_rows is not None:
        assert finite[residual_rows].all(), name
        finite[residual_rows] = False
    ratio = np.zeros(target.shape, np.float64)
    values = target[finite].astype(np.float64)
    ratio[finite] = abs(actual[finite] - values) / (1 + abs(values))
    location = tuple(map(int, np.unravel_index(ratio.argmax(), ratio.shape)))
    limit = 16 * float(np.finfo(np.float32).eps)
    summary = f"{name} ratio={ratio.max():.10g} bound_fraction={ratio.max()/limit:.8g} env={location[0]} {location=}"
    return ratio.max() / limit, summary


def check_float(name, actual, target):
    fraction, summary = float_error(name, actual, target)
    assert fraction <= 1, summary


def check_solve(case, data, expected, impulse):
    response = expected.response
    lower, stopped = _factor(response, data["valid"])
    pivots = response.diagonal(axis1=1, axis2=2).copy()
    for column in range(5):
        tail = lower[:, column + 1:, column]
        pivots[:, column + 1:] -= tail * tail
    eps = np.finfo(np.float32).eps
    cutoff = 6 * eps * np.abs(response).max(axis=(1, 2))
    rows = np.flatnonzero(~stopped & (pivots.min(axis=1) < 64 * cutoff))
    assert 100 * rows.size <= 2 * len(response)
    if rows.size:
        gain = data["beta"][rows] / data["dt"][rows]
        rhs = (-expected.relative_velocity[rows] - gain[:, None] * expected.error[rows]).astype(np.float64)
        terms = response[rows].astype(np.float64) * impulse[rows, None, :].astype(np.float64)
        ratio = abs(terms.sum(axis=2) - rhs) / (abs(terms).sum(axis=2) + abs(rhs) + 1)
        row, component = np.unravel_index(ratio.argmax(), ratio.shape)
        fraction = ratio.max() / (16 * eps)
        summary = (f"{case}/residual ratio={ratio.max():.10g} bound_fraction={fraction:.8g} "
                   f"env={rows[row]} component={component}")
        assert fraction <= 1, summary
    return rows


def exercise(kernel, launch, case, data):
    from neuron_sim.runtime import conv as _conv

    count = len(data["valid"])
    before = {key: field.copy() for key, field in data.items()}
    with np.errstate(invalid="ignore"):
        expected = run(**data)
    assert kernel.reads == tuple(data) and kernel.writes == expected._fields
    assert 0 < kernel.sbuf_peak <= _conv.CAPACITY and kernel.instructions["DMA"] == 20
    batches = []
    for args in kernel.batches(SimpleNamespace(nenv=count, **data)):
        outputs = launch(*args)
        for output, width in zip(outputs, (6, 6, 36, 6, 6, 6, 1), strict=True):
            assert output.shape == (128, kernel.G, 1, width)
        batches.append(outputs)
    assert len(batches) == (count + 128 * kernel.G - 1) // (128 * kernel.G)
    actual = {name: np.concatenate(parts).reshape(-1, *target.shape[1:])[:count]
              for name, parts, target in zip(kernel.writes, zip(*batches, strict=True), expected, strict=True)}
    stopped = expected.no_response
    np.testing.assert_array_equal(actual["no_response"], stopped.astype(np.int32), strict=True)
    np.testing.assert_array_equal(actual["impulse"][stopped].view(np.uint32), 0)
    fixed = (data["inv_mass"] == 0) & (data["inv_inertia"] == 0).all(axis=(-1, -2))
    preserve = stopped[:, None] | fixed
    for name in ("velocity", "omega"):
        np.testing.assert_array_equal(actual[name][preserve].view(np.uint32), data[name][preserve].view(np.uint32))
    for key, field in data.items():
        np.testing.assert_array_equal(field, before[key], strict=True)
    rows = check_solve(case, data, expected, actual["impulse"])
    errors = []
    for name, target in zip(kernel.writes[:-1], expected[:-1], strict=True):
        residual_rows = rows if name in ("impulse", "velocity", "omega") else None
        errors.append(float_error(f"{case}/{name}", actual[name], target, residual_rows))
    fraction, summary = max(errors)
    assert fraction <= 1, summary
    if case == "rigid":
        for name in ("error", "relative_velocity", "impulse"):
            np.testing.assert_array_equal(actual[name], 0)
    elif case == "half":
        np.testing.assert_array_equal(actual["error"][::2, 3:], actual["error"][1::2, 3:])
        assert actual["error"][0, 4] > 0 and actual["error"][2, 3] > 0
    elif case == "cutoff":
        np.testing.assert_array_equal(actual["response"][:, ~np.eye(6, dtype=bool)], 0)
        np.testing.assert_array_equal(stopped[:3], [True, True, False])
        np.testing.assert_array_equal(rows, [2])
    elif case.startswith("rank"):
        assert stopped.all()
    elif case in ("mixed", "tail"):
        if case == "mixed":
            np.testing.assert_array_equal(stopped, [False, True, True, True, True, True, False])
        assert not stopped[-1]
    elif case in ("linear", "angular"):
        pair = [-2, 1] if case == "linear" else [1, -3]
        check_float(case, actual["impulse"][:, [1, 5]], np.tile(np.array(pair, np.float32) / 5, (count, 1)))
    return actual


@pytest.mark.simulator
@pytest.mark.parametrize("case", CASES)
def test_projection(case):
    from neuron_sim.constraint.maximal.maximal_fixed import kernel as maximal_fixed
    from tests.support.kernel_contract_checks import simulator_only

    data = inputs_for(case)

    def launch(*args):
        with simulator_only(), np.errstate(invalid="ignore"):
            return kernel.simulate_batch(*args)

    kernel = maximal_fixed.build()
    actual = exercise(kernel, launch, case, data)
    if case == "dense":
        rows = [_reference(**{key: field[row].astype(np.float64) for key, field in data.items()})
                for row in range(len(data["valid"]))]
        for name, column in zip(kernel.writes, zip(*rows, strict=True), strict=True):
            if name == "no_response":
                np.testing.assert_array_equal(actual[name], column)
            else:
                check_float(f"MuJoCo/{name}", actual[name], np.array(column, np.float32))


@pytest.mark.simulator
def test_rebind_tail():
    from neuron_sim.constraint.maximal.maximal_fixed import kernel as maximal_fixed

    kernel = maximal_fixed.build(G=2)
    data = _inputs(np.float32, 257)
    first = exercise(kernel, kernel.simulate_batch, "before", data)
    rebind(data)
    second = exercise(kernel, kernel.simulate_batch, "after", data)
    check_rebind(first, second)


def rebind(data):
    data["valid"][1] = False
    data["ref_pos"][-1] *= -1
    data["ref_quat"][-1] = [1, 2, 3, 4]
    data["inv_inertia"][-1, 0] = 0
    data["inv_mass"][-1, 0] = 0
    data["inv_inertia"][-1, 1] *= 2


def check_rebind(first, second):
    for name in first:
        np.testing.assert_array_equal(first[name][2:-1], second[name][2:-1])
    assert not first["no_response"][1] and second["no_response"][1]
    for name in ("error", "response", "impulse", "velocity", "omega"):
        assert not np.array_equal(first[name][-1], second[name][-1])


@pytest.fixture(scope="module")
def kernel():
    from neuron_sim.constraint.maximal.maximal_fixed.kernel import build

    return build()


@pytest.fixture
def compiled(kernel, tmp_path, monkeypatch):
    monkeypatch.setenv("NEURON_PLATFORM_TARGET_OVERRIDE", "trn2")
    monkeypatch.setenv("NEURON_LOGICAL_NC_CONFIG", "1")
    from tests.support import compiled

    index = 0

    def launch(*args):
        nonlocal index
        folder = tmp_path / str(index)
        index += 1
        folder.mkdir()
        neff, outputs = compiled.compile_trn2(kernel.function, *args, artifacts_dir=str(folder), simulate_compiled=True)
        size = Path(neff).stat().st_size
        counts = compiled.instruction_counts(folder)
        assert size > 0 and counts["TENSOR_TENSOR"] > 0 and counts["ACTIVATE"] > 0
        return outputs

    return launch


@pytest.mark.compiled
@pytest.mark.parametrize("case", CASES)
def test_compiled_projection(kernel, compiled, case):
    exercise(kernel, compiled, case, inputs_for(case))


@pytest.mark.compiled
def test_compiled_rebind(kernel, compiled):
    data = inputs_for("dense")
    first = exercise(kernel, compiled, "before", data)
    rebind(data)
    second = exercise(kernel, compiled, "after", data)
    check_rebind(first, second)


def _inputs(dtype, count=7):
    rng = np.random.default_rng(4321)
    shape = (count, 2, 3)

    def quats(*dims):
        values = rng.normal(size=(*dims, 4))
        return values / np.linalg.norm(values, axis=-1, keepdims=True)

    basis = rng.normal(scale=0.3, size=(*shape, 3))
    arrays = dict(xpos=rng.normal(size=shape), xquat=quats(count, 2),
                  local_pos=rng.uniform(-0.4, 0.4, shape), local_quat=quats(count, 2),
                  ref_pos=rng.uniform(-0.5, 0.5, (count, 3)), ref_quat=quats(count),
                  velocity=rng.normal(size=shape), omega=rng.normal(size=shape),
                  inv_inertia=basis @ basis.swapaxes(-1, -2) + np.eye(3),
                  inv_mass=rng.uniform(0.5, 1.5, (count, 2)), beta=rng.uniform(0, 0.1, count),
                  dt=rng.uniform(0.05, 0.1, count))
    return {key: value.astype(dtype) for key, value in arrays.items()} | {'valid': np.ones(count, bool)}


def _compose(*args):
    position, quat = np.empty(3), np.empty(4)
    mujoco.mju_mulPose(position, quat, *args)
    return position, quat


def _reference(xpos, xquat, local_pos, local_quat, ref_pos, ref_quat, velocity, omega, inv_inertia, inv_mass,
               beta, dt, valid):
    frames = [_compose(*args) for args in zip(xpos, xquat, local_pos, local_quat, strict=True)]
    frames[0] = _compose(*frames[0], ref_pos, ref_quat / np.linalg.norm(ref_quat))
    local_error, world_error = np.empty(3), np.empty(3)
    mujoco.mju_subQuat(local_error, frames[1][1], frames[0][1])
    mujoco.mju_rotVecQuat(world_error, local_error, frames[0][1])
    error = np.concatenate((frames[1][0] - frames[0][0], world_error))
    jac = np.zeros((6, 12))
    inverse = np.zeros((12, 12))
    for body, sign in enumerate((-1, 1)):
        start = 6 * body
        arm = frames[body][0] - xpos[body]
        block = np.eye(6)
        block[:3, 3:] = np.column_stack([np.cross(axis, arm) for axis in np.eye(3)])
        jac[:, start:start + 6] = sign * block
        inverse[start:start + 3, start:start + 3] = inv_mass[body] * np.eye(3)
        inverse[start + 3:start + 6, start + 3:start + 6] = inv_inertia[body]
    twist = np.hstack((velocity, omega)).ravel()
    relative = jac @ twist
    response = jac @ inverse @ jac.T
    inactive = not valid or np.linalg.matrix_rank(response) < 6
    impulse = np.zeros(6) if inactive else np.linalg.solve(response, -relative - beta * error / dt)
    updated = (twist + inverse @ jac.T @ impulse).reshape(2, 6)
    return error, relative, response, impulse, updated[:, :3], updated[:, 3:], inactive


def _close(actual, expected):
    assert_fields({'solve_m_residual': actual}, {'solve_m_residual': expected}, 'solve_m', dtype=actual.dtype)


def _check(inputs):
    before = {key: value.copy() for key, value in inputs.items()}
    rows = [_reference(**{key: value[index].astype(np.float64) for key, value in inputs.items()})
            for index in range(len(inputs['valid']))]
    result = run(**inputs)
    for key, value in inputs.items():
        np.testing.assert_array_equal(value, before[key])
    columns = list(zip(*rows, strict=True))
    for actual, expected in zip(result[:-1], columns[:-1], strict=True):
        assert actual.dtype == inputs['xpos'].dtype
        _close(actual, np.asarray(expected))
    assert result.no_response.dtype == np.bool_
    np.testing.assert_array_equal(result.no_response, columns[-1])
    return result


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('count', [1, 7, 129])
def test_offset_frames_dense(dtype, count):
    _check(_inputs(dtype, count))


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('fixed', [0, 1])
def test_prescribed_motion(dtype, fixed):
    inputs = _inputs(dtype)
    inputs['inv_mass'][:, fixed] = 0
    inputs['inv_inertia'][:, fixed] = 0
    result = _check(inputs)
    for field in ('velocity', 'omega'):
        np.testing.assert_array_equal(getattr(result, field)[:, fixed], inputs[field][:, fixed])


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_mixed_participation_and_rank(dtype):
    inputs = _inputs(dtype)
    inputs['valid'][1] = False
    inputs['dt'][1] = 0
    inputs['inv_mass'][2:4] = 0
    inputs['inv_inertia'][2] = 0
    inputs['inv_inertia'][4] = np.diag([1, 0, 1])
    inputs['inv_inertia'][5] = 0
    with np.errstate(all='raise'):
        result = _check(inputs)
    mask = np.array([False, True, True, True, True, True, False])
    np.testing.assert_array_equal(result.no_response, mask)
    np.testing.assert_array_equal(result.impulse[mask], 0)
    for field in ('velocity', 'omega'):
        np.testing.assert_array_equal(getattr(result, field)[mask], inputs[field][mask])


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('rank', [1, 2, 3])
def test_single_rotating_end_is_singular(dtype, rank):
    inputs = _inputs(dtype, 129)
    inputs['inv_mass'].fill(0)
    axes = np.random.default_rng(124).normal(size=(129, 3, rank)).astype(dtype)
    inputs['inv_inertia'][:, 0] = axes @ axes.swapaxes(-1, -2)
    inputs['inv_inertia'][:, 1] = 0
    with np.errstate(all='raise'):
        result = run(**inputs)
    assert result.no_response.all()
    np.testing.assert_array_equal(result.impulse, 0)
    np.testing.assert_array_equal(result.velocity, inputs['velocity'])
    np.testing.assert_array_equal(result.omega, inputs['omega'])


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_common_rigid_motion(dtype):
    inputs = _inputs(dtype)
    inputs['local_quat'][:] = [1, 0, 0, 0]
    inputs['xquat'][:, 0] = [0, 0, 0, 1]
    inputs['ref_quat'][:] = [0, 1, 0, 0]
    inputs['xquat'][:, 1] = [0, 0, 1, 0]
    offset = ((inputs['local_pos'][:, 0] + inputs['ref_pos']) * np.array([-1, -1, 1], dtype)
              - inputs['local_pos'][:, 1] * np.array([-1, 1, -1], dtype))
    inputs['xpos'][:, 1] = inputs['xpos'][:, 0] + offset
    inputs['omega'][:, 1] = inputs['omega'][:, 0]
    inputs['velocity'][:, 1] = inputs['velocity'][:, 0] + np.cross(inputs['omega'][:, 0], offset)
    result = _check(inputs)
    for field in (result.error, result.relative_velocity, result.impulse):
        _close(field, np.zeros_like(field))


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('scale', [-1, 3])
def test_orientation_bias_and_quaternion_scale(dtype, scale):
    inputs = _inputs(dtype)
    inputs['velocity'].fill(0)
    inputs['omega'].fill(0)
    inputs['ref_quat'] *= scale
    _check(inputs)


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('angular', [False, True])
def test_cross_block_required(dtype, angular):
    inputs = _inputs(dtype, 1)
    inputs['beta'].fill(0)
    inputs['xquat'][:] = [1, 0, 0, 0]
    inputs['local_pos'][:] = [[1, 0, 0], [0, 0, 0]]
    inputs['ref_pos'].fill(0)
    inputs['inv_inertia'][:] = np.eye(3)
    inputs['inv_mass'].fill(1)
    inputs['velocity'].fill(0)
    inputs['omega'].fill(0)
    if angular:
        inputs['omega'][0, 1, 2] = 1
    else:
        inputs['velocity'][0, 1, 1] = 1
    result = _check(inputs)
    expected = [1, -3] if angular else [-2, 1]
    _close(result.impulse[0, [1, 5]], np.array(expected, dtype) / 5)


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_half_turn_sign_invariance(dtype):
    inputs = _inputs(dtype, 2)
    inputs['local_quat'][:] = [1, 0, 0, 0]
    inputs['xquat'][:] = [1, 0, 0, 0]
    inputs['ref_quat'][:] = [[0, 0, 1, 0], [0, 0, -1, 0]]
    result = run(**inputs)
    _close(result.error[:, 3:], np.array([[0, np.pi, 0]] * 2))


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_identity_reference_centered(dtype):
    inputs = _inputs(dtype)
    inputs['local_pos'].fill(0)
    inputs['ref_pos'].fill(0)
    inputs['ref_quat'][:] = [1, 0, 0, 0]
    result = _check(inputs)
    np.testing.assert_array_equal(result.response[:, :3, 3:], 0)


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_invalid_participation(dtype):
    inputs = _inputs(dtype)
    inputs['dt'][0] = 0
    with pytest.raises(ValueError, match='positive dt'):
        run(**inputs)
    inputs['valid'] = 0
    with pytest.raises(ValueError, match='boolean valid'):
        run(**inputs)
