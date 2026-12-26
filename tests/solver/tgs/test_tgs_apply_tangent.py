"""Standalone contact fixtures shared by both execution levels.

The compiled cases run the same fixtures through the trn2 compiler-side simulator, including tail batches.
The reference cases reconstruct a contact update with a two-row spatial Jacobian.
"""

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from neuron_sim.solver.tgs.tgs_apply_tangent.reference import tgs_apply_tangent
from neuron_sim.solver.tgs.tgs_apply_tangent.reference import tgs_apply_tangent as reference
from tests.support.fixtures import assert_fields

CASES = ("eccentric", "center", "fixed0", "fixed1", "fixed_both", "zero", "release", "second_only",
         "first_only", "rest", "rotate", "swap", "invalid", "nonfinite", "mixed", "tail")


def contacts(case, nenv=None, nslot=4):
    rng = np.random.default_rng(120)
    shape = (nenv or {"eccentric": 1, "tail": 129}.get(case, 7), nslot)

    def sample(*tail):
        return rng.standard_normal((*shape, *tail), dtype=np.float32)

    linear, angular, arm = (sample(2, 3) for _ in range(3))
    mass = abs(sample(2)) + 0.5
    factor = sample(2, 3, 3)
    inertia = factor @ factor.swapaxes(-1, -2) + np.eye(3, dtype=np.float32)
    tangent = np.linalg.qr(sample(3, 3)).Q[..., :2, :].copy()
    delta = sample(2)
    valid = np.ones(shape, bool)
    fields = linear, angular, mass, inertia, arm, tangent, delta, valid
    if case == "center":
        arm.fill(0)
    if case == "rest":
        linear.fill(0)
        angular.fill(0)
    for side in range(2):
        if case in (f"fixed{side}", "fixed_both"):
            mass[..., side] = inertia[:, :, side] = 0
            linear[0, 0, side, 0] = angular[0, 0, side, 1] = -0.
    if case == "zero":
        delta[:] = [-0., 0.]
        mass.fill(np.nan)
        inertia.fill(np.inf)
    if case == "release":
        delta[:] = -abs(delta)
    if case in ("first_only", "second_only"):
        delta[..., int(case == "first_only")] = -0.
    if case in ("rotate", "swap"):
        change = np.array([[3, -4], [4, 3]], np.float32) / 5 if case == "rotate" else np.eye(2, dtype=np.float32)[::-1]
        tangent[:] = change @ tangent
        delta[:] = delta @ change.T
    if case == "invalid":
        valid.fill(False)
    if case in ("mixed", "tail"):
        mass[:, 0, 0] = inertia[:, 0, 0] = 0
        delta[:, 1] = 0
        valid[::2, 2] = False
        delta[:, 3] = -abs(delta[:, 3])
    if case == "nonfinite":
        linear[0, 0, 0, 1] = np.inf
        angular[3, 1, 1, 2] = -np.inf
        delta[5, 2, 1] = np.nan
    for index, field in enumerate(fields[:-1]):
        field[~valid] = (np.nan, np.inf, -np.inf)[index % 3]
    return fields


def check(fields, outputs):
    linear, angular, mass, inertia, arm, _, delta, valid = fields
    with np.errstate(invalid="ignore"):
        expected = reference(*fields)
    inactive = ~valid | ~(delta != 0).any(axis=-1)
    for name, actual, target in zip(("linear", "angular", "speed"), outputs, expected, strict=True):
        assert actual.shape == target.shape and actual.dtype == target.dtype == np.float32
        if name == "speed":
            np.testing.assert_array_equal(actual[~valid].view(np.uint32), 0)
        else:
            original = linear if name == "linear" else angular
            static = mass == 0 if name == "linear" else (inertia == 0).all(axis=(-2, -1)) | (arm == 0).all(axis=-1)
            keep = inactive[..., None] | static
            np.testing.assert_array_equal(actual[keep].view(np.uint32), original[keep].view(np.uint32))
        finite = np.isfinite(target)
        np.testing.assert_array_equal(np.isfinite(actual), finite)
        np.testing.assert_array_equal(actual[~finite], target[~finite])
        ratio = np.zeros(target.shape, np.float64)
        values = target[finite].astype(np.float64)
        ratio[finite] = abs(actual[finite] - values) / ((1 + abs(values)) * 16 * np.finfo(np.float32).eps)
        location = tuple(map(int, np.unravel_index(ratio.argmax(), ratio.shape)))
        assert ratio.max() <= 1, (name, location, ratio.max())

    def bad_rows(results):
        return np.flatnonzero(np.logical_or.reduce([(~np.isfinite(field)).reshape(len(valid), -1).any(axis=1)
                                                   for field in results]))

    np.testing.assert_array_equal(bad_rows(outputs), bad_rows(expected))


@pytest.mark.simulator
@pytest.mark.parametrize("case", CASES)
def test_simulated(case):
    from neuron_sim.solver.tgs.tgs_apply_tangent import kernel as apply

    fields = contacts(case)
    with np.errstate(invalid="ignore"):
        outputs = apply.tgs_apply_tangent(*fields)
    check(fields, outputs)


@pytest.mark.simulator
def test_empty_slots():
    from neuron_sim.solver.tgs.tgs_apply_tangent import kernel as apply

    fields = contacts("eccentric", nslot=0)
    for actual, target in zip(apply.tgs_apply_tangent(*fields), reference(*fields), strict=True):
        np.testing.assert_array_equal(actual, target, strict=True)


@pytest.mark.simulator
def test_successive_release():
    from neuron_sim.solver.tgs.tgs_apply_tangent import kernel as apply

    fields = contacts("eccentric", nslot=1)
    for increment in ([2, -1], [-3, 0], [1, 1]):
        fields[6][:] = increment
        outputs = apply.tgs_apply_tangent(*fields)
        check(fields, outputs)
        fields = (*outputs[:2], *fields[2:])


@pytest.mark.compiled
@pytest.mark.parametrize("case", CASES)
def test_compiled(case, tmp_path, monkeypatch):
    monkeypatch.setenv("NEURON_PLATFORM_TARGET_OVERRIDE", "trn2")
    monkeypatch.setenv("NEURON_LOGICAL_NC_CONFIG", "1")
    from neuron_sim.runtime import conv as _conv
    from neuron_sim.solver.tgs.tgs_apply_tangent.kernel import build
    from tests.support import compiled

    fields = contacts(case)
    nenv, nslot = fields[-1].shape
    kernel = build(nslot=nslot)
    assert kernel.reads == ("linear", "angular", "inv_mass", "inv_inertia", "arm", "tangent", "delta_impulse", "valid")
    assert kernel.writes == ("linear", "angular", "speed")
    assert kernel.dtypes == (np.float32,) * 7 + (np.int32,)
    assert 0 < kernel.sbuf_peak <= _conv.CAPACITY
    data = SimpleNamespace(nenv=nenv, **dict(zip(kernel.reads, fields, strict=True)))
    batches = []
    for index, args in enumerate(kernel.batches(data)):
        rows = np.arange(128) + 128 * index
        rows[rows >= nenv] = 0
        np.testing.assert_array_equal(args[-1][:, 0, :, 0], fields[-1][rows].astype(np.int32), strict=True)
        folder = tmp_path / str(index)
        folder.mkdir()
        neff, outputs = compiled.compile_trn2(kernel.function, *args, artifacts_dir=str(folder), simulate_compiled=True)
        size = Path(neff).stat().st_size
        counts = compiled.instruction_counts(folder)
        assert size > 0 and counts["TENSOR_TENSOR"] and counts["COPY_PREDICATED"]
        for output, width in zip(outputs, (6, 6, 2), strict=True):
            assert output.dtype == np.float32 and output.shape == (128, 1, nslot, width)
        batches.append(outputs)
    assert len(batches) == (nenv + 127) // 128
    results = tuple(np.concatenate(parts)[:nenv].reshape(field.shape)
                    for parts, field in zip(zip(*batches, strict=True), (fields[0], fields[1], fields[6]), strict=True))
    check(fields, results)


def _reference(linear, angular, inv_mass, inv_inertia, arm, tangent, delta_impulse, valid):
    state = np.concatenate((linear, angular), axis=-1).astype(np.float64)
    speed = np.zeros((*valid.shape, 2))
    for index in zip(*np.nonzero(valid), strict=True):
        jacobian = np.zeros((2, 12))
        inverse = np.zeros((12, 12))
        for side, sign in enumerate((-1, 1)):
            rx, ry, rz = arm[index][side]
            spin = np.array([[0, rz, -ry], [-rz, 0, rx], [ry, -rx, 0]])
            start = 6 * side
            jacobian[:, start:start + 6] = sign * tangent[index] @ np.hstack((np.eye(3), spin))
            translation = slice(start, start + 3)
            rotation = slice(start + 3, start + 6)
            inverse[translation, translation] = inv_mass[index][side] * np.eye(3)
            inverse[rotation, rotation] = inv_inertia[index][side]
        velocity = state[index].reshape(12)
        velocity += inverse @ jacobian.T @ delta_impulse[index]
        speed[index] = jacobian @ velocity
    return state[..., :3], state[..., 3:], speed


def _check(inputs, expected):
    for array in inputs:
        array.flags.writeable = False
    with np.errstate(invalid="raise", over="raise"):
        result = tgs_apply_tangent(*inputs)
    for actual, want in zip(result, expected, strict=True):
        np.testing.assert_array_equal(actual, want.astype(inputs[0].dtype), strict=True)
    return result


def _contact(dtype):
    linear = np.array([[[[1, 2, 3], [-1, 4, 2]]]], dtype)
    angular = np.array([[[[2, -1, 0], [0, 1, 3]]]], dtype)
    mass = np.array([[[0.5, 2]]], dtype)
    inertia = np.array([[[2, 1, 0], [1, 3, 1], [0, 1, 4]], [[4, 0, 1], [0, 2, -1], [1, -1, 3]]], dtype)
    arm = np.array([[[[1, 2, -1], [-2, 1, 3]]]], dtype)
    tangent = np.eye(3, dtype=dtype)[None, None, :2]
    delta = np.array([[[2, -1]]], dtype)
    return linear, angular, mass, inertia[None, None], arm, tangent, delta, np.array([[True]])


@pytest.mark.parametrize("dtype", [np.float64, np.float32])
@pytest.mark.parametrize("case", ["offset", "center", "fixed0", "fixed1", "both_fixed", "zero", "rest"])
def test_spatial_update(dtype, case):
    inputs = _contact(dtype)
    linear, angular, mass, inertia, arm, _, delta, _ = inputs
    if case == "center":
        arm.fill(0)
    if case == "zero":
        delta.fill(0)
    if case == "rest":
        linear.fill(0)
        angular.fill(0)
    for side in (0, 1):
        if case in (f"fixed{side}", "both_fixed"):
            mass[..., side] = 0
            inertia[:, :, side] = 0
    _check(inputs, _reference(*inputs))


@pytest.mark.parametrize("dtype", [np.float64, np.float32])
@pytest.mark.parametrize("nenv,nslot", [(1, 4), (7, 5), (129, 3), (7, 0)])
def test_batch(dtype, nenv, nslot):
    rng = np.random.default_rng(2020)
    shape = (nenv, nslot)

    def sample(*tail):
        return rng.integers(-4, 5, (*shape, *tail)).astype(dtype) / 2

    linear, angular, arm = (sample(2, 3) for _ in range(3))
    mass = np.abs(sample(2)) + 0.5
    factor = sample(2, 3, 3)
    inertia = factor @ factor.swapaxes(-1, -2) + np.eye(3, dtype=dtype)
    axes = rng.random((*shape, 3)).argsort(axis=-1)[..., :2]
    tangent = np.eye(3, dtype=dtype)[axes]
    delta = sample(2)
    env, slot = np.indices(shape)
    valid = (env + slot) % 6 != 4
    inputs = linear, angular, mass, inertia, arm, tangent, delta, valid
    for array in inputs[:-1]:
        array[~valid] = np.inf
    _check(inputs, _reference(*inputs))


@pytest.mark.parametrize("dtype", [np.float64, np.float32])
def test_change_basis(dtype):
    linear, angular, mass, inertia, arm, _, delta, valid = _contact(dtype)
    tangent = np.array([[[[3, 0, 4], [0, 5, 0]]]], dtype) / 5
    rotation = np.array([[3, -4], [4, 3]], dtype) / 5
    inputs = linear, angular, mass, inertia, arm, tangent, delta, valid
    world_linear, world_angular, speed = _reference(*inputs)
    for change in (np.eye(2, dtype=dtype), rotation):
        result = tgs_apply_tangent(*inputs[:5], change @ tangent, delta @ change.T, valid)
        expected = world_linear, world_angular, speed @ change.T
        for actual, want in zip(result, expected, strict=True):
            assert_fields({"efc_vel": actual}, {"efc_vel": want}, "constraint_contact_elliptic", dtype=dtype)


@pytest.mark.parametrize("dtype", [np.float64, np.float32])
def test_successive_increments(dtype):
    inputs = _contact(dtype)
    state = inputs[:2]
    total = np.zeros_like(inputs[6])
    for change in ([2, -1], [-3, 0], [1, 1]):
        delta = np.array([[change]], dtype)
        total += delta
        expected = _reference(*inputs[:6], total, inputs[-1])
        state = _check((*state, *inputs[2:6], delta, inputs[-1]), expected)[:2]
