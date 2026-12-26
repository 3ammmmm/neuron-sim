"""Physical launches, full tangent coupling and endpoint masking of the two-axis TGS response.

The compiled cases run consecutive trn2 instruction simulations of the two-axis response.
The reference cases check tangent response by replaying opposite impulses at the contact.
"""

import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pytest

from neuron_sim.primitives.vector_math.reference import quat_to_mat
from neuron_sim.solver.tgs.tgs_apply_normal_impulse.reference import tgs_apply_normal_impulse
from neuron_sim.solver.tgs.tgs_normal_velocity.reference import tgs_normal_velocity
from neuron_sim.solver.tgs.tgs_tangent_response.reference import tgs_tangent_response
from neuron_sim.solver.tgs.tgs_tangent_response.reference import tgs_tangent_response as reference
from tests.support.mujoco_reference import metrics

_SEGMENTS = json.loads((metrics.assets_dir() / "tolerances.json").read_text())["segments"]
_RULE = _SEGMENTS["constraint_contact_elliptic"]["*"]["efc_invweight"]


def _kernel_compare(inputs, matrix, active):
    expected, enabled = reference(**inputs)
    np.testing.assert_array_equal(active, enabled, strict=True)
    assert matrix.dtype == expected.dtype == np.float32 and matrix.shape == expected.shape
    np.testing.assert_array_equal(matrix[~enabled], 0)
    finite = np.isfinite(expected)
    np.testing.assert_array_equal(np.isfinite(matrix), finite)
    np.testing.assert_array_equal(matrix[~finite], expected[~finite])
    error = np.zeros(matrix.shape, np.float64)
    target = expected[finite].astype(np.float64)
    error[finite] = np.abs(matrix[finite] - target) / (np.abs(target) + 1)
    location = np.unravel_index(error.argmax(), error.shape)
    assert error.max() <= 16 * np.finfo(np.float32).eps, (error.max(), location)


def _kernel_check(inputs, group=1):
    import nki

    from neuron_sim.solver.tgs.tgs_tangent_response import kernel as response
    from tests.support import kernel_contract_checks as _testing

    with _testing.simulator_only(), patch.object(nki, "simulate", wraps=nki.simulate) as simulate:
        outputs = response.tgs_tangent_response(**inputs, G=group)
    nenv = len(inputs["valid"])
    assert simulate.call_count == (nenv + 128 * group - 1) // (128 * group)
    _kernel_compare(inputs, *outputs)
    return outputs


@pytest.mark.simulator
@pytest.mark.parametrize("case,expected", [
    ("center", [[3, 0], [0, 3]]),
    ("offset", [[10, -3], [-3, 6]]),
    ("fixed0", [[6, -2], [-2, 3]]),
    ("fixed1", [[4, -1], [-1, 3]]),
    ("fixed", [[0, 0], [0, 0]]),
    ("invalid", [[0, 0], [0, 0]]),
    ("rotation", [[7, -3], [-3, 3]]),
    ("translation", [[3, 0], [0, 3]]),
])
def test_kernel_closed_form(case, expected):
    mass = np.array([[[1, 2]]], np.float32)
    inertia = np.array([[[[2, 1, 0], [1, 3, 0], [0, 0, 4]], np.eye(3)]], np.float32)[None]
    arm = np.array([[[[0, 0, 1], [1, 2, 0]]]], np.float32)
    if case == "center":
        arm.fill(0)
    if case == "rotation":
        mass.fill(0)
    if case == "translation":
        inertia.fill(0)
    for side in range(2):
        if case in ("fixed", f"fixed{side}"):
            mass[..., side] = -0.
            inertia[..., side, :, :] = -0.
            arm[..., side, :] = [np.inf, -np.inf, np.nan]
    inputs = dict(inv_mass=mass, inv_inertia=inertia, arm=arm, tangent=np.eye(2, 3, dtype=np.float32)[None, None],
                  valid=np.array([[case != "invalid"]]))
    matrix, active = _kernel_check(inputs)
    assert active.item() == (case not in ("invalid", "fixed"))
    np.testing.assert_array_equal(matrix[0, 0], expected)


def _mixed(nenv):
    rng = np.random.default_rng(42)
    shape = (nenv, 6)
    quat = rng.standard_normal((*shape, 4))
    frame = quat_to_mat(quat / np.linalg.norm(quat, axis=-1, keepdims=True)).astype(np.float32)
    mass = rng.uniform(0.1, 1, (*shape, 2)).astype(np.float32)
    factor = rng.uniform(-0.4, 0.4, (*shape, 2, 3, 3)).astype(np.float32)
    inertia = factor @ factor.swapaxes(-1, -2) + np.eye(3, dtype=np.float32)
    arm = rng.uniform(-1, 1, (*shape, 2, 3)).astype(np.float32) @ frame
    pattern = np.indices(shape).sum(axis=0) % 6
    fixed = np.stack((pattern < 2, pattern % 2 == 0), axis=-1)
    mass[fixed] = 0
    inertia[fixed] = 0
    arm[fixed] = np.nan
    valid = pattern != 5
    tangent = frame[..., :2, :]
    for field in (mass, inertia, arm, tangent):
        field[~valid] = np.inf
    return dict(inv_mass=mass, inv_inertia=inertia, arm=arm, tangent=tangent, valid=valid)


@pytest.mark.simulator
@pytest.mark.parametrize("nenv,group", [(1, 1), (7, 1), (129, 1), (129, 2)])
def test_swap_tangents(nenv, group):
    inputs = _mixed(nenv)
    with np.errstate(invalid="raise", over="raise"):
        matrix, active = _kernel_check(inputs, group)
        inputs["tangent"] = inputs["tangent"][..., ::-1, :]
        swapped, enabled = _kernel_check(inputs, group)
    assert np.any(np.abs(matrix[..., 0, 1]) > 0.1)
    np.testing.assert_array_equal(swapped, matrix[..., ::-1, ::-1])
    np.testing.assert_array_equal(enabled, active)


@pytest.mark.simulator
@pytest.mark.parametrize("field", ["inv_inertia", "arm"])
def test_reuse_tail(field):
    from neuron_sim.solver.tgs.tgs_tangent_response import kernel as response

    inputs = _mixed(129)
    kernel = response.build(nslot=6)
    with (patch.object(response, "build", return_value=kernel),
          patch.object(kernel, "simulate_batch", wraps=kernel.simulate_batch) as batches):
        before, active = _kernel_check(inputs)
        inputs[field][-1, 0, 0] *= 2
        after, enabled = _kernel_check(inputs)
    assert batches.call_count == 4
    np.testing.assert_array_equal(enabled, active)
    np.testing.assert_array_equal(np.argwhere(np.any(before != after, axis=(-1, -2))), [[128, 0]])


@pytest.mark.simulator
def test_physical_active_without_projected_response():
    from neuron_sim.solver.tgs.tgs_tangent_response import kernel as response
    from tests.support import kernel_contract_checks as _testing

    inputs = _mixed(7)
    inputs["inv_mass"].fill(-0.)
    inputs["inv_inertia"].fill(0.)
    inputs["inv_inertia"][..., 1, 2, 2] = 1
    inputs["arm"].fill(0.)
    inputs["inv_inertia"][0, 0] = -0.
    with _testing.simulator_only():
        kernel = response.build(nslot=6)
        args, = kernel.batches(SimpleNamespace(nenv=7, **inputs))
        matrix, active = kernel.simulate_batch(*args)
    assert matrix.shape == (128, 1, 6, 4) and matrix.dtype == np.float32
    np.testing.assert_array_equal(matrix, 0)
    expected = reference(**inputs)[1].astype(np.int32)
    np.testing.assert_array_equal(active[:7], expected[:, None, :, None], strict=True)


@pytest.mark.simulator
def test_nonfinite_locations():
    inputs = _mixed(7)
    inputs["inv_mass"][0, 3, 0] = np.inf
    inputs["inv_inertia"][3, 0, 1, 1, 2] = np.nan
    inputs["arm"][5, 4, 0, 2] = -np.inf
    with np.errstate(invalid="ignore"):
        matrix, _ = _kernel_check(inputs)
    np.testing.assert_array_equal(np.flatnonzero(~np.isfinite(matrix).all(axis=(1, 2, 3))), [0, 3, 5])


@pytest.mark.simulator
@pytest.mark.parametrize("shape", [(0, 6), (7, 0)])
def test_empty(shape):
    import nki

    from neuron_sim.solver.tgs.tgs_tangent_response import kernel as response

    inputs = {name: value[:, :shape[1]] for name, value in _mixed(shape[0]).items()}
    with patch.object(nki, "simulate", side_effect=AssertionError("empty launch")):
        outputs = response.tgs_tangent_response(**inputs)
    for actual, expected in zip(outputs, reference(**inputs), strict=True):
        np.testing.assert_array_equal(actual, expected, strict=True)


@pytest.mark.compiled
def test_compiled_batch(tmp_path, monkeypatch):
    monkeypatch.setenv("NEURON_PLATFORM_TARGET_OVERRIDE", "trn2")
    monkeypatch.setenv("NEURON_LOGICAL_NC_CONFIG", "1")
    from neuron_sim.runtime import conv as _conv
    from neuron_sim.solver.tgs.tgs_tangent_response import kernel as response
    from tests.support import compiled

    inputs = _mixed(128)
    kernel = response.build(nslot=6)
    assert 0 < kernel.sbuf_peak <= _conv.CAPACITY
    assert kernel.instructions["DMA"] == 7
    args, = kernel.batches(SimpleNamespace(nenv=128, **inputs))
    neff, outputs = compiled.compile_trn2(kernel.function, *args, artifacts_dir=str(tmp_path), simulate_compiled=True)
    assert Path(neff).stat().st_size > 0
    matrix, active = outputs
    np.testing.assert_array_equal(active.reshape(128, 6), reference(**inputs)[1].astype(np.int32), strict=True)
    _kernel_compare(inputs, matrix.reshape(128, 6, 2, 2), active.reshape(128, 6).astype(bool))


NSLOT = 10


def _frames(nenv):
    rng = np.random.default_rng(213)
    shape = (nenv, NSLOT)
    mass = rng.uniform(0.1, 1, (*shape, 2)).astype(np.float32)
    factor = rng.uniform(-0.4, 0.4, (*shape, 2, 3, 3)).astype(np.float32)
    inertia = factor @ factor.swapaxes(-1, -2) + np.eye(3, dtype=np.float32)
    arm = rng.uniform(-1, 1, (*shape, 2, 3)).astype(np.float32)
    tangent = np.broadcast_to(np.eye(2, 3, dtype=np.float32), (*shape, 2, 3)).copy()
    basis, _ = np.linalg.qr(rng.standard_normal((nenv, 4, 3, 3)))
    tangent[:, 1:5] = basis[:, :, :2]
    valid = np.ones(shape, bool)
    valid[:, 4] = False
    arm[:, 0] = [[0, 0, 1], [0, 0, 0]]
    inertia[:, 0, 0] = [[2, 0.5, 0], [0.5, 3, 0], [0, 0, 1]]
    for side in range(2):
        slot = 5 + side
        mass[:, slot] = inertia[:, slot] = 0
        mass[:, slot, 1 - side] = 1
        inertia[:, slot, 1 - side] = [[2, -0.5, 0], [-0.5, 3, 0], [0, 0, 1]]
        arm[:, slot, side] = [np.inf, -np.inf, np.nan]
        arm[:, slot, 1 - side] = [0, 0, 1]
    mass[:, 7:9] = inertia[:, 7:9] = -0.0
    inertia[:, 8, 1, 2, 2] = 1
    arm[:, 8] = 0
    mass[0, 9, 0] = np.inf
    arm[-1, 9, 1, 0] = np.nan
    first = dict(inv_mass=mass, inv_inertia=inertia, arm=arm, tangent=tangent, valid=valid)
    second = {name: value.copy() for name, value in first.items()}
    second["inv_inertia"][:, 0, 0, (0, 1), (1, 0)] = 0.25
    second["arm"][:, 1, 1] += [0.5, -0.25, 1]
    second["tangent"][:, 2] = tangent[:, 2, ::-1]
    second["valid"][:, 3:5] = [False, True]
    return first, second


def _compiled_compare(matrix, active, expected):
    target, enabled = expected
    np.testing.assert_array_equal(active, enabled.astype(np.int32), strict=True)
    assert matrix.shape == target.shape and matrix.dtype == target.dtype == np.float32
    np.testing.assert_array_equal(matrix[~enabled], 0)
    np.testing.assert_array_equal(matrix[:, 5:9], target[:, 5:9])
    finite = np.isfinite(target)
    np.testing.assert_array_equal(np.isfinite(matrix), finite)
    np.testing.assert_array_equal(matrix[~finite], target[~finite])
    ratio = np.zeros(target.shape, np.float64)
    values = target[finite].astype(np.float64)
    ratio[finite] = abs(matrix[finite] - values) / (abs(values) + 1)
    location = tuple(map(int, np.unravel_index(ratio.argmax(), ratio.shape)))
    assert ratio.max() <= 16 * np.finfo(np.float32).eps, ("response", location, ratio.max())
    return float(ratio.max()), location


@pytest.fixture(scope="module", params=[1, 7, 129])
def frames(request, tmp_path_factory):
    nenv = request.param
    with pytest.MonkeyPatch.context() as patch:
        patch.setenv("NEURON_PLATFORM_TARGET_OVERRIDE", "trn2")
        patch.setenv("NEURON_LOGICAL_NC_CONFIG", "1")
        from neuron_sim.runtime import conv as _conv
        from neuron_sim.solver.tgs.tgs_tangent_response.kernel import build
        from tests.support import compiled

        kernel = build(G=1, nslot=NSLOT)
        assert kernel.shapes == tuple((128, 1, NSLOT, width) for width in (2, 18, 6, 6, 1))
        assert kernel.dtypes == (np.float32,) * 4 + (np.int32,)
        assert kernel.writes == ("response", "active")
        assert 0 < kernel.sbuf_peak <= _conv.CAPACITY
        results = []
        for frame, inputs in enumerate(_frames(nenv)):
            with np.errstate(invalid="ignore"):
                expected = reference(**inputs)
            batches = []
            for index, args in enumerate(kernel.batches(SimpleNamespace(nenv=nenv, **inputs))):
                folder = tmp_path_factory.mktemp(f"frames-{nenv}-{frame}-{index}")
                neff, outputs = compiled.compile_trn2(
                    kernel.function, *args, artifacts_dir=str(folder), simulate_compiled=True
                )
                size = Path(neff).stat().st_size
                counts = compiled.instruction_counts(folder)
                assert size > 0 and counts["TENSOR_TENSOR"] > 0 and counts["COPY_PREDICATED"] > 0
                response, active = outputs
                assert response.shape == (128, 1, NSLOT, 4) and response.dtype == np.float32
                assert active.shape == (128, 1, NSLOT, 1) and active.dtype == np.int32
                batches.append((response.reshape(128, NSLOT, 2, 2), active[:, 0, :, 0]))
            assert len(batches) == (nenv + 127) // 128
            matrix, active = (np.concatenate(parts) for parts in zip(*batches, strict=True))
            rows = np.arange(len(matrix))
            rows[nenv:] = 0
            _compiled_compare(matrix, active, tuple(field[rows] for field in expected))
            results.append((matrix[:nenv], active[:nenv], expected))
    return results


@pytest.mark.compiled
def test_frame_changes(frames):
    (before, old_active, _), (after, active, _) = frames
    for matrix in (before, after):
        assert np.all(matrix[:, 0, 0, 1] < 0) and np.all(matrix[:, 5, 0, 1] > 0)
    assert np.all(before[:, 0, 0, 1] != after[:, 0, 0, 1])
    assert np.all(np.any(before[:, 1] != after[:, 1], axis=(1, 2)))
    np.testing.assert_array_equal(after[:, 2], before[:, 2, ::-1, ::-1])
    np.testing.assert_array_equal(active[:, 3:5], 1 - old_active[:, 3:5])
    np.testing.assert_array_equal(active[:, 8], 1)
    np.testing.assert_array_equal(after[:, 8], 0)


@pytest.mark.compiled
@pytest.mark.parametrize("fault", ["zero_cross", "swap_diagonal", "stale"])
def test_reject_tail_fault(frames, fault):
    (before, _, _), (after, active, expected) = frames
    corrupted = after.copy()
    tail = corrupted[-1, 0]
    if fault == "zero_cross":
        tail[0, 1] = tail[1, 0] = 0
    elif fault == "swap_diagonal":
        tail[0, 0], tail[1, 1] = tail[1, 1], tail[0, 0]
    else:
        corrupted[-1, :3] = before[-1, :3]
    with pytest.raises(AssertionError, match="response"):
        _compiled_compare(corrupted, active, expected)


def _close(actual, expected):
    error = np.abs(actual - expected) / (np.abs(expected) + _RULE["floor"])
    assert np.all(error <= _RULE[actual.dtype.name]), error.max()


def _reference_check(inv_mass, inv_inertia, arm, tangent, valid, expected_active):
    with np.errstate(all="raise"):
        matrix, active = tgs_tangent_response(inv_mass, inv_inertia, arm, tangent, valid)
    assert matrix.shape == (*valid.shape, 2, 2)
    assert matrix.dtype == arm.dtype
    np.testing.assert_array_equal(active, expected_active, strict=True)
    np.testing.assert_array_equal(matrix[~active], 0)
    _close(matrix, matrix.swapaxes(-1, -2))
    assert np.all(np.linalg.eigvalsh(matrix[active]) > 0)

    rest = np.zeros_like(arm)
    unit = np.ones(valid.shape, dtype=arm.dtype)
    for column in range(2):
        linear, angular = tgs_apply_normal_impulse(
            rest, rest, inv_mass, inv_inertia, arm, tangent[..., column, :], unit, valid
        )
        for row in range(2):
            speed = tgs_normal_velocity(linear, angular, arm, tangent[..., row, :], valid)
            _close(matrix[..., row, column], speed)
    return matrix


@pytest.mark.parametrize("dtype", [np.float64, np.float32])
@pytest.mark.parametrize(
    "case,expected",
    [
        ("center", [[3, 0], [0, 3]]),
        ("offset", [[10, -3], [-3, 6]]),
        ("static0", [[6, -2], [-2, 3]]),
        ("static1", [[4, -1], [-1, 3]]),
        ("both_static", [[0, 0], [0, 0]]),
        ("invalid", [[0, 0], [0, 0]]),
    ],
)
def test_reference_closed_form(dtype, case, expected):
    inv_mass = np.array([[[1, 2]]], dtype=dtype)
    inv_inertia = np.array([[[[2, 1, 0], [1, 3, 0], [0, 0, 4]], np.eye(3)]], dtype=dtype)[None]
    arm = np.array([[[[0, 0, 1], [1, 2, 0]]]], dtype=dtype)
    tangent = np.eye(2, 3, dtype=dtype)[None, None]
    if case == "center":
        arm.fill(0)
    for side in range(2):
        if case in (f"static{side}", "both_static"):
            inv_mass[..., side] = 0
            inv_inertia[..., side, :, :] = 0
    valid = np.array([[case != "invalid"]])
    matrix = _reference_check(inv_mass, inv_inertia, arm, tangent, valid, valid & (case != "both_static"))
    np.testing.assert_array_equal(matrix[0, 0], expected)


@pytest.mark.parametrize("dtype", [np.float64, np.float32])
@pytest.mark.parametrize("nenv,nslot", [(1, 0), (1, 5), (7, 6), (129, 6)])
def test_batch_replay_and_basis(dtype, nenv, nslot):
    rng = np.random.default_rng(42)
    shape = (nenv, nslot)

    def rotation():
        quat = rng.standard_normal((*shape, 4))
        return quat_to_mat(quat / np.linalg.norm(quat, axis=-1, keepdims=True)).astype(dtype)

    frame = rotation()
    tangent = frame[..., :2, :]
    local = rng.uniform(1, 2, (*shape, 2, 3))
    local[..., 2] = rng.uniform(-0.5, 0.5, (*shape, 2))
    arm = local.astype(dtype) @ frame
    inv_mass = rng.uniform(0.1, 1, (*shape, 2)).astype(dtype)
    factor = rng.uniform(-0.3, 0.3, (*shape, 2, 3, 3)).astype(dtype)
    inv_inertia = factor @ factor.swapaxes(-1, -2) + np.eye(3, dtype=dtype)
    pattern = np.indices(shape).sum(axis=0) % 6
    valid = pattern != 5
    fixed = np.stack((pattern < 2, pattern % 2 == 0), axis=-1)
    inv_mass[fixed] = 0
    inv_inertia[fixed] = 0
    for field in (arm, tangent, inv_mass, inv_inertia):
        field[~valid] = np.nan
    active = valid & (pattern != 0)
    matrix = _reference_check(inv_mass, inv_inertia, arm, tangent, valid, active)
    if nslot:
        assert np.any(matrix[..., 0, 1] != 0)
    swapped = _reference_check(inv_mass, inv_inertia, arm, tangent[..., ::-1, :], valid, active)
    _close(swapped, matrix[..., ::-1, ::-1])

    rotate = rotation()
    transpose = rotate.swapaxes(-1, -2)
    world = rotate[..., None, :, :] @ inv_inertia @ transpose[..., None, :, :]
    rotated = _reference_check(inv_mass, world, arm @ transpose, tangent @ transpose, valid, active)
    _close(rotated, matrix)
