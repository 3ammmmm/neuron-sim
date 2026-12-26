"""Signed increments on the reference pair layout.

The compiled cases cover pair velocities, signed releases and tail isolation.
The reference cases cover closed forms, the pair response and inactive padding.
"""

from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pytest

from neuron_sim.solver.tgs.tgs_apply_normal_impulse.reference import tgs_apply_normal_impulse
from neuron_sim.solver.tgs.tgs_apply_normal_impulse.reference import tgs_apply_normal_impulse as reference
from neuron_sim.solver.tgs.tgs_normal_impulse.reference import tgs_normal_impulse
from neuron_sim.solver.tgs.tgs_normal_mass.reference import tgs_normal_mass
from neuron_sim.solver.tgs.tgs_normal_velocity.reference import tgs_normal_velocity


def _mixed(nenv):
    rng = np.random.default_rng(110)
    shape = (nenv, 7)

    def sample(*tail):
        return rng.standard_normal((*shape, *tail), dtype=np.float32)

    normal = sample(3)
    normal /= np.linalg.norm(normal, axis=-1, keepdims=True)
    factor = sample(2, 3, 3)
    inertia = factor @ factor.swapaxes(-1, -2) + np.eye(3, dtype=np.float32)
    mass = rng.uniform(0.1, 2, (*shape, 2)).astype(np.float32)
    mass[:, 1, 0] = inertia[:, 1, 0] = 0
    mass[:, 2, 1] = inertia[:, 2, 1] = 0
    mass[:, 3] = inertia[:, 3] = -0.
    mass[:, 4, 0] = inertia[:, 4, 1] = 0
    delta = sample()
    delta[:, 0] = -abs(delta[:, 0]) - 0.5
    delta[:, 5] = -0.
    valid = np.ones(shape, bool)
    valid[1::2, 2] = valid[:, 6] = False
    return dict(linear=sample(2, 3), angular=sample(2, 3), inv_mass=mass, inv_inertia=inertia,
                arm=sample(2, 3), normal=normal, delta_impulse=delta, valid=valid)


def _compare(inputs, outputs):
    expected = reference(**inputs)
    inactive = ~inputs["valid"] | (inputs["delta_impulse"] == 0)
    static = (inputs["inv_mass"] == 0) & (inputs["inv_inertia"] == 0).all(axis=(-2, -1))
    preserve = inactive[..., None] | static
    for name, actual, target in zip(("linear", "angular"), outputs, expected, strict=True):
        assert actual.dtype == target.dtype == np.float32
        assert actual.shape == target.shape
        assert actual[preserve].tobytes() == inputs[name][preserve].tobytes()
        finite = np.isfinite(target)
        np.testing.assert_array_equal(np.isfinite(actual), finite)
        np.testing.assert_array_equal(actual[~finite], target[~finite])
        ratio = np.zeros(target.shape, np.float64)
        values = target[finite].astype(np.float64)
        ratio[finite] = abs(actual[finite] - values) / (abs(values) + 1)
        location = tuple(map(int, np.unravel_index(ratio.argmax(), ratio.shape)))
        assert ratio.max() <= 16 * np.finfo(np.float32).eps, (name, location, ratio.max())


def _run(kernel, inputs):
    import nki

    from tests.support import kernel_contract_checks as _testing

    nenv, nslot = inputs["valid"].shape
    data = SimpleNamespace(nenv=nenv, **inputs)
    with _testing.simulator_only(), patch.object(nki, "simulate", wraps=nki.simulate) as launches:
        batches = [kernel.simulate_batch(*args) for args in kernel.batches(data)]
    assert launches.call_count == len(batches) == (nenv + 127) // 128
    outputs = tuple(np.concatenate(parts).reshape(-1, nslot, 2, 3)[:nenv] for parts in zip(*batches, strict=True))
    _compare(inputs, outputs)
    return outputs


@pytest.mark.simulator
@pytest.mark.parametrize("nenv", [1, 7, 129])
def test_exchange(nenv):
    from neuron_sim.solver.tgs.tgs_apply_normal_impulse import kernel as apply

    inputs = _mixed(nenv)
    kernel = apply.build(nslot=7)
    before = _run(kernel, inputs)
    for name in ("linear", "angular", "inv_mass", "inv_inertia", "arm"):
        inputs[name] = inputs[name][:, :, ::-1]
    inputs["normal"] = -inputs["normal"]
    for actual, original in zip(_run(kernel, inputs), before, strict=True):
        np.testing.assert_array_equal(actual, original[:, :, ::-1])


@pytest.mark.simulator
@pytest.mark.parametrize("nenv", [1, 7, 129])
def test_runtime_tail(nenv):
    from neuron_sim.solver.tgs.tgs_apply_normal_impulse import kernel as apply

    inputs = _mixed(nenv)
    kernel = apply.build(nslot=7)
    before = _run(kernel, inputs)
    inputs["arm"][-1, 0] = 0
    inputs["delta_impulse"][-1, 0] = 2
    after = _run(kernel, inputs)
    for original, actual in zip(before, after, strict=True):
        np.testing.assert_array_equal(actual[:-1], original[:-1])
        np.testing.assert_array_equal(actual[-1, 1:], original[-1, 1:])
        assert np.all(np.any(actual[-1, 0] != original[-1, 0], axis=-1))
    np.testing.assert_array_equal(after[1][-1, 0], inputs["angular"][-1, 0])


@pytest.mark.simulator
@pytest.mark.parametrize("nenv", [1, 7, 129])
def test_kernel_inactive_padding(nenv):
    from neuron_sim.solver.tgs.tgs_apply_normal_impulse import kernel as apply

    inputs = _mixed(nenv)
    for name in ("inv_mass", "inv_inertia", "normal", "arm"):
        inputs[name][:, 5:] = np.inf
    inputs["delta_impulse"][:, 6] = np.nan
    inputs["arm"][:, 1, 0] = np.inf
    inputs["linear"][:, 1, 0] = -0.
    inputs["linear"][:, 2, 1] = -0.
    inputs["angular"][:, 3] = -0.
    inputs["linear"][-1, 6, 0] = [np.inf, -np.inf, np.nan]
    with np.errstate(invalid="raise", over="raise"):
        _run(apply.build(nslot=7), inputs)


@pytest.mark.simulator
@pytest.mark.parametrize("nenv", [1, 7, 129])
def test_kernel_two_rounds(nenv):
    from neuron_sim.solver.tgs.tgs_apply_normal_impulse import kernel as apply

    inputs = _mixed(nenv)
    inputs["valid"][:] = True
    inputs["linear"][:] = inputs["angular"][:] = 0
    inputs["normal"][:] = [1, 0, 0]
    inputs["arm"][:] = [[0, 1, 0], [0, -1, 0]]
    inputs["inv_mass"][:] = 1
    inputs["inv_inertia"][:] = np.eye(3, dtype=np.float32)
    old = np.full_like(inputs["delta_impulse"], 3)
    mass = np.full_like(old, 0.25)
    kernel = apply.build(nslot=7)
    for current, target, net in [(0, 8, 2), (8, 4, 1)]:
        old, change = tgs_normal_impulse(np.full_like(old, current), np.full_like(old, target),
                                        mass, old, inputs["valid"])
        inputs["delta_impulse"] = change
        linear, angular = _run(kernel, inputs)
        np.testing.assert_array_equal(linear[..., 0], np.broadcast_to([-net, net], linear[..., 0].shape))
        np.testing.assert_array_equal(angular[..., 2], net)
        inputs.update(linear=linear, angular=angular)


@pytest.mark.simulator
def test_nonfinite_isolation():
    from neuron_sim.solver.tgs.tgs_apply_normal_impulse import kernel as apply

    inputs = _mixed(129)
    inputs["delta_impulse"][128, 0] = np.nan
    inputs["linear"][0, 0, 1, 1] = np.inf
    inputs["angular"][7, 0, 0, 2] = -np.inf
    _run(apply.build(nslot=7), inputs)


@pytest.mark.simulator
def test_standalone():
    from neuron_sim.solver.tgs.tgs_apply_normal_impulse import kernel as apply
    from tests.support import kernel_contract_checks as _testing

    inputs = _mixed(129)
    with _testing.simulator_only():
        outputs = apply.tgs_apply_normal_impulse(**inputs)
    _compare(inputs, outputs)
    empty = {name: value[:, :0] for name, value in inputs.items()}
    for actual, target in zip(apply.tgs_apply_normal_impulse(**empty), reference(**empty), strict=True):
        np.testing.assert_array_equal(actual, target, strict=True)


@pytest.mark.compiled
def test_compiled_batch(tmp_path, monkeypatch):
    monkeypatch.setenv("NEURON_PLATFORM_TARGET_OVERRIDE", "trn2")
    monkeypatch.setenv("NEURON_LOGICAL_NC_CONFIG", "1")
    from neuron_sim.runtime import conv as _conv
    from neuron_sim.solver.tgs.tgs_apply_normal_impulse import kernel as apply
    from tests.support import compiled

    inputs = _mixed(128)
    kernel = apply.build(nslot=7)
    assert 0 < kernel.sbuf_peak <= _conv.CAPACITY
    assert kernel.instructions["DMA"] == 10
    args, = kernel.batches(SimpleNamespace(nenv=128, **inputs))
    neff, outputs = compiled.compile_trn2(kernel.function, *args, artifacts_dir=str(tmp_path), simulate_compiled=True)
    assert Path(neff).stat().st_size > 0
    _compare(inputs, tuple(value.reshape(128, 7, 2, 3) for value in outputs))


@pytest.fixture
def run(tmp_path, monkeypatch):
    monkeypatch.setenv("NEURON_PLATFORM_TARGET_OVERRIDE", "trn2")
    monkeypatch.setenv("NEURON_LOGICAL_NC_CONFIG", "1")
    from neuron_sim.runtime import conv as _conv
    from neuron_sim.solver.tgs.tgs_apply_normal_impulse import kernel as apply
    from tests.support import compiled

    kernel = apply.build(G=1, nslot=7)
    assert kernel.reads == ("linear", "angular", "inv_mass", "inv_inertia", "arm", "normal", "delta_impulse", "valid")
    assert kernel.writes == ("linear", "angular")
    assert kernel.shapes == tuple((128, 1, 7, width) for width in (6, 6, 2, 18, 6, 3, 1, 1))
    assert kernel.dtypes == (np.float32,) * 7 + (np.int32,)
    assert 0 < kernel.sbuf_peak <= _conv.CAPACITY

    def run_compiled(inputs, stage):
        nenv = len(inputs["valid"])
        expected = reference(**inputs)
        batches = []
        for index, args in enumerate(kernel.batches(SimpleNamespace(nenv=nenv, **inputs))):
            folder = tmp_path / f"{stage}-{index}"
            folder.mkdir()
            rows = np.arange(128) + 128 * index
            rows[rows >= nenv] = 0
            np.testing.assert_array_equal(args[-1][:, 0, :, 0], inputs["valid"][rows].astype(np.int32), strict=True)
            neff, outputs = compiled.compile_trn2(kernel.function, *args, artifacts_dir=str(folder),
                                                  simulate_compiled=True)
            size = Path(neff).stat().st_size
            counts = compiled.instruction_counts(folder)
            assert size > 0 and counts["TENSOR_TENSOR"] > 0 and counts["COPY_PREDICATED"] > 0
            assert len(outputs) == 2
            for output in outputs:
                assert output.shape == (128, 1, 7, 6) and output.dtype == np.float32
            batches.append(outputs)
        assert len(batches) == (nenv + 127) // 128
        results = tuple(np.concatenate(parts)[:nenv].reshape(nenv, 7, 2, 3) for parts in zip(*batches, strict=True))
        _check(inputs, results, expected)
        return results

    return run_compiled


def _inputs(nenv):
    rng = np.random.default_rng(210)
    shape = (nenv, 7)

    def sample(*tail):
        return rng.standard_normal((*shape, *tail), dtype=np.float32)

    normal = sample(3)
    normal /= np.linalg.norm(normal, axis=-1, keepdims=True)
    basis = sample(2, 3, 3)
    inertia = basis @ basis.swapaxes(-1, -2) + np.eye(3, dtype=np.float32)
    mass = rng.uniform(0.25, 1.5, (*shape, 2)).astype(np.float32)
    mass[:, 1, 0] = inertia[:, 1, 0] = 0
    mass[:, 2, 1] = inertia[:, 2, 1] = 0
    arm = sample(2, 3)
    arm[:, 3] = 0
    delta = rng.uniform(0.5, 2, shape).astype(np.float32)
    delta[:, 4] *= -1
    delta[:, 5] = -0.0
    valid = np.ones(shape, bool)
    valid[:, 6] = False
    valid[1::2, 3] = False
    return dict(linear=sample(2, 3), angular=sample(2, 3), inv_mass=mass, inv_inertia=inertia,
                arm=arm, normal=normal, delta_impulse=delta, valid=valid)


def _check(inputs, results, expected):
    inactive = ~inputs["valid"] | (inputs["delta_impulse"] == 0)
    fixed = (inputs["inv_mass"] == 0) & (inputs["inv_inertia"] == 0).all(axis=(-2, -1))
    for name, actual, target in zip(("linear", "angular"), results, expected, strict=True):
        assert actual.shape == target.shape and target.dtype == np.float32
        preserve = inactive[..., None] | fixed
        if name == "angular":
            preserve |= (inputs["arm"] == 0).all(axis=-1)
        np.testing.assert_array_equal(actual[preserve].view(np.uint32), inputs[name][preserve].view(np.uint32))
        finite = np.isfinite(target)
        np.testing.assert_array_equal(np.isfinite(actual), finite)
        np.testing.assert_array_equal(actual[~finite], target[~finite])
        ratio = np.zeros(target.shape, np.float64)
        values = target[finite].astype(np.float64)
        ratio[finite] = abs(actual[finite] - values) / (abs(values) + 1)
        location = tuple(map(int, np.unravel_index(ratio.argmax(), ratio.shape)))
        assert ratio.max() <= 16 * np.finfo(np.float32).eps, (name, location, ratio.max())


@pytest.mark.compiled
@pytest.mark.parametrize("nenv", [1, 7, 129])
def test_eccentric_and_release(run, nenv):
    inputs = _inputs(nenv)
    linear, angular = run(inputs, "mixed")
    for name, output in (("linear", linear), ("angular", angular)):
        assert np.all(np.any(output[:, (0, 4)] != inputs[name][:, (0, 4)], axis=-1))
    assert np.all(np.any(linear[:, 3] != inputs["linear"][:, 3], axis=-1) == inputs["valid"][:, 3, None])


@pytest.mark.compiled
@pytest.mark.parametrize("nenv", [1, 7, 129])
def test_continuous_update(run, nenv):
    inputs = _inputs(nenv)
    linear, angular = run(inputs, "first")
    delta = -0.375 * inputs["delta_impulse"]
    restarted = reference(**{**inputs, "delta_impulse": delta})
    second = run(dict(inputs, linear=linear, angular=angular, delta_impulse=delta), "release")
    for actual, stale, first in zip(second, restarted, (linear, angular), strict=True):
        assert np.all(np.any(actual[:, 0] != stale[:, 0], axis=-1))
        assert np.all(np.any(actual[:, 0] != first[:, 0], axis=-1))


@pytest.mark.compiled
@pytest.mark.parametrize("nenv", [1, 7, 129])
def test_nonfinite_and_masked(run, nenv):
    inputs = _inputs(nenv)
    inputs["linear"][:, 1, 0] = -0.0
    inputs["angular"][:, 2, 1] = -0.0
    inputs["arm"][:, 1, 0] = np.inf
    inputs["normal"][:, 5:] = np.inf
    inputs["delta_impulse"][:, 6] = np.nan
    inputs["linear"][0, 6, 1] = [np.nan, np.inf, -np.inf]
    inputs["delta_impulse"][-1, 0] = np.nan
    run(inputs, "nonfinite")


@pytest.mark.compiled
def test_tail_isolation(run):
    inputs = _inputs(129)
    linear, angular = run(inputs, "before")
    inputs["inv_inertia"][128, 0, 0] *= 2
    inputs["arm"][128, 0, 1] *= -1
    changed_linear, changed_angular = run(inputs, "after")
    np.testing.assert_array_equal(changed_linear, linear, strict=True)
    np.testing.assert_array_equal(changed_angular[:128], angular[:128], strict=True)
    np.testing.assert_array_equal(changed_angular[128, 1:], angular[128, 1:], strict=True)
    assert np.all(np.any(changed_angular[128, 0] != angular[128, 0], axis=-1))


@pytest.mark.parametrize("dtype", [np.float64, np.float32])
@pytest.mark.parametrize(
    "case", ["center", "offset", "static0", "static1", "both_static", "zero", "invalid", "release"]
)
def test_closed_form(dtype, case):
    linear = np.array([[[[1, 2, 3], [4, 5, 6]]]], dtype)
    angular = -linear
    normal = np.array([[[0, 0, 1]]], dtype)
    arm = np.array([[[[1, 2, 0], [-2, 1, 0]]]], dtype)
    inv_mass = np.array([[[0.5, 2]]], dtype)
    inertia = np.array([[[2, 1, 0], [1, 3, 1], [0, 1, 4]], [[4, -1, 1], [-1, 2, 0], [1, 0, 3]]], dtype)[None, None]
    translation = np.array([[0, 0, -0.5], [0, 0, 2]], dtype)
    rotation = np.array([[-3, 1, 1], [2, 3, 1]], dtype)
    if case == "center":
        arm.fill(0)
        rotation.fill(0)
    for side in (0, 1):
        if case in (f"static{side}", "both_static"):
            inv_mass[..., side] = 0
            inertia[:, :, side] = 0
            translation[side] = rotation[side] = 0
    change = {"zero": 0, "release": -0.5}.get(case, 2)
    applied = 0 if case == "invalid" else change
    expected = linear + applied * translation, angular + applied * rotation
    result = tgs_apply_normal_impulse(
        linear, angular, inv_mass, inertia, arm, normal, np.array([[change]], dtype), np.array([[case != "invalid"]])
    )
    for actual, want in zip(result, expected, strict=True):
        np.testing.assert_array_equal(actual, want, strict=True)


@pytest.mark.parametrize("dtype", [np.float64, np.float32])
@pytest.mark.parametrize("nenv,nslot", [(1, 4), (7, 4), (129, 4), (7, 0)])
def test_pair_and_response(dtype, nenv, nslot):
    rng = np.random.default_rng(1010)
    shape = (nenv, nslot)
    env, slot = np.indices(shape)

    def sample(*tail):
        return rng.integers(-4, 5, (*shape, *tail)).astype(dtype) / 2

    linear, angular, arm = sample(2, 3), sample(2, 3), sample(2, 3)
    linear[..., 0, 0] = env
    normal = np.eye(3, dtype=dtype)[(env + slot) % 3]
    inv_mass = abs(sample(2)) + 0.5
    factor = sample(2, 3, 3)
    inertia = factor @ factor.swapaxes(-1, -2) + np.eye(3, dtype=dtype)
    change = ((env + 3 * slot) % 7 - 3).astype(dtype) / 2
    valid = (env + slot) % 5 != 1
    expected_linear, expected_angular = linear.copy(), angular.copy()
    for index in np.ndindex(shape):
        if valid[index]:
            for side, sign in enumerate((-1, 1)):
                body = (*index, side)
                impulse = sign * change[index] * normal[index]
                expected_linear[body] += impulse * inv_mass[body]
                expected_angular[body] += inertia[body] @ np.cross(arm[body], impulse)

    before = tgs_normal_velocity(linear, angular, arm, normal, valid)
    response, _ = tgs_normal_mass(arm, np.zeros_like(arm), inv_mass, inertia, normal, valid)
    for order, direction in [(slice(None), normal), (slice(None, None, -1), -normal)]:
        result = tgs_apply_normal_impulse(
            linear[:, :, order], angular[:, :, order], inv_mass[:, :, order], inertia[:, :, order],
            arm[:, :, order], direction, change, valid,
        )
        for actual, expected in zip(result, (expected_linear, expected_angular), strict=True):
            np.testing.assert_array_equal(actual, expected[:, :, order], strict=True)
        after = tgs_normal_velocity(*result, arm[:, :, order], direction, valid)
        np.testing.assert_array_equal(after - before, response * change, strict=True)


@pytest.mark.parametrize("dtype", [np.float64, np.float32])
def test_reference_two_rounds(dtype):
    arm = np.array([[[[0, 1, 0], [0, -1, 0]]]], dtype)
    normal = np.array([[[1, 0, 0]]], dtype)
    inv_mass = np.ones((1, 1, 2), dtype)
    inertia = np.broadcast_to(np.eye(3, dtype=dtype), (1, 1, 2, 3, 3))
    valid = np.ones((1, 1), bool)
    _, mass = tgs_normal_mass(arm, np.zeros_like(arm), inv_mass, inertia, normal, valid)
    linear, angular = np.zeros_like(arm), np.zeros_like(arm)
    old = np.array([[3]], dtype)
    for target, increment, net in [(8, 2, 2), (4, -1, 1)]:
        velocity = tgs_normal_velocity(linear, angular, arm, normal, valid)
        old, change = tgs_normal_impulse(velocity, np.array([[target]], dtype), mass, old, valid)
        np.testing.assert_array_equal(change, np.array([[increment]], dtype), strict=True)
        linear, angular = tgs_apply_normal_impulse(linear, angular, inv_mass, inertia, arm, normal, change, valid)
        np.testing.assert_array_equal(linear, np.array([[[[-net, 0, 0], [net, 0, 0]]]], dtype), strict=True)
        np.testing.assert_array_equal(angular, np.array([[[[0, 0, net], [0, 0, net]]]], dtype), strict=True)


@pytest.mark.parametrize("dtype", [np.float64, np.float32])
def test_reference_inactive_padding(dtype):
    linear = np.arange(12, dtype=dtype).reshape(1, 2, 2, 3)
    angular = -linear
    inv_mass = np.full((1, 2, 2), np.inf, dtype)
    inertia = np.full((1, 2, 2, 3, 3), np.inf, dtype)
    arm = np.full_like(linear, np.inf)
    with np.errstate(invalid="raise"):
        result = tgs_apply_normal_impulse(
            linear, angular, inv_mass, inertia, arm, arm[:, :, 0], np.array([[np.nan, 0]], dtype),
            np.array([[False, True]]),
        )
    for actual, original in zip(result, (linear, angular), strict=True):
        assert actual.tobytes() == original.tobytes()
