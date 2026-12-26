"""Closed forms, recurrent batches and standalone TGS kernel execution of the normal impulse update.

The compiled cases run updates with feedback and isolated tail transitions.
"""

from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pytest

from neuron_sim.solver.tgs.tgs_normal_impulse.reference import tgs_normal_impulse
from neuron_sim.solver.tgs.tgs_normal_impulse.reference import tgs_normal_impulse as reference


def _simulate(*inputs):
    import nki

    from neuron_sim.solver.tgs.tgs_normal_impulse import kernel as tgs_normal_impulse
    from tests.support import kernel_contract_checks as _testing

    nenv, nslot = inputs[-1].shape
    with (
        _testing.simulator_only(),
        patch.object(nki, "simulate", wraps=nki.simulate) as launches,
        np.errstate(invalid="raise", over="raise"),
    ):
        outputs = tgs_normal_impulse.tgs_normal_impulse(*inputs)
    assert launches.call_count == (nenv + 127) // 128
    return outputs


def _compare(outputs, expected):
    for actual, target in zip(outputs, expected, strict=True):
        np.testing.assert_array_equal(actual, target, strict=True)


@pytest.mark.simulator
@pytest.mark.parametrize(
    "velocity,target,mass,old,valid,total,change",
    [
        pytest.param(-3, 1, 0.5, 0, True, 2, 2, id="closing"),
        pytest.param(3, 0, 2, 0, True, 0, 0, id="separating"),
        pytest.param(1, 2, 3, 1, True, 4, 3, id="below-target"),
        pytest.param(2, 1, 0.5, 3, True, 2.5, -0.5, id="partial-release"),
        pytest.param(4, 0, 2, 3, True, 0, -3, id="full-release"),
        pytest.param(2, -1, 0.5, 1.5, True, 0, -1.5, id="exact-zero"),
        pytest.param(0, 0, 2, 3, True, 3, 0, id="stationary"),
        pytest.param(-4, 2, 0, 3, True, 3, 0, id="no-response"),
        pytest.param(-4, 2, 1, 3, False, 0, 0, id="invalid"),
        pytest.param(0, 1, 1, 2**24, True, 2**24, 0, id="rounded-away"),
    ],
)
def test_kernel_closed_form(velocity, target, mass, old, valid, total, change):
    fields = [np.array([[value]], np.float32) for value in (velocity, target, mass, old)]
    outputs = _simulate(*fields, np.array([[valid]]))
    _compare(outputs, (np.array([[total]], np.float32), np.array([[change]], np.float32)))


def _mixed(nenv):
    env, slot = np.indices((nenv, 7))
    record = (env + slot) % 7
    scale = 1 + env.astype(np.float32) / 128
    target = (env - slot).astype(np.float32) / 8
    velocity = target + np.array([-4, 1, 4, 0, -6, 2, -2], np.float32)[record]
    mass = np.array([0.5, 0.5, 2, 2, 0, 1, 3], np.float32)[record] * scale
    old = np.array([0, 3, 3, 3, 3, 4, 1], np.float32)[record] * scale
    return velocity, target, mass, old, record != 5


@pytest.mark.simulator
@pytest.mark.parametrize("nenv", [1, 7, 129])
def test_kernel_two_rounds(nenv):
    velocity, target, mass, old, valid = _mixed(nenv)
    expected_old = old.copy()
    for current in (velocity, target + 1):
        expected_old, expected_change = reference(current, target, mass, expected_old, valid)
        old, change = _simulate(current, target, mass, old, valid)
        _compare((old, change), (expected_old, expected_change))


@pytest.mark.simulator
def test_tail_isolation():
    inputs = _mixed(129)
    before = _simulate(*inputs)
    inputs[1][128, 0] += 8
    after = _simulate(*inputs)
    _compare(after, reference(*inputs))
    for original, updated in zip(before, after, strict=True):
        np.testing.assert_array_equal(np.argwhere(original != updated), [[128, 0]])


@pytest.mark.simulator
def test_kernel_inactive_padding():
    velocity = np.array([[np.inf, np.inf, -1]], np.float32)
    target = np.array([[np.inf, np.inf, 1]], np.float32)
    mass = np.array([[0, np.nan, 2]], np.float32)
    old = np.array([[2, np.nan, 1]], np.float32)
    outputs = _simulate(velocity, target, mass, old, np.array([[True, False, True]]))
    _compare(outputs, (np.array([[2, 0, 5]], np.float32), np.array([[0, 0, 4]], np.float32)))


@pytest.mark.simulator
def test_empty_slots():
    from neuron_sim.solver.tgs.tgs_normal_impulse import kernel as tgs_normal_impulse

    inputs = tuple(field[:, :0] for field in _mixed(7))
    _compare(tgs_normal_impulse.tgs_normal_impulse(*inputs), reference(*inputs))


@pytest.mark.compiled
def test_compiled_batch(tmp_path):
    from neuron_sim.runtime import conv as _conv
    from neuron_sim.solver.tgs.tgs_normal_impulse import kernel as tgs_normal_impulse
    from tests.support import compiled

    compiler = compiled.fresh()
    inputs = _mixed(128)
    kernel = tgs_normal_impulse.build(nslot=7)
    assert 0 < kernel.sbuf_peak <= _conv.CAPACITY
    assert kernel.instructions["DMA"] == 7
    data = SimpleNamespace(nenv=128, **dict(zip(kernel.reads, inputs, strict=True)))
    args, = kernel.batches(data)
    neff, outputs = compiler.compile_trn2(kernel.function, *args, artifacts_dir=str(tmp_path), simulate_compiled=True)
    assert Path(neff).stat().st_size > 0
    _compare(tuple(field.reshape(128, 7) for field in outputs), reference(*inputs))


@pytest.fixture
def compiled_update(tmp_path, monkeypatch):
    monkeypatch.setenv("NEURON_PLATFORM_TARGET_OVERRIDE", "trn2")
    monkeypatch.setenv("NEURON_LOGICAL_NC_CONFIG", "1")
    from neuron_sim.runtime import conv as _conv
    from neuron_sim.solver.tgs.tgs_normal_impulse import kernel as tgs_normal_impulse
    from tests.support import compiled

    kernel = tgs_normal_impulse.build(nslot=7, G=1)
    assert 0 < kernel.sbuf_peak <= _conv.CAPACITY

    def run(label, velocity, target, mass, old, valid):
        nenv = len(valid)
        data = SimpleNamespace(nenv=nenv, normal_velocity=velocity, target_velocity=target,
                               effective_mass=mass, old_impulse=old, valid=valid)
        batches = []
        for index, args in enumerate(kernel.batches(data)):
            folder = tmp_path / f"{label}-{index}"
            folder.mkdir()
            neff, outputs = compiled.compile_trn2(kernel.function, *args, artifacts_dir=str(folder),
                                                  simulate_compiled=True)
            size = Path(neff).stat().st_size
            assert size > 0
            assert len(outputs) == 2
            assert all(field.shape == (128, 1, 7, 1) for field in outputs)
            batches.append(outputs)
        assert len(batches) == (nenv + 127) // 128
        actual = tuple(np.concatenate(parts)[:nenv, 0, :, 0] for parts in zip(*batches, strict=True))
        _compare(actual, reference(velocity, target, mass, old, valid))
        return actual

    return run


@pytest.mark.compiled
@pytest.mark.parametrize("nenv", [1, 7, 129])
@pytest.mark.parametrize("tail_step", [2, -1, -8], ids=["increase", "partial-release", "full-release"])
def test_compiled_feedback(compiled_update, nenv, tail_step):
    env, slot = np.indices((nenv, 7))
    scale = 1 + env.astype(np.float32) / 128
    velocity = (env - slot).astype(np.float32) / 8
    mass = scale * np.array([0.5, 2, 1, 0.5, 0, 3, 1], np.float32)
    old = scale * np.array([1, 0, 3, 1, 4, 2, 2], np.float32)
    valid = slot != 5
    first_target = velocity + np.array([4, 1, -1, -4, 3, 2, 2], np.float32)
    second_target = velocity + np.array([-1, -3, 2, 3, -2, 1, 0], np.float32)

    accumulated, first_change = compiled_update("first", velocity, first_target, mass, old, valid)
    second = compiled_update("second", velocity, second_target, mass, accumulated, valid)
    np.testing.assert_array_equal(first_change[0, :4], [2, 2, -1, -1])
    np.testing.assert_array_equal(second[0][0, :4], [2.5, 0, 4, 1.5])
    np.testing.assert_array_equal(second[1][0, :4], [-0.5, -2, 2, 1.5])

    changed_target = second_target.copy()
    changed_target[-1, -1] += tail_step
    changed = compiled_update("tail", velocity, changed_target, mass, accumulated, valid)
    for baseline, perturbed in zip(second, changed, strict=True):
        np.testing.assert_array_equal(np.argwhere(baseline != perturbed), [[nenv - 1, 6]])


@pytest.mark.parametrize("dtype", [np.float64, np.float32])
@pytest.mark.parametrize(
    "velocity,target,mass,old,valid,total,change",
    [
        pytest.param(-3, 1, 0.5, 0, True, 2, 2, id="closing"),
        pytest.param(3, 0, 2, 0, True, 0, 0, id="separating"),
        pytest.param(1, 2, 3, 1, True, 4, 3, id="below-target"),
        pytest.param(2, 1, 0.5, 3, True, 2.5, -0.5, id="partial-release"),
        pytest.param(4, 0, 2, 3, True, 0, -3, id="full-release"),
        pytest.param(2, -1, 0.5, 1.5, True, 0, -1.5, id="exact-zero"),
        pytest.param(0, 0, 2, 3, True, 3, 0, id="stationary"),
        pytest.param(-4, 2, 0, 3, True, 3, 0, id="no-response"),
        pytest.param(-4, 2, 1, 3, False, 0, 0, id="invalid"),
    ],
)
def test_reference_closed_form(dtype, velocity, target, mass, old, valid, total, change):
    inputs = [np.array([[value]], dtype) for value in (velocity, target, mass, old)]
    result = tgs_normal_impulse(*inputs, np.array([[valid]]))
    for actual, expected in zip(result, (total, change), strict=True):
        np.testing.assert_array_equal(actual, np.array([[expected]], dtype), strict=True)


def _project(velocity, target, mass, old, valid):
    total = np.zeros_like(old)
    change = np.zeros_like(old)
    for slot in np.ndindex(valid.shape):
        if valid[slot]:
            previous = float(old[slot])
            correction = float(mass[slot]) * (float(target[slot]) - float(velocity[slot]))
            change[slot] = max(-previous, correction)
            total[slot] = previous + change[slot]
    return total, change


@pytest.mark.parametrize("dtype", [np.float64, np.float32])
@pytest.mark.parametrize("nenv,nslot", [(1, 5), (7, 5), (129, 5), (7, 0)])
def test_reference_two_rounds(dtype, nenv, nslot):
    env, slot = np.indices((nenv, nslot))
    valid = (env + slot) % 7 != 3
    mass = ((env + 2 * slot + 1) % 6).astype(dtype) / 4
    target = ((env + slot) % 5 - 1).astype(dtype) / 2
    old = (env + slot).astype(dtype) / 8
    reference = old.copy()
    for velocity in (-(env + slot + 1).astype(dtype) / 4, (env + 3 * slot + 1).astype(dtype) / 2):
        reference, expected_change = _project(velocity, target, mass, reference, valid)
        old, change = tgs_normal_impulse(velocity, target, mass, old, valid)
        np.testing.assert_array_equal(old, reference, strict=True)
        np.testing.assert_array_equal(change, expected_change, strict=True)


@pytest.mark.parametrize("dtype", [np.float64, np.float32])
def test_reference_inactive_padding(dtype):
    velocity = np.array([[np.inf, np.inf]], dtype)
    mass = np.array([[0, np.nan]], dtype)
    old = np.array([[2, np.nan]], dtype)
    with np.errstate(invalid="raise"):
        total, change = tgs_normal_impulse(velocity, velocity, mass, old, np.array([[True, False]]))
    np.testing.assert_array_equal(total, np.array([[2, 0]], dtype), strict=True)
    np.testing.assert_array_equal(change, np.zeros_like(old), strict=True)


@pytest.mark.simulator
def test_kernel_nan_velocity_matches_reference():
    """A diverged body gives a NaN normal velocity; the clamp at zero keeps the NaN, as np.maximum does."""
    velocity = np.array([[np.nan, -3, 4]], np.float32)
    target = np.array([[1, 1, 0]], np.float32)
    mass = np.array([[1, 0.5, 2]], np.float32)
    old = np.array([[2, 0, 3]], np.float32)
    valid = np.array([[True, True, True]])
    outputs = _simulate(velocity, target, mass, old, valid)
    expected = reference(velocity, target, mass, old, valid)
    assert np.isnan(expected[0][0, 0]) and np.isnan(expected[1][0, 0])
    _compare(outputs, expected)
    _compare(outputs, (np.array([[np.nan, 2, 0]], np.float32), np.array([[np.nan, 2, -3]], np.float32)))
