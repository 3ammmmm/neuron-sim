"""Check grouped mechanical power against independent scalar accounting, and check both physical execution paths
against the float32 transmission reference."""

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from neuron_sim.actuation.drives.drive_power import reference as drive_power
from neuron_sim.actuation.drives.drive_power.reference import PowerResult, run


def _reference_check(moment, qvel, candidate, slots, drive, regen, enabled=True):
    inputs = tuple(map(np.asarray, (moment, qvel, candidate, slots, drive, regen, enabled)))
    before = [value.copy() for value in inputs]
    with np.errstate(divide='raise', invalid='raise'):
        result = drive_power.run(*inputs)
    for value, original in zip(inputs, before, strict=True):
        np.testing.assert_array_equal(value, original)

    dtype = qvel.dtype
    nenv, _, nv = moment.shape
    enabled = np.broadcast_to(enabled, candidate.shape)
    shape = (nenv, len(slots))
    budgets = np.stack([np.broadcast_to(np.asarray(value, dtype), shape) for value in (drive, regen)])
    demand = np.zeros(budgets.shape)
    used = np.zeros_like(demand)
    velocity = np.zeros(candidate.shape)
    force = np.zeros_like(velocity)
    limited = np.zeros(candidate.shape, bool)
    speed_terms = np.zeros(moment.shape)
    load_terms = np.zeros(moment.shape)
    for env in range(nenv):
        for group, row in enumerate(slots):
            channels = []
            for motor in row:
                if motor == -1 or not enabled[env, motor]:
                    continue
                for dof in range(nv):
                    term = float(moment[env, motor, dof]) * float(qvel[env, dof])
                    speed_terms[env, motor, dof] = term
                    velocity[env, motor] += term
                power = velocity[env, motor] * float(candidate[env, motor])
                direction = int(power < 0)
                demand[direction, env, group] += abs(power)
                channels.append((motor, direction, power))
            for motor, direction, power in channels:
                key = direction, env, group
                applied = float(candidate[env, motor])
                if power != 0 and demand[key] > budgets[key]:
                    applied = applied * float(budgets[key]) / demand[key]
                    limited[env, motor] = True
                force[env, motor] = applied
                used[key] += abs(applied * velocity[env, motor])
                for dof in range(nv):
                    load_terms[env, motor, dof] = applied * float(moment[env, motor, dof])

    tolerance = 16 * np.finfo(dtype).eps
    near = np.abs(demand - budgets) < tolerance * (budgets.astype(float) + 1)
    assert near.sum() <= 0.01 * near.size
    for actual, expected in ((result.limited, limited), (result.drive_limited, demand[0] > budgets[0]),
                             (result.regen_limited, demand[1] > budgets[1])):
        np.testing.assert_array_equal(actual, expected, strict=True)
    ratios = []

    def compare(actual, expected, scale=None):
        assert actual.shape == expected.shape and actual.dtype == dtype
        if scale is None:
            scale = np.abs(expected)
        error = np.abs(actual.astype(float) - expected)
        ratios.append((error / (tolerance * (scale + 1))).max(initial=0))
        assert ratios[-1] <= 1
        np.testing.assert_array_equal(actual[scale == 0], 0)

    compare(result.actuator_velocity, velocity, np.abs(speed_terms).sum(axis=2))
    compare(result.actuator_force, force)
    compare(result.shaft_power, force * velocity)
    compare(result.drive_used, used[0])
    compare(result.regen_used, used[1])
    compare(result.qfrc_actuator, load_terms.sum(axis=1), np.abs(load_terms).sum(axis=1))
    np.testing.assert_array_equal(result.shaft_power, result.actuator_velocity * result.actuator_force)
    np.testing.assert_array_equal(result.actuator_force[~limited], force[~limited])
    return result


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('drive, regen', [(2, 1), (2, 10), (10, 1), (10, 10), (0, 0)])
def test_opposing_power(dtype, drive, regen):
    moment = np.array([[[1], [-1], [2], [-2]]], dtype)
    result = _reference_check(moment, np.array([[2]], dtype), np.array([[1, 2, 1.5, 1]], dtype), [[2, 1, 3, 0]],
                              drive, regen)
    assert result.drive_used.item() == min(8, drive)
    assert result.regen_used.item() == min(8, regen)
    assert result.qfrc_actuator.item() == (min(8, drive) - min(8, regen)) / 2


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_static_and_moving(dtype):
    moment = np.array([[[1, 2], [1, 0], [0, 1], [-1, 0]]], dtype)
    result = _reference_check(moment, np.array([[2, -1]], dtype), np.array([[-9, 3, 4, 0]], dtype), [[0, 1, 2, 3]],
                              0, 0)
    np.testing.assert_array_equal(result.actuator_force, [[-9, 0, 0, 0]])
    np.testing.assert_array_equal(result.qfrc_actuator, [[-9, -18]])


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_disabled_and_padding(dtype):
    moment = np.array([[[1], [np.nan], [np.nan]], [[np.nan], [np.nan], [np.nan]]], dtype)
    command = np.array([[6, np.nan, np.nan], [np.nan, np.nan, np.nan]], dtype)
    result = _reference_check(moment, np.ones((2, 1), dtype), command, [[-1, 1, -1, 0], [-1] * 4], [3, 7], [4, 2],
                              [[True, False, True], [False, False, True]])
    np.testing.assert_array_equal(result.drive_used, [[3, 0], [0, 0]])


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_runtime_budgets(dtype):
    moment = np.array([[[1], [2], [-1], [-2]]], dtype)
    inputs = moment, np.ones((1, 1), dtype), np.full((1, 4), 4, dtype), [[0, 3], [2, 1]]
    drive = np.array([2, 6], dtype)
    regen = np.array([5, 1], dtype)
    first = _reference_check(*inputs, drive, regen)
    drive[:] = [7, 3]
    regen[:] = [2, 6]
    second = _reference_check(*inputs, drive, regen)
    np.testing.assert_array_equal(first.actuator_force, [[2, 3, 1, 2.5]])
    np.testing.assert_array_equal(second.actuator_force, [[4, 1.5, 4, 1]])


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('nenv', [1, 7, 129])
def test_shared_dofs(dtype, nenv):
    rng = np.random.default_rng(37)
    moment = rng.uniform(-1, 1, (nenv, 7, 3)).astype(dtype)
    qvel = rng.uniform(-2, 2, (nenv, 3)).astype(dtype)
    candidate = rng.uniform(-4, 4, (nenv, 7)).astype(dtype)
    enabled = rng.random(candidate.shape) > 0.2
    drive = rng.uniform(0.5, 5, (nenv, 2)).astype(dtype)
    regen = rng.uniform(0.2, 3, (nenv, 2)).astype(dtype)
    if nenv == 129:
        qvel[0] = 0
        enabled[-1] = True
        moment[-1, :, :] = [1, 0, 0]
        qvel[-1] = [1, 0, 0]
        candidate[-1] = [1, -2, -1, 3, -2, 1, 1]
        drive[-1, 0] = 2
    result = _reference_check(moment, qvel, candidate, [[6, 0, -1, 2], [1, 5, 3, 4]], drive, regen, enabled)
    if nenv == 129:
        assert not result.drive_limited[-1, 0]
        np.testing.assert_array_equal(result.actuator_force[0], np.where(enabled[0], candidate[0], 0))


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('slots, drive, regen', [([[0], [0]], 1, 1), ([[-2]], 1, 1), ([[1]], 1, 1),
                                                 ([[0]], -1, 1), ([[0]], 1, np.nan)])
def test_invalid_groups(dtype, slots, drive, regen):
    with pytest.raises(ValueError):
        drive_power.run(np.ones((1, 1, 1), dtype), np.ones((1, 1), dtype), np.ones((1, 1), dtype), slots, drive, regen)


CASES = ("opposing", "drive", "regen", "free", "zero", "stationary", "disabled", "shared", "tail", "runtime")


def _inputs(case, nenv=None):
    if case in ("shared", "tail"):
        nenv = nenv or (129 if case == "tail" else 7)
        rng = np.random.default_rng(137)
        moment = rng.uniform(-1, 1, (nenv, 7, 3)).astype(np.float32)
        speed = rng.uniform(-2, 2, (nenv, 3)).astype(np.float32)
        force = rng.uniform(-4, 4, (nenv, 7)).astype(np.float32)
        enabled = rng.random(force.shape) > .2
        drive = rng.uniform(.25, 4, (nenv, 2)).astype(np.float32)
        regen = rng.uniform(.25, 4, (nenv, 2)).astype(np.float32)
        slots = [[6, 0, -1, 2], [1, 5, 3, 4]]
        if case == "tail":
            speed[0] = 0
            enabled[-1] = True
            moment[-1] = [1, 0, 0]
            speed[-1] = [1, 0, 0]
            force[-1] = [1, -2, -1, 3, -2, 1, 1]
            drive[-1, 0] = 2
    else:
        nenv = 1
        moment = np.array([[[1], [-1], [2], [-2]]], np.float32)
        speed = np.array([[2]], np.float32)
        force = np.array([[1, 2, 1.5, 1]], np.float32)
        enabled = np.ones_like(force, bool)
        slots = [[2, 1, 3, 0]]
        drive = np.array([[10 if case in ("regen", "free") else 2]], np.float32)
        regen = np.array([[10 if case in ("drive", "free") else 1]], np.float32)
        if case in ("zero", "stationary"):
            drive.fill(0)
            regen.fill(0)
        if case == "stationary":
            moment = np.array([[[1, 2], [1, 0], [0, 1], [-1, 0]]], np.float32)
            speed = np.array([[2, -1]], np.float32)
            force[0, 0] = -9
        if case in ("disabled", "runtime"):
            slots = [[0, 3], [2, 1]]
            drive = np.array([[2, 6]], np.float32)
            regen = np.array([[5, 1]], np.float32)
            speed.fill(3)
        if case == "disabled":
            slots = [[-1, 0, 1], [-1, -1, -1]]
            enabled[0, 1] = False
            moment[0, 1:] = np.nan
            force[0, 1:] = np.nan
        if case == "runtime":
            nenv = 32
            moment, force, drive, regen, enabled = (
                np.repeat(field, nenv, axis=0) for field in (moment, force, drive, regen, enabled)
            )
            speed = np.linspace(3, 5, nenv, dtype=np.float32)[:, None]
    return slots, SimpleNamespace(nenv=nenv, actuator_moment=moment, qvel=speed, candidate_force=force,
                                  drive_budget=drive, regen_budget=regen, enabled=enabled)


def _check(data, slots, batches):
    inputs = data.actuator_moment, data.qvel, data.candidate_force, slots
    expected = run(*inputs, data.drive_budget, data.regen_budget, data.enabled)
    demand = run(*inputs, np.inf, np.inf, data.enabled)
    tolerance = 16 * np.finfo(np.float32).eps
    budgets = np.stack((data.drive_budget, data.regen_budget)).astype(float)
    requested = np.stack((demand.drive_used, demand.regen_used))
    near = np.abs(requested - budgets) < tolerance * (1 + budgets)
    assert near.sum() <= .01 * near.size
    matrix = np.where(data.enabled[..., None], data.actuator_moment, 0).astype(float)
    listed = np.zeros(matrix.shape[1], bool)
    indices = np.asarray(slots)
    listed[indices[indices >= 0]] = True
    matrix[:, ~listed] = 0
    scales = {
        "actuator_velocity": np.abs(matrix * data.qvel[:, None, :]).sum(axis=2),
        "qfrc_actuator": np.abs(matrix * expected.actuator_force[..., None]).sum(axis=1),
    }
    worst = (0., "exact", 0)
    for name, parts in zip(expected._fields, zip(*batches, strict=True), strict=True):
        target = getattr(expected, name)
        actual = np.concatenate(parts).reshape(-1, target.shape[1])[:data.nenv]
        assert actual.shape == target.shape
        if target.dtype == bool:
            np.testing.assert_array_equal(actual, target.astype(np.int32), strict=True, err_msg=name)
            continue
        assert actual.dtype == target.dtype == np.float32
        scale = scales.get(name, np.abs(target.astype(float)))
        ratio = np.abs(actual.astype(float) - target) / (tolerance * (1 + scale))
        env, col = np.unravel_index(ratio.argmax(), ratio.shape)
        assert ratio.max() <= 1, (name, env, col, actual[env, col], target[env, col], ratio.max())
        worst = max(worst, (float(ratio.max()), name, int(env)))
        np.testing.assert_array_equal(actual[scale == 0], 0)
        if name == "actuator_force":
            np.testing.assert_array_equal(actual[~expected.limited], target[~expected.limited])


@pytest.mark.parametrize("case", CASES)
@pytest.mark.parametrize("level", [pytest.param("nki", marks=pytest.mark.simulator),
                                   pytest.param("trn2", marks=pytest.mark.compiled)])
def test_power(case, level, tmp_path, monkeypatch):
    from neuron_sim.runtime import conv as _conv
    from tests.support import kernel_contract_checks as _testing
    from neuron_sim.actuation.drives.drive_power import kernel as drive_power

    slots, data = _inputs(case)
    _, nu, nv = data.actuator_moment.shape
    kernel = drive_power.build(nu=nu, nv=nv, group_slots=slots)
    assert 0 < kernel.sbuf_peak <= _conv.CAPACITY
    assert kernel.instructions["DMA"] == 15
    assert kernel.writes == PowerResult._fields
    for call in range(2 if case == "runtime" else 1):
        if call:
            data.qvel[:] = 1 - data.qvel
            data.drive_budget[:] = [7, 3]
            data.regen_budget[:] = [1, 6]
            data.enabled[0, 3] = False
        if level == "nki":
            with _testing.simulator_only():
                batches = [kernel.simulate_batch(*args) for args in kernel.batches(data)]
        else:
            monkeypatch.setenv("NEURON_PLATFORM_TARGET_OVERRIDE", "trn2")
            monkeypatch.setenv("NEURON_LOGICAL_NC_CONFIG", "1")
            from tests.support import compiled

            batches = []
            for index, args in enumerate(kernel.batches(data)):
                folder = tmp_path / f"{call}-{index}"
                folder.mkdir()
                neff, outputs = compiled.compile_trn2(kernel.function, *args, artifacts_dir=str(folder),
                                                      simulate_compiled=True)
                size = Path(neff).stat().st_size
                assert size > 0
                batches.append(outputs)
        assert len(batches) == (data.nenv + 127) // 128
        _check(data, slots, batches)
