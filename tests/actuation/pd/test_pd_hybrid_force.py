"""Independent block equations and analytic hybrid drive cases.

Two execution levels for the same runtime hybrid drive inputs.
"""

from itertools import count
from pathlib import Path

import numpy as np
import pytest

from tests.support import fixtures as testing
from neuron_sim.actuation.pd.pd_hybrid_force import reference as pd_hybrid_force
from neuron_sim.actuation.pd.pd_hybrid_force import reference as numpy_ref


def _inputs(dtype, nenv=1, ntask=2, nv=4):
    rng = np.random.default_rng(170)

    def sample(*dims):
        return rng.uniform(-0.5, 0.5, (nenv, *dims)).astype(dtype)

    basis = sample(nv, nv)
    frame, _ = np.linalg.qr(sample(ntask, 3, 3))
    modes = rng.integers(3, size=(nenv, ntask, 3))
    return dict(xpos=sample(ntask, 3), jacp=sample(ntask, nv, 3), qvel=sample(nv),
                mass_response=basis @ basis.swapaxes(1, 2) + np.eye(nv, dtype=dtype), frame=frame,
                target_xpos=sample(ntask, 3), target_vel=sample(ntask, 3), target_force=4 * sample(ntask, 3),
                position_mask=modes == 1, force_mask=modes == 2, kp=2 + sample(ntask, 3), kd=1 + sample(ntask, 3),
                timestep=0.2 + sample() / 4, force_min=sample(nv) - 0.5, force_max=sample(nv) + 0.5,
                enabled=sample(ntask) > -0.35)


def _dense(xpos, jacp, qvel, mass_response, frame, target_xpos, target_vel, target_force,
           position_mask, force_mask, kp, kd, timestep, force_min, force_max, enabled):
    rows = np.vstack([axes.T @ point.T for axes, point in zip(frame, jacp, strict=True)])
    error = np.einsum('tji,tj->ti', frame, target_xpos - xpos)
    mobile = np.any(rows @ mass_response != 0, axis=1).reshape(xpos.shape)
    active = enabled[:, None] & mobile
    track = active & position_mask & ((kp > 0) | (kd > 0))
    load = active & force_mask
    valid = track | load
    spring = np.diag((kp * track).ravel())
    damping = np.diag((kd * track).ravel())
    identity = np.eye(xpos.size)
    system = np.block([
        [np.eye(qvel.size), np.zeros_like(rows.T), -timestep * mass_response @ rows.T],
        [timestep * rows, identity, np.zeros_like(identity)],
        [damping @ rows, -spring, identity],
    ])
    rhs = np.concatenate((qvel, error.ravel(), (kd * track * target_vel + load * target_force).ravel()))
    command = np.linalg.solve(system, rhs)[-xpos.size:]
    raw = rows.T @ command
    submitted = np.minimum(force_max, np.maximum(force_min, raw))
    submitted[~np.any(rows[valid.ravel()], axis=0) | (np.diag(mass_response) == 0)] = 0
    qacc = mass_response @ submitted
    end = qvel + timestep * qacc
    return command.reshape(xpos.shape), raw, submitted, qacc, end, (rows @ end).reshape(xpos.shape), valid


def _compare(actual, expected, field):
    expected = np.asarray(expected, dtype=float)
    assert actual.shape == expected.shape
    if actual.dtype == np.float32:
        bound = 16 * np.finfo(np.float32).eps * (1 + np.abs(expected))
        ratio = np.max(np.abs(actual.astype(float) - expected) / bound)
        assert ratio <= 1
    else:
        segment = {"qvel": "integrate_euler", "qacc_smooth": "solve_m"}.get(field, "actuation")
        testing.assert_fields({field: actual}, {field: expected}, segment)


def _check(inputs):
    before = {key: value.copy() for key, value in inputs.items()}
    references = [_dense(**{key: value[index].astype(bool if value.dtype == bool else float)
                            for key, value in before.items()}) for index in range(len(inputs["qvel"]))]
    expected = tuple(map(np.stack, zip(*references, strict=True)))
    result = pd_hybrid_force.step(**inputs)
    fields = ("actuator_force", "qfrc_actuator", "qfrc_actuator", "qacc_smooth", "qvel", "qvel")
    for actual, reference, field in zip(result[:-1], expected[:-1], fields, strict=True):
        assert actual.dtype == inputs["mass_response"].dtype
        _compare(actual, reference, field)
    assert result.valid.dtype == bool
    np.testing.assert_array_equal(result.valid, expected[-1])
    np.testing.assert_array_equal(result.task_force[~result.valid], 0)
    prescribed = result.valid & inputs["force_mask"]
    np.testing.assert_array_equal(result.task_force[prescribed], inputs["target_force"][prescribed])
    for key, value in before.items():
        np.testing.assert_array_equal(inputs[key], value)
    return result


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("nenv", [1, 7, 129])
def test_rotated_batch(dtype, nenv):
    inputs = _inputs(dtype, nenv, 3)
    inputs["enabled"][0] = True
    inputs["position_mask"][:, 0] = [True, False, False]
    inputs["force_mask"][:, 0] = [False, True, False]
    inputs["mass_response"][2::5, -1, :] = 0
    inputs["mass_response"][2::5, :, -1] = 0
    inputs["jacp"][::4, 1] = inputs["jacp"][::4, 0]
    result = _check(inputs)
    np.testing.assert_array_equal(result.qvel[2::5, -1], inputs["qvel"][2::5, -1])
    np.testing.assert_array_equal(result.qfrc_actuator[2::5, -1], 0)


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("mode", ["position", "force", "free", "disabled", "immobile", "gainless"])
def test_dispatch(dtype, mode):
    inputs = _inputs(dtype, 7)
    inputs["enabled"][:] = mode != "disabled"
    inputs["position_mask"][:] = mode in ("position", "gainless")
    inputs["force_mask"][:] = mode in ("force", "disabled", "immobile")
    if mode in ("force", "gainless"):
        inputs["kp"].fill(0)
        inputs["kd"].fill(0)
    if mode == "immobile":
        inputs["mass_response"].fill(0)
    if mode not in ("position", "force"):
        inputs["force_min"].fill(1)
        inputs["force_max"].fill(2)
    result = _check(inputs)
    if mode not in ("position", "force"):
        np.testing.assert_array_equal(result.qfrc_actuator, 0)
        np.testing.assert_array_equal(result.qvel, inputs["qvel"])


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("sign", [-1, 1])
def test_shared_feedforward(dtype, sign):
    result = pd_hybrid_force.step(
        0, [[[[1, 1, -2]]]], [[0]], np.ones((1, 1, 1), dtype), np.eye(3), 0, 0,
        [9, sign * 6, 7], [1, 0, 0], [0, 1, 0], 2, 1, 0.5, -2, 2)
    _compare(result.task_force, [[[-3 * sign, 6 * sign, 0]]], "actuator_force")
    _compare(result.unlimited_force, [[3 * sign]], "qfrc_actuator")
    np.testing.assert_array_equal(result.qfrc_actuator, [[2 * sign]])
    np.testing.assert_array_equal(result.qacc, [[2 * sign]])
    np.testing.assert_array_equal(result.qvel, [[sign]])
    np.testing.assert_array_equal(result.velocity, [[[sign, sign, -2 * sign]]])


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_rotated_mass_coupling(dtype):
    frame = [[0, -1, 0], [1, 0, 0], [0, 0, 1]]
    mass = np.array([[[2, 1, 0], [1, 1, 0], [0, 0, 0]]], dtype=dtype)
    result = pd_hybrid_force.step(
        0, np.eye(3)[None, None], [[0, 0, 0]], mass, frame, [0, 1, 0], 0,
        [0, 4, 8], [1, 0, 0], [0, 1, 1], 1, 0, 1, force_min=[-8, -8, 1])
    np.testing.assert_array_equal(result.valid, [[[True, True, False]]])
    _compare(result.task_force, [[[2.5, 4, 0]]], "actuator_force")
    _compare(result.qfrc_actuator, [[-4, 2.5, 0]], "qfrc_actuator")
    _compare(result.velocity, [[[-1.5, 5.5, 0]]], "qvel")
    np.testing.assert_array_equal(result.qvel[:, 2], 0)


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_switch_modes(dtype):
    inputs = _inputs(dtype, 7)
    inputs["enabled"].fill(True)
    for position, force in ((True, False), (False, True), (False, False), (True, False)):
        inputs["position_mask"][:, 0] = position
        inputs["force_mask"][:, 0] = force
        result = _check(inputs)
        inputs["qvel"] = result.qvel
        world = np.einsum('etij,etj->eti', inputs["frame"], result.velocity)
        inputs["xpos"] += inputs["timestep"][:, None, None] * world


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("enabled", [True, False])
def test_conflict(dtype, enabled):
    inputs = _inputs(dtype, 7)
    inputs["enabled"][3, 0] = enabled
    inputs["force_mask"][3, 0, 1] = inputs["position_mask"][3, 0, 1] = True
    with pytest.raises(ValueError, match="Conflicting"):
        pd_hybrid_force.step(**inputs)


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize(("field", "value"), [("frame", np.diag([1, 1, -1])), ("force_mask", 2),
                                              ("force_min", 2), ("timestep", 0), ("target_force", np.nan)])
def test_invalid_inputs(dtype, field, value):
    inputs = _inputs(dtype)
    inputs[field] = value
    with pytest.raises(ValueError):
        pd_hybrid_force.step(**inputs)


@pytest.fixture
def run(level, tmp_path):
    from tests.support import kernel_contract_checks as _testing
    from neuron_sim.actuation.pd.pd_hybrid_force import kernel as hybrid

    launches = count()

    def execute(kernel, inputs):
        if level == "nki":
            with _testing.simulator_only():
                if kernel is None:
                    return hybrid.step(**inputs)
                result = kernel.simulate(hybrid.bind(**inputs))
            return hybrid.HybridResult(*(getattr(result, name) for name in kernel.writes))

        from tests.support import compiled

        data = hybrid.bind(**inputs)
        if kernel is None:
            kernel = hybrid.build(nv=data.qvel.shape[1], ntask=data.jacp.shape[1])
        chunks = []
        for args in kernel.batches(data):
            folder = tmp_path / str(next(launches))
            folder.mkdir()
            neff, outputs = compiled.compile_trn2(kernel.function, *args, artifacts_dir=str(folder),
                                                  simulate_compiled=True)
            assert Path(neff).stat().st_size > 0
            compiled.instruction_counts(folder)
            assert outputs[-1].dtype == np.int32
            assert ((outputs[-1] == 0) | (outputs[-1] == 1)).all()
            chunks.append(outputs)
        values = []
        for name, parts in zip(kernel.writes, zip(*chunks, strict=True), strict=True):
            host = getattr(data, name)
            flat = np.concatenate(parts).reshape(-1, *host.shape[1:])[:data.nenv]
            values.append(flat.astype(bool) if name == "valid" else flat)
        return hybrid.HybridResult(*values)

    def check(inputs, kernel=None):
        expected = numpy_ref.step(**inputs)
        actual = execute(kernel, inputs)
        np.testing.assert_array_equal(actual.valid, expected.valid, strict=True)
        np.testing.assert_array_equal(actual.task_force[~expected.valid], 0)
        prescribed = expected.valid & inputs["force_mask"]
        np.testing.assert_array_equal(actual.task_force[prescribed], expected.task_force[prescribed])
        for field in hybrid.BINDING.writes[:-1]:
            value, reference = getattr(actual, field), getattr(expected, field)
            assert value.dtype == reference.dtype == np.float32 and value.shape == reference.shape
            bound = 16 * np.finfo(np.float32).eps * (1 + np.abs(reference.astype(float)))
            ratio = np.abs(value.astype(float) - reference) / bound
            assert ratio.max() <= 1
        return actual

    return check


@pytest.mark.parametrize("level", [pytest.param("nki", marks=pytest.mark.simulator),
                                   pytest.param("trn2", marks=pytest.mark.compiled)])
@pytest.mark.parametrize("nenv", [1, 7, 129])
def test_rotated_tasks(run, nenv):
    run(_inputs(np.float32, nenv))


def _shared():
    return dict(xpos=0, jacp=np.array([[[[1, 1, -2]]]], np.float32), qvel=np.zeros((1, 1), np.float32),
                mass_response=np.ones((1, 1, 1), np.float32), frame=np.eye(3), target_xpos=0, target_vel=0,
                target_force=[9, 6, 7], position_mask=[True, False, False], force_mask=[False, True, False],
                kp=2, kd=1, timestep=0.5, force_min=-2, force_max=2)


@pytest.mark.parametrize("level", [pytest.param("nki", marks=pytest.mark.simulator),
                                   pytest.param("trn2", marks=pytest.mark.compiled)])
def test_shared_load_and_free_axis(run):
    result = run(_shared())
    np.testing.assert_array_equal(result.qfrc_actuator, [[2]])
    np.testing.assert_array_equal(result.velocity, [[[1, 1, -2]]])
    assert result.task_force[0, 0, 0] < 0 and result.unlimited_force[0, 0] > 2


@pytest.mark.parametrize("level", [pytest.param("nki", marks=pytest.mark.simulator),
                                   pytest.param("trn2", marks=pytest.mark.compiled)])
def test_mode_switch(run):
    from neuron_sim.actuation.pd.pd_hybrid_force import kernel as hybrid

    kernel = hybrid.build(nv=1)
    inputs = _shared()
    first = run(inputs, kernel)
    inputs.update(position_mask=[False, True, False], force_mask=[True, False, False])
    second = run(inputs, kernel)
    inputs.update(position_mask=False, force_mask=False)
    free = run(inputs, kernel)
    assert first.task_force[0, 0, 0] < 0 < second.task_force[0, 0, 0]
    assert second.task_force[0, 0, 1] < 0
    np.testing.assert_array_equal(free.velocity, 0)
    np.testing.assert_array_equal(free.qfrc_actuator, 0)
    with pytest.raises(ValueError, match="Conflicting"):
        hybrid.bind(**(inputs | dict(enabled=False, position_mask=True, force_mask=True)))


@pytest.mark.parametrize("level", [pytest.param("nki", marks=pytest.mark.simulator),
                                   pytest.param("trn2", marks=pytest.mark.compiled)])
def test_non_diagonal_response(run):
    inputs = _shared()
    inputs.update(jacp=np.eye(3)[None, None], qvel=np.zeros((1, 3), np.float32),
                  mass_response=np.array([[[2, 1, 0], [1, 1, 0], [0, 0, 0]]], np.float32),
                  frame=[[0, -1, 0], [1, 0, 0], [0, 0, 1]], target_xpos=[0, 1, 0], target_force=[0, 4, 8],
                  force_mask=[False, True, True], kp=1, kd=0, timestep=1, force_min=[-8, -8, 1], force_max=np.inf)
    result = run(inputs)
    np.testing.assert_array_equal(result.valid, [[[True, True, False]]])
    np.testing.assert_array_equal(result.qfrc_actuator[:, 2], 0)
    assert result.task_force[0, 0, 0] > 2


@pytest.mark.parametrize("level", [pytest.param("nki", marks=pytest.mark.simulator),
                                   pytest.param("trn2", marks=pytest.mark.compiled)])
def test_inactive_and_force_without_gains(run):
    inputs = _inputs(np.float32, 7)
    inputs["enabled"][:] = True
    inputs["enabled"][0] = False
    inputs["mass_response"][1] = 0
    inputs["position_mask"][:] = True
    inputs["force_mask"][:] = False
    inputs["position_mask"][3:] = False
    inputs["force_mask"][3:] = True
    inputs.update(kp=0, kd=0, force_min=1, force_max=2)
    result = run(inputs)
    np.testing.assert_array_equal(result.valid[:3], False)
    np.testing.assert_array_equal(result.qfrc_actuator[:3], 0)
    np.testing.assert_array_equal(result.qvel[:3], inputs["qvel"][:3])
    np.testing.assert_array_equal(result.valid[3:], True)


@pytest.mark.parametrize("level", [pytest.param("nki", marks=pytest.mark.simulator),
                                   pytest.param("trn2", marks=pytest.mark.compiled)])
def test_unbounded_position(run):
    inputs = _inputs(np.float32, 7)
    inputs.update(position_mask=True, force_mask=False, enabled=True)
    del inputs["force_min"], inputs["force_max"]
    result = run(inputs)
    np.testing.assert_array_equal(result.unlimited_force, result.qfrc_actuator)
