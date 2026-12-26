"""Independent joint end-state equations and synchronization invariants.

Exercise the same runtime graph fields on both NKI validation levels.
"""

from pathlib import Path

import numpy as np
import pytest

from neuron_sim.actuation.pd.pd_sync_graph import reference as pd_sync_graph
from neuron_sim.actuation.pd.pd_sync_graph import reference as numpy_ref
from tests.support import compiled


def _compare(actual, expected):
    expected = np.asarray(expected, dtype=np.float64)
    assert actual.shape == expected.shape
    assert np.isfinite(actual).all()
    if actual.dtype == np.float32:
        bound = 16 * np.finfo(np.float32).eps * (1 + np.abs(expected))
        ratio = np.abs(actual.astype(np.float64) - expected) / bound
        assert np.all(ratio <= 1), ratio.max()
    else:
        np.testing.assert_allclose(actual, expected, rtol=1e-11, atol=1e-11)


def _dense(edges, inertia, qpos, qvel, ratio, target_phase, target_velocity, kp, kd, timestep,
           force_min, force_max, enabled, qfrc_applied, torque_limit):
    nv, count = len(qpos), len(edges)
    system = np.eye(2 * nv + count)
    pos, vel = slice(0, nv), slice(nv, 2 * nv)
    system[pos, vel] = -timestep * np.eye(nv)
    system[vel, vel] = inertia
    rhs = np.concatenate((qpos, inertia @ qvel + timestep * qfrc_applied, np.zeros(count)))
    for edge, (source, dest) in enumerate(edges):
        row = 2 * nv + edge
        if enabled[edge]:
            rhs[row] = kp[edge] * target_phase[edge] + kd[edge] * target_velocity[edge]
            for joint, arm in ((source, -ratio[edge]), (dest, 1)):
                system[row, joint] = kp[edge] * arm
                system[row, nv + joint] = kd[edge] * arm
                system[nv + joint, row] = -timestep * arm
    raw = np.linalg.solve(system, rhs)[2 * nv:]
    force = np.where(enabled, np.maximum(force_min, np.minimum(force_max, raw)), 0)
    torque = np.zeros(nv)
    for edge, (source, dest) in enumerate(edges):
        torque[source] -= ratio[edge] * force[edge]
        torque[dest] += force[edge]
    submitted = np.minimum(torque_limit, np.maximum(-torque_limit, torque))
    end = np.linalg.solve(inertia, inertia @ qvel + timestep * (submitted + qfrc_applied))
    return raw, force, submitted, end


def _batch(dtype, edges, nenv):
    rng = np.random.default_rng(50)
    nv = 6
    count = len(edges)

    def sample(width):
        return rng.uniform(-0.5, 0.5, (nenv, width)).astype(dtype)

    factor = sample(nv * nv).reshape(nenv, nv, nv)
    inertia = factor @ factor.swapaxes(1, 2) + np.eye(nv, dtype=dtype)
    return dict(inertia=inertia, qpos=sample(nv), qvel=sample(nv), qfrc_applied=sample(nv),
                ratio=rng.choice([-1.5, 0.5, 1, 2], (nenv, count)).astype(dtype),
                target_phase=sample(count), target_velocity=sample(count), kp=3 + sample(count), kd=1 + sample(count),
                timestep=(1 + sample(1)[:, 0]) / 8, force_min=-1 + sample(count), force_max=1 + sample(count),
                enabled=sample(count) > -0.4, torque_limit=1 + sample(nv))


def _reference_check(edges, inputs):
    original = {name: value.copy() for name, value in inputs.items()}
    result = pd_sync_graph.step(edges=edges, **inputs)
    for name, value in inputs.items():
        np.testing.assert_array_equal(value, original[name], strict=True)
    rows = [_dense(edges, **{name: value[index].astype(np.float64) for name, value in inputs.items()})
            for index in range(len(inputs["qpos"]))]
    for actual, column in zip(result, zip(*rows, strict=True), strict=True):
        assert actual.dtype == inputs["inertia"].dtype
        _compare(actual, np.stack(column))
    return result


@pytest.mark.parametrize("dtype", [np.float64, np.float32])
@pytest.mark.parametrize("edges", [
    [(0, 1), (1, 2), (2, 3), (3, 4)],
    [(0, 1), (1, 2), (2, 0)],
    [(0, 1), (3, 2), (3, 4)],
    [(0, 1), (0, 1), (1, 0), (2, 1), (1, 3), (4, 1), (2, 4)],
], ids=["chain", "ring", "components", "parallel"])
def test_batch_129(dtype, edges):
    inputs = _batch(dtype, edges, 129)
    result = _reference_check(edges, inputs)
    np.testing.assert_array_equal(result.qfrc_actuator[:, 5], 0)
    np.testing.assert_array_equal(result.edge_force[~inputs["enabled"]], 0)
    order = np.random.default_rng(29).permutation(129)
    shuffled = _reference_check(edges, {name: value[order] for name, value in inputs.items()})
    for actual, original in zip(shuffled, result, strict=True):
        np.testing.assert_array_equal(actual, original[order])


@pytest.mark.parametrize("dtype", [np.float64, np.float32])
def test_edge_and_joint_permutation(dtype):
    edges = np.array([[0, 1], [2, 1], [1, 3], [3, 0]])
    inputs = _batch(dtype, edges, 7)
    original = _reference_check(edges, inputs)
    joints, order = [3, 5, 1, 4, 0, 2], [2, 0, 3, 1]
    for name, value in inputs.items():
        if name == "inertia":
            inputs[name] = value[:, joints][:, :, joints]
        elif value.ndim == 2:
            inputs[name] = value[:, joints if value.shape[1] == 6 else order]
    reordered = _reference_check(np.argsort(joints)[edges[order]], inputs)
    for actual, before, permutation in zip(reordered, original, (order, order, joints, joints), strict=True):
        _compare(actual, before[:, permutation].astype(np.float64))


@pytest.mark.parametrize("dtype", [np.float64, np.float32])
@pytest.mark.parametrize("limit", [np.inf, 0.5])
def test_shared_endpoint(dtype, limit):
    result = pd_sync_graph.step(np.eye(3, dtype=dtype)[None], 0, 0, [(0, 1), (1, 2)], 1, 0,
                                [4, -4], 0, 1, 1, torque_limit=[2, limit, 2])
    _compare(result.edge_force, [[1, -1]])
    _compare(result.qfrc_actuator, [[-1, min(2, limit), -1]])
    _compare(result.qvel, [[-1, min(2, limit), -1]])


@pytest.mark.parametrize("dtype", [np.float64, np.float32])
def test_edge_limits_before_sum(dtype):
    result = pd_sync_graph.step(np.eye(3, dtype=dtype)[None], 0, 0, [(0, 1), (1, 2)], 1, 0,
                                [4, -4], 0, 1, 1, force_min=-0.25, force_max=0.5)
    _compare(result.unlimited_force, [[1, -1]])
    np.testing.assert_array_equal(result.edge_force, [[0.5, -0.25]])
    _compare(result.qfrc_actuator, [[-0.5, 0.75, -0.25]])
    _compare(result.qvel, [[-0.5, 0.75, -0.25]])


@pytest.mark.parametrize("dtype", [np.float64, np.float32])
@pytest.mark.parametrize("ratio,mode", [([1, 1, 1], [1, 1, 1]), ([2, -0.5, -1], [1, 2, -1])])
def test_common_motion(dtype, ratio, mode):
    edges = [(0, 1), (1, 2), (2, 0)]
    inputs = _batch(dtype, edges, 1)
    inputs["enabled"][:] = True
    inputs["ratio"][:] = ratio
    inputs["torque_limit"][:] = np.inf
    inputs["qfrc_applied"][:] = 0
    inputs["qpos"][:] = [0.25, -0.5, 0.125, 0, 0, 0]
    inputs["qvel"][:] = [-0.5, 0.25, 0.5, 0, 0, 0]
    before = _reference_check(edges, inputs)
    shift = np.array([*mode, 0, 0, 0], dtype=dtype)
    inputs["qpos"] += 3 * shift
    inputs["qvel"] -= 2 * shift
    after = _reference_check(edges, inputs)
    for actual, original in zip(after[:3], before[:3], strict=True):
        np.testing.assert_array_equal(actual, original)
    _compare(after.qvel, before.qvel.astype(np.float64) - 2 * shift)
    _compare(after.qfrc_actuator @ shift, [0])


@pytest.mark.parametrize("dtype", [np.float64, np.float32])
def test_independent_components(dtype):
    result = pd_sync_graph.step(np.eye(5, dtype=dtype)[None], [0, 1, 2, 2, 3], [1, 1, -2, -2, 4],
                                [(0, 1), (2, 3)], 1, 0, 0, 2, 1, 0.5)
    _compare(result.edge_force, [[-2 / 3, 0]])
    _compare(result.qvel, [[4 / 3, 2 / 3, -2, -2, 4]])
    np.testing.assert_array_equal(result.qvel[:, 2:], [[-2, -2, 4]])


@pytest.mark.parametrize("dtype", [np.float64, np.float32])
def test_synchronized_ring_coasts(dtype):
    velocity = np.full((1, 3), 2.5, dtype=dtype)
    result = pd_sync_graph.step(np.eye(3, dtype=dtype)[None], [0, 1, 3], velocity, [(0, 1), (1, 2), (2, 0)],
                                1, [1, 2, -3], 0, 8, 4, 0.25)
    for force in result[:3]:
        np.testing.assert_array_equal(force, 0)
    np.testing.assert_array_equal(result.qvel, velocity, strict=True)


@pytest.mark.parametrize("dtype", [np.float64, np.float32])
@pytest.mark.parametrize("count", [0, 2])
def test_unforced_graph(dtype, count):
    edges = np.array([[0, 1], [1, 2]])[:count]
    result = pd_sync_graph.step(np.eye(3, dtype=dtype)[None], 0, [1, 2, 3], edges, 1, 2, 1, 4, 2, 0.5,
                                enabled=False, force_min=1, qfrc_applied=[0, 1, -1])
    np.testing.assert_array_equal(result.edge_force, np.zeros((1, count)))
    np.testing.assert_array_equal(result.qfrc_actuator, 0)
    np.testing.assert_array_equal(result.qvel, [[1, 2.5, 2.5]])


CASES = ("chain", "ring", "switch", "reverse", "common", "disabled", "edge_clip", "torque_clip",
         "parallel", "signed", "isolated", "tail")


def _inputs(case, nenv):
    rng = np.random.default_rng(150)
    matrix = rng.normal(size=(nenv, 4, 4)).astype(np.float32)
    mass = matrix @ matrix.swapaxes(1, 2) + 2 * np.eye(4, dtype=np.float32)
    inputs = dict(inertia=mass, qpos=rng.normal(size=(nenv, 4)), qvel=rng.normal(size=(nenv, 4)),
                  edges=[[0, 1], [1, 2], [2, 3]], ratio=rng.uniform(.5, 1.5, (nenv, 3)),
                  target_phase=rng.normal(size=(nenv, 3)), target_velocity=rng.normal(size=(nenv, 3)),
                  kp=[3, 2, 4], kd=[1, 3, 2], timestep=rng.uniform(.03, .2, nenv),
                  qfrc_applied=rng.normal(size=(nenv, 4)))
    if case == "ring":
        inputs["edges"] = [[0, 1], [1, 2], [2, 0]]
    elif case == "reverse":
        inputs.update(edges=[[3, 2], [2, 1], [1, 0]], ratio=[2, 1, .5], qpos=0, qvel=0,
                      target_phase=[1, 0, 0], target_velocity=0, kp=[2, 0, 0], kd=0, qfrc_applied=0)
    elif case == "common":
        inputs.update(qpos=2, qvel=-3, ratio=1, target_phase=0, target_velocity=0, qfrc_applied=0)
    elif case == "disabled":
        inputs.update(enabled=[True, False, True], force_min=[-1, 2, -3])
    elif case == "edge_clip":
        inputs.update(force_min=-.25, force_max=.5)
    elif case == "torque_clip":
        inputs.update(force_min=-1, force_max=2, torque_limit=[0, .3, .2, .4])
    elif case == "parallel":
        inputs["edges"] = [[0, 2], [0, 2], [2, 0]]
    elif case == "signed":
        inputs.update(ratio=[-1.5, .25, -2], target_phase=[.5, 0, -.5])
    elif case == "isolated":
        inputs.update(edges=[[1, 0], [0, 1], [2, 3]], enabled=[True, True, False])
    elif case == "tail":
        inputs.update(enabled=rng.random((nenv, 3)) > .3, torque_limit=rng.uniform(0, 1, (nenv, 4)))
    return inputs


def _compiled(kernel, data, folder):
    compiler = compiled.fresh()
    batches = []
    for index, args in enumerate(kernel.batches(data)):
        path = folder / str(index)
        path.mkdir(parents=True)
        neff, outputs = compiler.compile_trn2(kernel.function, *args, artifacts_dir=str(path), simulate_compiled=True)
        assert Path(neff).stat().st_size > 0
        batches.append(outputs)
    return tuple(np.concatenate(parts).reshape(-1, parts[0].shape[2])[:data.nenv]
                 for parts in zip(*batches, strict=True))


def _check(case, actual, expected):
    np.testing.assert_array_equal(actual[-1], 0)
    for name, value, reference in zip(expected._fields, actual[:-1], expected, strict=True):
        assert value.shape == reference.shape and value.dtype == reference.dtype == np.float32
        error = abs(value.astype(np.float64) - reference)
        bound = 16 * np.finfo(np.float32).eps * (1 + abs(reference.astype(np.float64)))
        ratio = error / bound
        assert np.all(ratio <= 1), (case, name, ratio.max())
    raw, force, torque, end, _ = actual
    if case == "common":
        for field in (raw, force, torque):
            np.testing.assert_array_equal(field, 0)
        np.testing.assert_array_equal(end, -3)
    elif case == "reverse":
        assert np.all(torque[:, 3] < 0) and np.all(torque[:, 2] > 0)
        np.testing.assert_array_equal(torque[:, 3], -2 * force[:, 0])
    elif case == "disabled":
        np.testing.assert_array_equal(force[:, 1], 0)
        np.testing.assert_array_equal(raw[:, 1], 0)
    elif case == "edge_clip":
        assert np.any(raw != force) and np.all((force >= -.25) & (force <= .5))
    elif case == "torque_clip":
        np.testing.assert_array_equal(torque[:, 0], 0)
        assert np.any(abs(torque[:, 1]) == np.float32(.3))


@pytest.mark.parametrize("level", [pytest.param("nki", marks=pytest.mark.simulator),
                                   pytest.param("trn2", marks=pytest.mark.compiled)])
@pytest.mark.parametrize("case", CASES)
def test_feedback(case, level, tmp_path):
    from neuron_sim.actuation.pd.pd_sync_graph import kernel as pd_sync_graph
    from tests.support import kernel_contract_checks as _testing

    nenv = 129 if case == "tail" else 1 if case == "reverse" else 7
    kernel = pd_sync_graph.build(nv=4, nedge=3)
    results = []
    for graph in (("chain", "ring") if case == "switch" else (case,)):
        inputs = _inputs(graph, nenv)
        data = pd_sync_graph.bind(**inputs)
        if level == "nki":
            with _testing.simulator_only():
                state = kernel.simulate(data)
            actual = tuple(getattr(state, name) for name in kernel.writes)
        else:
            actual = _compiled(kernel, data, tmp_path / graph)
        _check(graph, actual, numpy_ref.step(**inputs))
        results.append(actual[0])
    if case == "switch":
        assert not np.array_equal(*results)


@pytest.mark.simulator
def test_nki_empty_graph():
    from neuron_sim.actuation.pd.pd_sync_graph import kernel as pd_sync_graph
    from tests.support import kernel_contract_checks as _testing

    inputs = _inputs("chain", 7)
    inputs.update(edges=np.empty((0, 2), np.int32), ratio=[], kp=[], kd=[], target_phase=[], target_velocity=[])
    with _testing.simulator_only():
        result = pd_sync_graph.step(**inputs)
    assert result.edge_force.shape == result.unlimited_force.shape == (7, 0)
    np.testing.assert_array_equal(result.qfrc_actuator, 0)
    expected = numpy_ref.step(**inputs).qvel.astype(np.float64)
    assert np.all(abs(result.qvel - expected) <= 16 * np.finfo(np.float32).eps * (1 + abs(expected)))
