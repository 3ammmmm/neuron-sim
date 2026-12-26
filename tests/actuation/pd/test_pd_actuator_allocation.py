"""Independent end-state equations and exhaustive box-face checks, then both CPU execution levels on the same
runtime allocation inputs."""

from itertools import product
from pathlib import Path

import numpy as np
import pytest

from neuron_sim.actuation.pd.pd_actuator_allocation import reference as allocation
from neuron_sim.actuation.pd.pd_actuator_allocation import reference as numpy_ref


def _enumerate(moment, target, weight, lower, upper, available):
    choices = []
    for valid, low, high in zip(available, lower, upper, strict=True):
        choices.append([None, *filter(np.isfinite, (low, high))] if valid else [0])
    candidates = []
    for face in product(*choices):
        free = np.array([value is None for value in face], dtype=bool)
        force = np.array([0 if value is None else value for value in face], dtype=float)
        cost = np.sqrt(weight[free])
        rhs = target - moment.T @ force
        solution = np.linalg.lstsq(moment[free].T / cost, rhs, rcond=None)[0]
        force[free] = solution / cost
        if np.any(force[free] < lower[free]) or np.any(force[free] > upper[free]):
            continue
        candidates.append((np.linalg.norm(target - moment.T @ force), weight @ force**2, force))
    best = min(item[0] for item in candidates)
    tie = np.finfo(float).eps * 16 * (1 + np.linalg.norm(target))
    return min((item for item in candidates if item[0] <= best + tie), key=lambda item: item[1])[2]


def _reference_check(dtype, moment, available=True, weight=1, lower=-np.inf, upper=np.inf, **overrides):
    moment = np.asarray(moment, dtype=dtype)
    if moment.ndim == 2:
        moment = moment[None]
    nenv, nu, nv = moment.shape
    inertia = np.broadcast_to(np.eye(nv) * 2 + 0.25, (nenv, nv, nv)).astype(dtype)
    inputs = dict(qpos=0.125, qvel=-0.25, target_qpos=np.linspace(1, -0.75, nv), target_qvel=0.5,
                  kp=3, kd=1, qfrc_applied=np.linspace(-1, 0.5, nv))
    timestep = np.broadcast_to(np.asarray(overrides.pop('timestep', 0.125), dtype), (nenv,))
    inputs.update(overrides)
    state = {key: np.broadcast_to(np.asarray(value, dtype), (nenv, nv)) for key, value in inputs.items()}
    available = np.broadcast_to(np.asarray(available, bool), (nenv, nu))
    weight, lower, upper = [np.broadcast_to(np.asarray(value, dtype), (nenv, nu)) for value in (weight, lower, upper)]
    before = moment.copy()
    result = allocation.step(inertia, moment, **state, timestep=timestep, available=available,
                             weight=weight, force_min=lower, force_max=upper)
    np.testing.assert_array_equal(moment, before)
    target, force, actual, unmet, delta = result
    assert force.shape == (nenv, nu)
    for field in (target, actual, unmet, delta):
        assert field.shape == (nenv, nv)
    assert all(field.dtype == dtype and np.isfinite(field).all() for field in result)
    np.testing.assert_array_equal(force[~available], 0)
    np.testing.assert_array_equal(actual[~available.any(axis=1)], 0)
    assert np.all(force[available] >= lower[available]) and np.all(force[available] <= upper[available])
    identity = np.eye(nv)
    zero = np.zeros_like(identity)
    ratios = []

    def compare(value, reference, terms=None):
        scale = abs(reference) if terms is None else terms
        error = abs(value.astype(float) - reference)
        ratios.append(np.max(error / (16 * np.finfo(dtype).eps * (1 + scale)), initial=0))
        assert ratios[-1] <= 1, (value, reference, ratios[-1])

    for env in range(nenv):
        mass = inertia[env].astype(float)
        arms = np.where(available[env, :, None], before[env], 0).astype(float)
        pos, vel, goal, speed, kp, kd, applied = (value[env].astype(float) for value in state.values())
        duration = float(timestep[env])
        system = np.block([[identity, -duration * identity, zero],
                           [zero, mass, -duration * identity],
                           [np.diag(kp), np.diag(kd), identity]])
        rhs = np.concatenate((pos, mass @ vel + duration * applied, kp * goal + kd * speed))
        wanted = np.linalg.solve(system, rhs)[-nv:]
        effort = _enumerate(arms, wanted, weight[env].astype(float), lower[env], upper[env], available[env])
        delivered = arms.T @ effort
        change = np.linalg.solve(mass, duration * (delivered + applied))
        compare(target[env], wanted)
        compare(force[env], effort)
        compare(actual[env], delivered, abs(arms.T) @ abs(effort))
        compare(unmet[env], wanted - delivered, abs(wanted) + abs(delivered))
        compare(delta[env], change)
        compare(mass @ delta[env], duration * (delivered + applied),
                abs(mass) @ abs(change) + duration * (abs(delivered) + abs(applied)))
    return result


@pytest.mark.parametrize('dtype', [np.float64, np.float32])
@pytest.mark.parametrize('moment, weight', [
    ([[1], [1], [1]], [1, 2, 4]),
    ([[1], [-2]], [2, 1]),
    ([[1, 0], [0, 1], [1, -1]], [1, 3, 2]),
    ([[1, -1], [-2, 2], [0, 0]], [2, 1, 1]),
    ([[0, 0], [0, 0]], 1),
    ([[1, 0, -1], [0, -1, 1]], [1, 4]),
])
def test_weighted_projection(dtype, moment, weight):
    _reference_check(dtype, moment, weight=weight)


@pytest.mark.parametrize('dtype', [np.float64, np.float32])
@pytest.mark.parametrize('available', [[True, False, True], [False, True, False], [False] * 3])
def test_failed_slots(dtype, available):
    moment = np.array([[1, 0], [0, -1], [1, 1]], dtype)
    moment[~np.array(available)] = np.nan
    _reference_check(dtype, moment, available, lower=[0.5, 0.25, -2], upper=[1, 1, -0.25])


@pytest.mark.parametrize('dtype', [np.float64, np.float32])
@pytest.mark.parametrize('direction', [-1, 1])
def test_successive_limits(dtype, direction):
    _, force, _, _, _ = _reference_check(dtype, [[1], [1], [1]], lower=[-0.25, -1, -5], upper=[0.25, 1, 5],
                                         qpos=0, qvel=0, target_qpos=direction, kd=0, qfrc_applied=0)
    np.testing.assert_array_equal(force[0, :2], direction * np.array([0.25, 1]))
    assert direction * force[0, 2] > 1


@pytest.mark.parametrize('dtype', [np.float64, np.float32])
def test_actual_response(dtype):
    _, force, actual, unmet, delta = _reference_check(dtype, [[1, 0], [-1, 0], [0, 1]], lower=-0.125, upper=0.125)
    np.testing.assert_array_equal(force, [[0.125, -0.125, -0.125]])
    assert actual[0, 0] > 0 and unmet[0, 0] > 0 and delta[0, 0] < 0


@pytest.mark.parametrize('dtype', [np.float64, np.float32])
def test_fixed_and_zero_gain(dtype):
    _reference_check(dtype, [[1, 1], [-1, 0], [0, 1]], lower=[1, -2, -2], upper=[1, 2, 2], kp=0, kd=0)


@pytest.mark.parametrize('dtype', [np.float64, np.float32])
def test_release_early_bound(dtype):
    _, force, _, _, _ = _reference_check(dtype, [[1, 0], [-1, 1], [-2, 2]], lower=-1, upper=1,
                                         qpos=0, qvel=0, target_qpos=[-3, 5], kp=1, kd=0, qfrc_applied=[3, -5])
    np.testing.assert_array_equal(force, [[0, 1, 1]])


@pytest.mark.parametrize('dtype', [np.float64, np.float32])
def test_empty_transmission(dtype):
    _reference_check(dtype, np.empty((1, 0, 2)))


@pytest.mark.parametrize('dtype', [np.float64, np.float32])
@pytest.mark.parametrize('nenv', [7, 129])
def test_dynamic_batch(dtype, nenv):
    rng = np.random.default_rng(69)
    moment = np.broadcast_to(np.array([[1, 0], [0, -1], [1, 1]], dtype), (nenv, 3, 2)).copy()
    moment *= rng.uniform(0.75, 1.25, (nenv, 3, 1)).astype(dtype)
    available = rng.random((nenv, 3)) > 0.25
    available[0] = False
    available[-1] = True
    _reference_check(dtype, moment, available, rng.uniform(0.75, 2, (nenv, 3)), -1, [1, 1.5, 2],
                     target_qpos=rng.uniform(-1, 1, (nenv, 2)), timestep=np.linspace(0.01, 0.1, nenv))


@pytest.mark.parametrize('dtype', [np.float64, np.float32])
@pytest.mark.parametrize('invalid', [dict(weight=0), dict(weight=np.inf), dict(force_min=2, force_max=1)])
def test_invalid_allocation(dtype, invalid):
    with pytest.raises(ValueError, match='weights|limits'):
        allocation.step(np.ones((1, 1, 1), dtype), [[[1], [-1]]], 0, 0, 1, 0, 1, 0, 0.1, **invalid)


CASES = ("weighted", "failed", "load_only", "fixed", "successive", "release", "rank_one", "zero_arms",
         "mixed", "tail", "underactuated", "empty")


def _case(case):
    count = {"mixed": 7, "tail": 129}.get(case, 1)
    rng = np.random.default_rng(169)
    mass = np.broadcast_to(np.array([[2, 0.375], [0.375, 1.25]], np.float32), (count, 2, 2))
    arms = np.broadcast_to(np.array([[1, 0], [0, -1], [1, 1]], np.float32), (count, 3, 2)).copy()
    params = dict(qpos=[0.25, -0.125], qvel=[-0.5, 0.75], target_qpos=[1, -1], target_qvel=[0.3, -0.2],
                  kp=[4, 3], kd=[1.5, 0.8], timestep=0.0625, weight=[1, 3, 2], qfrc_applied=[-1.2, 0.375])
    if case == "failed":
        params.update(available=[False, True, True])
    elif case == "load_only":
        arms[:] = np.nan
        params.update(available=False, weight=np.nan, force_min=1, force_max=2)
    elif case == "fixed":
        params.update(force_min=[0.5, -1, -2], force_max=[0.5, 1, -0.25])
    elif case == "successive":
        mass, arms = np.ones((1, 1, 1), np.float32), np.ones((1, 3, 1), np.float32)
        params.update(qpos=0, qvel=0, target_qpos=-1, target_qvel=0, kp=4, kd=0, qfrc_applied=0,
                      force_min=[-0.25, -1, -5], force_max=0.25, weight=1)
    elif case == "release":
        arms[:] = [[1, 0], [-1, 1], [-2, 2]]
        params.update(qpos=0, qvel=0, target_qpos=[-3, 5], kp=1, kd=0, qfrc_applied=[3, -5],
                      force_min=-1, force_max=1, weight=1)
    elif case == "rank_one":
        arms[:] = [[1, -1], [-2, 2], [0, 0]]
    elif case == "zero_arms":
        arms.fill(0)
    elif case in ("mixed", "tail"):
        arms *= rng.uniform(0.75, 1.25, (count, 3, 1)).astype(np.float32)
        available = rng.random((count, 3)) > 0.25
        available[0], available[-1] = False, True
        params.update(available=available, weight=rng.uniform(0.75, 2, (count, 3)), force_min=-1,
                      force_max=[1, 1.5, 2], target_qpos=rng.uniform(-1, 1, (count, 2)),
                      timestep=np.linspace(0.01, 0.1, count))
    elif case == "underactuated":
        mass = np.array([[[2, 0.25, 0], [0.25, 1, -0.125], [0, -0.125, 2]]], np.float32)
        arms = np.array([[[1, 0, -1], [0, -1, 1]]], np.float32)
        params.update(qpos=0, qvel=0.1, target_qpos=[1, -1, 0.5], target_qvel=0, kp=2, kd=1,
                      qfrc_applied=-0.5, weight=[1, 4])
    elif case == "empty":
        arms = arms[:, :0]
        params.update(weight=1)
    return dict(inertia=mass, actuator_moment=arms, **params)


@pytest.fixture(scope="module")
def builds():
    return {}


def _build(builds, inputs):
    from neuron_sim.actuation.pd.pd_actuator_allocation import kernel

    _, nu, nv = inputs["actuator_moment"].shape
    if (nu, nv) not in builds:
        builds[nu, nv] = kernel.build(nv=nv, nu=nu)
    return builds[nu, nv]


def _kernel_check(inputs, outputs):
    from neuron_sim.actuation.pd.pd_actuator_allocation import kernel

    target, force, actual, unmet, delta = numpy_ref.step(**inputs)
    available = np.broadcast_to(inputs.get("available", True), force.shape)
    active = ~available | (force == inputs.get("force_min", -np.inf)) | (force == inputs.get("force_max", np.inf))
    np.testing.assert_array_equal(outputs[5], active)
    np.testing.assert_array_equal(outputs[1][active], force[active])
    arms = np.where(available[..., None], inputs["actuator_moment"], 0).astype(float)
    magnitude = (abs(arms) * abs(force[..., None])).sum(axis=1)
    ratios = []
    scales = (abs(target), abs(force), magnitude, abs(target) + abs(actual), abs(delta))
    for name, value, expected, scale in zip(kernel.BINDING.writes[:-1], outputs[:-1],
                                            (target, force, actual, unmet, delta), scales, strict=True):
        assert value.shape == expected.shape and np.isfinite(value).all()
        ratio = abs(value.astype(float) - expected) / (16 * np.finfo(np.float32).eps * (1 + scale.astype(float)))
        ratios.append(ratio.max(initial=0))
        assert ratios[-1] <= 1, (name, ratios[-1], np.unravel_index(ratio.argmax(), ratio.shape))


def _simulate(builds, inputs):
    from tests.support import kernel_contract_checks as _testing
    from neuron_sim.actuation.pd.pd_actuator_allocation import kernel

    with _testing.simulator_only():
        program = _build(builds, inputs)
        result = program.simulate(kernel.bind(**inputs))
    return tuple(getattr(result, name) for name in kernel.BINDING.writes)


@pytest.mark.simulator
@pytest.mark.parametrize("case", CASES)
def test_nki(case, builds):
    inputs = _case(case)
    _kernel_check(inputs, _simulate(builds, inputs))


@pytest.mark.simulator
def test_nki_rebind():
    builds = {}
    original = _case("weighted")
    failed = _case("failed")
    before = _simulate(builds, original)
    after = _simulate(builds, failed)
    assert len(builds) == 1
    _kernel_check(original, before)
    _kernel_check(failed, after)
    assert before[1][0, 0] != 0 and after[1][0, 0] == 0


@pytest.fixture(scope="module")
def compiler():
    from tests.support import compiled

    return compiled.fresh()


def _compiled(case, inputs, builds, compiler, tmp_path):
    from neuron_sim.actuation.pd.pd_actuator_allocation import kernel

    program = _build(builds, inputs)
    data = kernel.bind(**inputs)
    chunks = {name: [] for name in program.writes}
    for index, args in enumerate(program.batches(data)):
        folder = tmp_path / str(index)
        folder.mkdir()
        neff, outputs = compiler.compile_trn2(program.function, *args, artifacts_dir=str(folder),
                                              simulate_compiled=True)
        assert Path(neff).stat().st_size > 0
        for name, output in zip(program.output_names, outputs, strict=True):
            chunks[name].append(output.reshape(128, -1))
    return tuple(np.concatenate(parts)[:data.nenv] if parts else getattr(data, name)
                 for name, parts in chunks.items())


@pytest.mark.compiled
@pytest.mark.parametrize("case", CASES)
def test_compiler(case, builds, compiler, tmp_path):
    inputs = _case(case)
    _kernel_check(inputs, _compiled(case, inputs, builds, compiler, tmp_path))


@pytest.mark.simulator
@pytest.mark.compiled
@pytest.mark.parametrize("level", ["nki", "compiler"])
def test_reject_wrong_load(level, monkeypatch, tmp_path, request):
    from neuron_sim.actuation.pd.pd_actuator_allocation import kernel

    original = kernel._solve

    def wrong_response(cx, rhs, diagonal=None):
        if diagonal is None:
            cx.issue("neg", rhs, rhs)
        original(cx, rhs, diagonal)

    monkeypatch.setattr(kernel, "_solve", wrong_response)
    inputs = _case("load_only")
    if level == "nki":
        outputs = _simulate({}, inputs)
    else:
        outputs = _compiled("mutated", inputs, {}, request.getfixturevalue("compiler"), tmp_path)
    with pytest.raises(AssertionError, match="delta_qvel"):
        _kernel_check(inputs, outputs)
