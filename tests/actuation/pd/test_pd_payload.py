"""Independent local spatial inertia and dense feedback balances.

Launch the same runtime ABI in NKI and in the trn2 compiler simulator.
"""

from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest

from neuron_sim.actuation.pd.pd_inverse_feedforward import reference as pd_inverse_feedforward
from neuron_sim.actuation.pd.pd_payload import reference as pd_payload
from neuron_sim.actuation.pd.pd_payload import reference as numpy_ref
from tests.support import compiled

CASES = ("single", "tail", "detached", "massless", "shared", "rotated", "limits", "passive", "switch", "mixed")
BOUND = 16 * np.finfo(np.float32).eps


def _reference_inputs(dtype, count=1):
    index = np.arange(count)
    rng = np.random.default_rng(37)
    angle = index / 11 + 0.4
    cosine, sine = np.cos(angle), np.sin(angle)
    zero = np.zeros(count)
    rotation = np.array([[cosine, zero, sine], [zero, zero + 1, zero], [-sine, zero, cosine]])
    return dict(
        inertia=np.tile(np.array([[3, .25, -.5], [.25, 4, .25], [-.5, .25, 3]], dtype=dtype), (count, 1, 1)),
        jac=rng.uniform(-.5, .5, (count, 3, 6)).astype(dtype), xmat=rotation.transpose(2, 0, 1).astype(dtype),
        gravity=np.array([.25, -.5, -4], dtype=dtype), tool_id=index % 4 - 1 if count > 1 else np.array([0]),
        body_mass=np.array([1.5, .75, 0], dtype=dtype),
        body_ipos=np.array([[.25, -.5, .125], [-.25, .125, .25], [0, 0, 0]], dtype=dtype),
        body_inertia=np.array([[[.5, .0625, 0], [.0625, .625, -.125], [0, -.125, .75]],
                               np.diag([.25, .375, .5]), np.zeros((3, 3))], dtype=dtype),
        qpos=[.25, -.125, .5], qvel=rng.uniform(-.5, .5, (count, 3)).astype(dtype),
        target_qpos=[.5, .25, -.25], target_qvel=[-.25, 0, .5], target_qacc=[.25, -.5, .125],
        kp=[6, 5, 4], kd=[2, 3, 1], timestep=(index % 3 + 1) / 16,
        qfrc_applied=[.5, -.25, .125], qfrc_bias=[.25, .5, -.125], enabled=True, passive=False,
        force_min=-np.inf, force_max=np.inf, feedforward=False,
    )


def _spatial(data, row):
    tool = data['tool_id'][row]
    if tool == -1:
        return np.zeros((3, 3)), np.zeros(3)
    mass = float(data['body_mass'][tool])
    first, second, third = data['body_ipos'][tool].astype(float)
    skew = np.array([[0, -third, second], [third, 0, -first], [-second, first, 0]])
    central = data['body_inertia'][tool].astype(float)
    spatial = np.block([[mass * np.eye(3), -mass * skew], [mass * skew, central - mass * skew @ skew]])
    local = data['xmat'][row].astype(float).T
    jac = np.kron(np.eye(2), local) @ data['jac'][row].T
    gravity = np.r_[local @ data['gravity'], np.zeros(3)]
    return jac.T @ spatial @ jac, jac.T @ spatial @ gravity


def _dense(data, row):
    def vector(name):
        return np.broadcast_to(data[name], data['qvel'].shape)[row].astype(float)

    added, weight = _spatial(data, row)
    mass = data['inertia'][row] + added
    load = vector('qfrc_applied') + weight - vector('qfrc_bias')
    active = (vector('enabled') != 0) & (vector('passive') == 0)
    target = vector('target_qacc')
    ff = active * vector('feedforward') * (mass @ target + vector('qfrc_bias') - weight)
    spring, damping = (np.diag(active * vector(name)) for name in ('kp', 'kd'))
    dt = data['timestep'][row]
    eye, zero = np.eye(3), np.zeros((3, 3))
    system = np.block([[eye, -dt * eye, zero], [zero, mass, -dt * eye], [spring, damping, eye]])
    rhs = np.r_[vector('qpos'), mass @ vector('qvel') + dt * load,
                ff + spring @ vector('target_qpos') + damping @ vector('target_qvel')]
    raw = np.linalg.solve(system, rhs)[-3:]
    force = active * np.clip(raw, vector('force_min'), vector('force_max'))
    acceleration = np.linalg.solve(mass, force + load)
    velocity = vector('qvel') + dt * acceleration
    position = vector('qpos') + dt * velocity
    return (added, weight, ff, raw, force, acceleration, vector('target_qpos') - position,
            vector('target_qvel') - velocity, target - acceleration)


def _compare(actual, expected, dtype):
    worst = 0
    for value, reference in zip(actual, expected, strict=True):
        assert value.dtype == dtype and value.shape == reference.shape
        ratio = abs(value.astype(float) - reference) / (16 * np.finfo(dtype).eps * (1 + abs(reference)))
        assert np.max(ratio) <= 1, ratio
        worst = max(worst, np.max(ratio))


def _reference_check(data):
    references = [_dense(data, row) for row in range(len(data['inertia']))]
    expected = [np.stack(field) for field in zip(*references, strict=True)]
    result = pd_payload.step(**data)
    _compare(result, expected, data['inertia'].dtype)
    np.testing.assert_array_equal(result.added_inertia, result.added_inertia.swapaxes(1, 2))
    for key in ('force_min', 'force_max'):
        limit = np.broadcast_to(data[key], result.qacc.shape)
        hit = expected[4] == limit
        np.testing.assert_array_equal(result.qfrc_actuator[hit], limit[hit])
    return result


@pytest.mark.parametrize('dtype', [np.float64, np.float32])
@pytest.mark.parametrize('changes', [
    {}, dict(feedforward=True), dict(gravity=np.zeros(3)), dict(body_ipos=np.zeros((3, 3))),
    dict(enabled=False), dict(passive=[False, True, False], force_min=[-5, 1, -5], feedforward=True),
])
def test_spatial_and_dense(dtype, changes):
    result = _reference_check(_reference_inputs(dtype) | changes)
    if 'enabled' in changes:
        np.testing.assert_array_equal(result.qfrc_actuator, 0)
    if 'passive' in changes:
        np.testing.assert_array_equal(result.qfrc_actuator[:, 1], 0)


@pytest.mark.parametrize('dtype', [np.float64, np.float32])
def test_weight_once(dtype):
    result = pd_payload.step(
        np.array([[[3]]], dtype=dtype), 0, 0, 0, 0, 0, 0, .125, jac=[[[0, 0, 0, 0, 1, 0]]],
        xmat=np.eye(3), gravity=[0, 0, -8], tool_id=0, body_mass=[2], body_ipos=[[.5, 0, 0]],
        body_inertia=[np.diag([.25, .5, .5])],
    )
    np.testing.assert_array_equal(result.added_inertia, 1)
    np.testing.assert_array_equal(result.qfrc_gravity, 8)
    np.testing.assert_array_equal(result.qacc, 2)


@pytest.mark.parametrize('dtype', [np.float64, np.float32])
def test_limits_both_sides(dtype):
    data = _reference_inputs(dtype) | dict(force_min=[-5, -5, -.5], force_max=[.25, 5, 5])
    result = _reference_check(data)
    np.testing.assert_array_equal(result.qfrc_actuator[0, [0, 2]], [.25, -.5])
    assert result.qfrc_actuator[0, 1] == result.unlimited_force[0, 1]


@pytest.mark.parametrize('dtype', [np.float64, np.float32])
def test_common_rotation(dtype):
    data = _reference_inputs(dtype, 7)
    before = _reference_check(data)
    rotation = np.eye(3, dtype=dtype)[[2, 0, 1]]
    data['xmat'] = rotation @ data['xmat']
    data['jac'] = data['jac'] @ np.kron(np.eye(2, dtype=dtype), rotation.T)
    data['gravity'] = rotation @ data['gravity']
    after = _reference_check(data)
    _compare(after, [value.astype(float) for value in before], dtype)


@pytest.mark.parametrize('dtype', [np.float64, np.float32])
def test_shared_tools_and_events(dtype):
    data = _reference_inputs(dtype, 129)
    data['feedforward'] = (np.arange(129) % 3 == 0)[:, None]
    data.update(force_min=-1.5, force_max=1.5)
    for value in data.values():
        if isinstance(value, np.ndarray):
            value.setflags(write=False)
    first = _reference_check(data)
    for shift in (1, 2, 0):
        current = _reference_check(data | dict(tool_id=np.roll(data['tool_id'], shift)))
    for original, replay in zip(first, current, strict=True):
        np.testing.assert_array_equal(original, replay)


@pytest.mark.parametrize('dtype', [np.float64, np.float32])
def test_switch_during_motion(dtype):
    data = _reference_inputs(dtype)
    for tool in (-1, 0, 0, 1, -1):
        data['tool_id'] = np.array([tool])
        result = _reference_check(data)
        data['qvel'] = data['qvel'] + dtype(data['timestep'][0]) * result.qacc
        data['qpos'] = np.asarray(data['qpos'], dtype=dtype) + dtype(data['timestep'][0]) * data['qvel']


@pytest.mark.parametrize('dtype', [np.float64, np.float32])
@pytest.mark.parametrize('tool', [-1, 2])
def test_no_payload_exact(dtype, tool):
    data = _reference_inputs(dtype, 7)
    data.update(tool_id=np.full(7, tool), feedforward=True)
    result = _reference_check(data)
    np.testing.assert_array_equal(result.added_inertia, 0)
    np.testing.assert_array_equal(result.qfrc_gravity, 0)
    for key in ('tool_id', 'body_mass', 'body_ipos', 'body_inertia', 'gravity', 'xmat', 'jac'):
        del data[key]
    for actual, bare in zip(result[2:], pd_inverse_feedforward.step(**data), strict=True):
        np.testing.assert_array_equal(actual, bare)


@pytest.mark.parametrize('dtype', [np.float64, np.float32])
@pytest.mark.parametrize('tool', [-2, 3, .5])
def test_invalid_tool(dtype, tool):
    with pytest.raises(ValueError, match='indices'):
        pd_payload.step(**(_reference_inputs(dtype) | dict(tool_id=tool)))


def _kernel_inputs(count, size=3):
    rng = np.random.default_rng(137 + size)
    rows = np.arange(count)
    angle = .34 + rows * .17
    cosine, sine = np.cos(angle), np.sin(angle)
    rotation = np.tile(np.eye(3), (count, 1, 1))
    rotation[:, 0, 0] = rotation[:, 2, 2] = cosine
    rotation[:, 0, 2], rotation[:, 2, 0] = sine, -sine
    base = rng.uniform(-.45, .45, (count, size, size))
    inertia = base @ base.swapaxes(1, 2) + np.eye(size) * 2.5
    state = rng.uniform(-.5, .5, (7, count, size)).astype(np.float32)
    return dict(inertia=inertia.astype(np.float32), qpos=state[0], qvel=state[1], target_qpos=state[2],
                target_qvel=state[3], target_qacc=state[4], qfrc_applied=state[5], qfrc_bias=state[6],
                kp=np.arange(size, dtype=np.float32) + 3, kd=1.75, timestep=((rows % 5 + 1) / 32).astype(np.float32),
                jac=rng.uniform(-.6, .6, (count, size, 6)).astype(np.float32), xmat=rotation.astype(np.float32),
                gravity=np.array([.25, -3.5, -.75], np.float32), tool_id=(rows + 1) % 4 - 1,
                body_mass=np.array([1.25, 2, 0], np.float32),
                body_ipos=np.array([[.45, -.3, .15], [-.25, .125, .4], [2, 1, 3]], np.float32),
                body_inertia=np.array([[[.7, .1, 0], [.1, .6, -.08], [0, -.08, .5]],
                                       np.diag([.45, .5, .7]), np.eye(3)], np.float32))


def _steps(case):
    if case == "single":
        return [_kernel_inputs(1, 1) | dict(inertia=np.array([[[2]]], np.float32), jac=np.array([[[1, 0, 0, 0, 0, 0]]]),
                                          body_mass=[2, 1, 0], gravity=[-3, 0, 0], qfrc_bias=1, qfrc_applied=0,
                                          kp=0, kd=0, feedforward=True, target_qacc=1, force_max=3)]
    data = _kernel_inputs(129 if case == "tail" else 7, 5 if case == "mixed" else 3)
    if case == "switch":
        return [data | dict(tool_id=index, body_mass=[mass, 2, 0], feedforward=True)
                for index, mass in [(0, 1.25), (-1, 1.25), (1, 1.25), (0, 3.)]]
    changes = {
        "tail": dict(feedforward=True),
        "detached": dict(tool_id=-1),
        "massless": dict(tool_id=2, feedforward=True),
        "shared": dict(tool_id=1, xmat=np.eye(3), gravity=np.arange(21).reshape(7, 3) / 8),
        "rotated": dict(tool_id=0, jac=np.broadcast_to(data["jac"][0], data["jac"].shape)),
        "limits": dict(force_min=-.18, force_max=.21, feedforward=True),
        "passive": dict(enabled=[True, False, True], passive=[True, False, False], feedforward=True,
                        force_min=[1, 2, -.5], force_max=[2, 3, .5]),
        "mixed": dict(enabled=[True, False, True, True, True], feedforward=[False, True, True, False, True],
                      passive=(np.arange(7) % 3 == 1)[:, None], force_min=-1.5, force_max=1.25),
    }
    return [data | changes[case]]


def _kernel_check(case, args, actual):
    expected = numpy_ref.step(**args)
    worst = (0., "", 0)
    for name, value, reference in zip(expected._fields, actual, expected, strict=True):
        assert value.shape == reference.shape and value.dtype == reference.dtype == np.float32
        ratio = abs(value.astype(float) - reference) / (BOUND * (1 + abs(reference.astype(float))))
        index = np.unravel_index(ratio.argmax(), ratio.shape)
        assert ratio[index] <= 1, (name, index, value[index], reference[index], ratio[index])
        worst = max(worst, (float(ratio[index]), name, int(index[0])))
    np.testing.assert_array_equal(actual.added_inertia, actual.added_inertia.swapaxes(1, 2))
    empty = (np.broadcast_to(args["tool_id"], len(args["inertia"])) == -1) | (np.asarray(args["tool_id"]) == 2)
    np.testing.assert_array_equal(actual.added_inertia[empty], 0)
    np.testing.assert_array_equal(actual.qfrc_gravity[empty], 0)
    inactive = np.broadcast_to(np.logical_or(np.logical_not(args.get("enabled", True)), args.get("passive", False)),
                               actual.qacc.shape)
    np.testing.assert_array_equal(actual.qfrc_actuator[inactive], 0)
    np.testing.assert_array_equal(actual.feedforward_force[expected.feedforward_force == 0], 0)
    for key in ("force_min", "force_max"):
        if key in args:
            limit = np.broadcast_to(np.asarray(args[key], np.float32), actual.qacc.shape)
            hit = expected.qfrc_actuator == limit
            if case == "limits":
                assert hit.any()
            np.testing.assert_array_equal(actual.qfrc_actuator[hit], limit[hit])
    if case == "single":
        np.testing.assert_array_equal([field.item() for field in actual[:5]], [2, -6, 11, 11, 3])
        assert abs(actual.qacc.item() + 1) <= 2 * BOUND
    if case == "rotated":
        assert not np.array_equal(actual.added_inertia[0], actual.added_inertia[-1])


def _compiled(kernel, data, folder):
    from neuron_sim.actuation.pd.pd_payload import kernel as pd_payload

    compiler = compiled.fresh()
    batches = []
    for index, inputs in enumerate(kernel.batches(data)):
        directory = folder / str(index)
        directory.mkdir(parents=True)
        neff, outputs = compiler.compile_trn2(kernel.function, *inputs, artifacts_dir=str(directory),
                                              simulate_compiled=True)
        counts = compiler.instruction_counts(directory)
        assert Path(neff).stat().st_size > 0 and counts["ACTIVATE"] > 0 and counts["TENSOR_TENSOR"] > 0
        batches.append(outputs)
    assert len(batches) == (data.nenv + 127) // 128
    return pd_payload.PayloadResult(*(np.concatenate(parts).reshape(-1, *getattr(data, name).shape[1:])[:data.nenv]
                                       for name, parts in zip(kernel.writes, zip(*batches, strict=True), strict=True)))


@pytest.mark.parametrize("level", [pytest.param("nki", marks=pytest.mark.simulator),
                                   pytest.param("trn2", marks=pytest.mark.compiled)])
@pytest.mark.parametrize("case", CASES)
def test_payload(level, case, tmp_path):
    from neuron_sim.runtime import conv as _conv
    from tests.support import kernel_contract_checks as _testing
    from neuron_sim.actuation.pd.pd_payload import kernel as pd_payload

    steps = _steps(case)
    kernel = pd_payload.build(nv=steps[0]["inertia"].shape[1], ntool=len(steps[0]["body_mass"]))
    assert 0 < kernel.sbuf_peak <= _conv.CAPACITY
    for index, args in enumerate(steps):
        data = pd_payload.bind(**args)
        if level == "nki":
            with _testing.simulator_only(), patch.object(kernel, "simulate_batch", wraps=kernel.simulate_batch) as run:
                result = kernel.simulate(data)
            assert run.call_count == (data.nenv + 127) // 128
            actual = pd_payload.PayloadResult(*(getattr(result, name) for name in kernel.writes))
        else:
            actual = _compiled(kernel, data, tmp_path / str(index))
        _kernel_check(case, args, actual)
        if index + 1 < len(steps):
            velocity = data.qvel + data.timestep * actual.qacc
            steps[index + 1].update(qpos=data.qpos + data.timestep * velocity, qvel=velocity)
