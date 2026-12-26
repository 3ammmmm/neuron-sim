"""Independent segment enumeration, joint-space solve and straight-line checks.

Run the same runtime paths through both NKI and lowered trn2 instructions.
"""

from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest

from neuron_sim.actuation.pd.pd_path_follow import reference as pd_path_follow
from neuron_sim.actuation.pd.pd_path_follow import reference as numpy_ref
from tests.support import compiled
from tests.support.chip_probe import resources


def _check(actual, expected):
    reference = np.asarray(expected, dtype=np.float64)
    assert actual.shape == reference.shape
    ratio = np.max(np.abs(actual.astype(float) - reference) / (16 * np.finfo(actual.dtype).eps * (1 + abs(reference))))
    assert ratio <= 1, ratio


def _reference_straight(dtype, position, velocity, **kwargs):
    return pd_path_follow.step(position, [[0, 0, 0], [4, 0, 0]], np.eye(3)[None], [velocity],
                               np.eye(3, dtype=dtype)[None], 4, 2, 0.25, **kwargs)


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("speed", [-3, 0, 2])
def test_free_tangent(dtype, speed):
    result = _reference_straight(dtype, [2, 0.5, -1], [speed, -1, 0.5])
    force = [[0, 1 / 1.75, 2.5 / 1.75]]
    _check(result.qfrc_actuator, force)
    _check(result.qvel, np.array([[speed, -1, 0.5]]) + 0.25 * np.array(force))
    assert result.qvel[0, 0] == speed and result.endpoint[0] == 0
    np.testing.assert_array_equal(result.lateral_error, [[0, -0.5, 1]])


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("side", [-1, 1])
@pytest.mark.parametrize("offset,speed,numerator", [(0, 1, 3), (0, -1, 0), (0.5, 0, 2), (0.5, -2, 0),
                                                   (-0.25, 2, 3), (-0.25, 0.5, 0)])
def test_unilateral_stop(dtype, side, offset, speed, numerator):
    end = 0 if side < 0 else 4
    result = _reference_straight(dtype, [end + side * offset, 0, 0], [side * speed, 0, 0])
    assert result.endpoint[0] == (side if numerator else 0)
    assert result.arc[0] == end + side * min(offset, 0)
    np.testing.assert_array_equal(result.closest, [[result.arc[0], 0, 0]])
    np.testing.assert_array_equal(result.lateral_error, 0)
    _check(result.unlimited_force, [[-side * numerator / 1.75, 0, 0]])


def _enumerate(position, path, previous_segment, previous_arc):
    candidates = []
    total = 0.0
    for index, (start, end) in enumerate(zip(path[:-1], path[1:], strict=True)):
        length = np.linalg.norm(end - start)
        if length == 0:
            continue
        tangent = (end - start) / length
        along = (position - start) @ tangent
        if along <= 0:
            point, arc = start, total
        elif along >= length:
            point, arc = end, total + length
        else:
            point, arc = start + along * tangent, total + along
        key = (np.linalg.norm(position - point), index != previous_segment, abs(arc - previous_arc), index)
        candidates.append((key, index, arc, point, tangent))
        total += length
    _, index, arc, point, tangent = min(candidates)
    return index, arc, point, tangent, index == candidates[0][1], index == candidates[-1][1]


def _reference(xpos, path, jacp, qvel, mass_response, kp, kd, timestep, previous_segment, previous_arc,
               force_min, force_max):
    index, arc, point, tangent, first, last = _enumerate(xpos, path, previous_segment, previous_arc)
    projection = np.eye(3) - np.outer(tangent, tangent)
    lateral = projection @ (point - xpos)
    slope = kd + timestep * kp

    def joint_solve(projector, bias):
        drag = slope * jacp @ projector @ jacp.T
        system = np.eye(len(qvel)) + timestep * drag @ mass_response
        return np.linalg.solve(system, jacp @ bias - drag @ qvel)

    raw = joint_solve(projection, kp * lateral)
    endpoint = 0
    for side, eligible, boundary in ((-1, first, path[0]), (1, last, path[-1])):
        if not eligible:
            continue
        outward = side * tangent
        clearance = (boundary - xpos) @ outward
        bias = kp * (boundary - xpos) + kd * max(clearance, 0) / timestep * outward
        trial = joint_solve(np.eye(3), bias)
        velocity = jacp.T @ (qvel + timestep * mass_response @ trial)
        if (bias - slope * velocity) @ outward < 0:
            raw, endpoint = trial, side
            break
    submitted = np.clip(raw, force_min, force_max)
    qacc = mass_response @ submitted
    return True, index, arc, point, tangent, lateral, endpoint, raw, submitted, qacc, qvel + timestep * qacc


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("nenv", [1, 7, 129])
def test_dense_batch(dtype, nenv):
    rng = np.random.default_rng(52)

    def sample(*shape):
        return rng.uniform(-0.5, 0.5, (nenv, *shape)).astype(dtype)

    basis = sample(4, 4)
    path = sample(6, 3)
    path[:, 2] = path[:, 1]
    inputs = dict(xpos=sample(3), path=path, jacp=sample(4, 3), qvel=sample(4),
                  mass_response=basis @ basis.swapaxes(1, 2) + np.eye(4, dtype=dtype),
                  kp=1 + sample(), kd=1 + sample(), timestep=0.2 + sample() / 4,
                  previous_segment=rng.integers(-1, 5, nenv), previous_arc=1 + sample(),
                  force_min=-0.3 + sample(4) / 2, force_max=0.3 + sample(4) / 2)
    before = {key: value.copy() for key, value in inputs.items()}
    rows = [_reference(**{key: value[env].astype(float) for key, value in inputs.items()}) for env in range(nenv)]
    result = pd_path_follow.step(**inputs)
    for key, original in before.items():
        np.testing.assert_array_equal(inputs[key], original, strict=True)
    for actual, expected in zip(result, zip(*rows, strict=True), strict=True):
        reference = np.stack(expected)
        if reference.dtype.kind in "bi":
            np.testing.assert_array_equal(actual, reference, strict=True)
        else:
            assert actual.dtype == dtype
            _check(actual, reference)
    if nenv == 129:
        assert set(result.endpoint) == {-1, 0, 1}
        assert np.any(result.unlimited_force != result.qfrc_actuator)


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_bidirectional_seam_history(dtype):
    path = [[0, 0, 0], [0, 0, 0], [1, 0, 0], [1, 0, 0], [1, 2, 0], [1, 2, 0]]
    segment, arc = -1, 0
    for position, owner, distance in [([0.5, 0, 0], 1, 0.5), ([1, 0, 0], 1, 1), ([1, 1, 0], 3, 2),
                                      ([1, 0, 0], 3, 1), ([0.25, 0, 0], 1, 0.25)]:
        result = pd_path_follow.step(position, path, np.eye(3)[None], [[0, 0, 0]], np.eye(3, dtype=dtype)[None],
                                     2, 3, 0.1, segment, arc)
        segment, arc = result.segment, result.arc
        assert segment[0] == owner and arc[0] == distance and result.endpoint[0] == 0
        np.testing.assert_array_equal(result.closest, [position])
        np.testing.assert_array_equal(result.qfrc_actuator, 0)


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_padded_ends_and_free_internal_seams(dtype):
    path = [[0, 0, 0], [0, 0, 0], [1, 0, 0], [1, 0, 0], [1, 2, 0], [1, 2, 0]]
    case = np.arange(129) % 4
    position = np.array([[0, 0, 0], [1, 2, 0], [1, 0, 0], [1, 0, 0]])[case]
    velocity = np.array([[-1, 0, 0], [0, 1, 0], [1, 0, 0], [0, -1, 0]])[case]
    owner = np.array([1, 3, 1, 3])[case]
    identity = np.tile(np.eye(3, dtype=dtype), (129, 1, 1))
    result = pd_path_follow.step(position, path, identity, velocity, identity, 0, 2, 0.5, owner)
    np.testing.assert_array_equal(result.segment, owner)
    np.testing.assert_array_equal(result.arc, np.array([0, 3, 1, 1])[case])
    np.testing.assert_array_equal(result.endpoint, np.array([-1, 1, 0, 0])[case])
    _check(result.qfrc_actuator, np.where(case[:, None] < 2, -velocity, 0))
    np.testing.assert_array_equal(result.qvel[case >= 2], velocity[case >= 2])


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_crossing_and_reversed_direction(dtype):
    path = [[-1, -1, 0], [1, 1, 0], [1, -1, 0], [-1, 1, 0]]
    result = pd_path_follow.step([0, 0, 0], path, np.tile(np.eye(3), (3, 1, 1)),
                                 [[-1, -1, 0], [1, -1, 0], [-1, 1, 0]], np.tile(np.eye(3, dtype=dtype), (3, 1, 1)),
                                 3, 2, 0.1, previous_segment=[0, 2, 1], previous_arc=[6, 0, 6])
    np.testing.assert_array_equal(result.segment, [0, 2, 2])
    _check(result.arc, [np.sqrt(2), 2 + 3 * np.sqrt(2), 2 + 3 * np.sqrt(2)])
    _check(result.qfrc_actuator, np.zeros((3, 3)))


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_invalid_and_no_response(dtype):
    path = np.tile([[0, 0, 0], [1, 0, 0]], (4, 1, 1))
    path[1] = 2
    mass = np.tile(np.eye(3, dtype=dtype), (4, 1, 1))
    mass[2] = 0
    result = pd_path_follow.step([0.5, 1, 0], path, np.tile(np.eye(3), (4, 1, 1)), np.ones((4, 3)), mass,
                                 [1, 1, 1, 0], [2, 2, 2, 0], 0.1, 0, 0.2, 1, 2, enabled=[False, True, True, True])
    np.testing.assert_array_equal(result.valid, [False, False, True, True])
    np.testing.assert_array_equal(result.segment, [-1, -1, 0, 0])
    np.testing.assert_array_equal(result.arc, [0, 0, 0.5, 0.5])
    for value in (result.closest, result.tangent, result.lateral_error):
        np.testing.assert_array_equal(value[:2], 0)
    for value in (result.endpoint, result.unlimited_force, result.qfrc_actuator, result.qacc):
        np.testing.assert_array_equal(value, 0)
    np.testing.assert_array_equal(result.qvel, 1)


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_joint_clipping_recomputes_response(dtype):
    result = _reference_straight(dtype, [1, 1, -1], [0, 0, 0], force_min=-0.25, force_max=0.5)
    np.testing.assert_array_equal(result.qfrc_actuator, [[0, -0.25, 0.5]])
    np.testing.assert_array_equal(result.qacc, [[0, -0.25, 0.5]])
    np.testing.assert_array_equal(result.qvel, [[0, -0.0625, 0.125]])


def _compiled(program, data, folder):
    from nki.compiler import driver

    from neuron_sim.runtime import conv as _conv
    from neuron_sim.actuation.pd.pd_path_follow import kernel as device

    compile_neff = driver._compile_bir_to_neff

    def with_allocations(graph, options, inputs):
        flags = (*options.neuronx_cc_args, '--internal-print-after=coloring_allocator_sb')
        return compile_neff(graph, replace(options, neuronx_cc_args=flags), inputs)

    with patch.object(driver, '_compile_bir_to_neff', with_allocations):
        compile_trn2 = compiled.namespace()['compile_trn2']
    chunks = []
    for index, args in enumerate(program.batches(data)):
        target = folder / str(index)
        target.mkdir(parents=True)
        neff, batch = compile_trn2(program.function, *args, artifacts_dir=str(target), simulate_compiled=True)
        assert Path(neff).stat().st_size > 0
        stats = resources(target)
        assert stats['sbuf_bytes_per_partition'] <= _conv.CAPACITY
        chunks.append(batch)
    return device.PathResult(*(np.concatenate(parts)[:data.nenv].reshape(getattr(data, name).shape)
                               for parts, name in zip(zip(*chunks, strict=True), program.writes, strict=True)))


@pytest.fixture(params=['nki', pytest.param('trn2', marks=pytest.mark.compiled)])
def run(request, tmp_path_factory):
    from tests.support import kernel_contract_checks as _testing
    from neuron_sim.actuation.pd.pd_path_follow import kernel as device

    def launch(**inputs):
        expected = numpy_ref.step(**inputs)
        if request.param == 'nki':
            with _testing.simulator_only():
                actual = device.step(**inputs)
        else:
            data = device.bind(**inputs)
            program = device.build(nv=data.qvel.shape[1], npoint=data.path.shape[1])
            actual = _compiled(program, data, tmp_path_factory.mktemp('path'))
        for name, got, ref in zip(expected._fields, actual, expected, strict=True):
            assert got.shape == ref.shape
            if ref.dtype.kind in 'bi':
                np.testing.assert_array_equal(got, ref, err_msg=name)
            else:
                assert got.dtype == ref.dtype == np.float32
                assert np.isfinite(got).all()
                error = np.abs(got.astype(np.float64) - ref)
                ratio = error / (16 * np.finfo(np.float32).eps * (1 + np.abs(ref.astype(np.float64))))
                assert ratio.max() <= 1, name
        return actual

    return launch


def _straight(nenv):
    basis = np.broadcast_to(np.eye(3, dtype=np.float32), (nenv, 3, 3))
    return dict(xpos=[1, .25, -.5], path=[[0, 0, 0], [2, 0, 0]], jacp=basis, mass_response=basis,
                qvel=np.zeros((nenv, 3), np.float32), kp=4., kd=2., timestep=.125)


@pytest.mark.simulator
def test_free_reverse(run):
    inputs = _straight(1)
    inputs['qvel'][0, 0] = -1
    result = run(**inputs)
    assert result.qvel[0, 0] == -1 and result.endpoint[0] == 0
    assert result.qfrc_actuator[0, 0] == 0


@pytest.mark.simulator
def test_outer_stops(run):
    inputs = _straight(7)
    inputs.update(path=[[0, 0, 0], [0, 0, 0], [2, 0, 0], [2, 0, 0]],
                  xpos=np.column_stack(([-.5, 0, .125, 1, 1.875, 2, 2.5], np.zeros((7, 2)))))
    inputs['qvel'][:, 0] = [0, -1, -2, 1, 2, 1, 0]
    result = run(**inputs)
    np.testing.assert_array_equal(result.endpoint, [-1, -1, -1, 0, 1, 1, 1])
    np.testing.assert_array_equal(result.segment, 1)


@pytest.mark.simulator
def test_nearest_over_history(run):
    inputs = _straight(129)
    path = np.broadcast_to([[0., 0, 0], [2, 0, 0], [2, 2, 0], [0, 2, 0]], (129, 4, 3)).copy()
    path[::2, 2:, 1] = .5
    inputs.update(path=path, xpos=[.75, .375, .25], previous_segment=np.arange(129) % 2 * 2,
                  previous_arc=np.arange(129) % 2 * 5)
    result = run(**inputs)
    np.testing.assert_array_equal(result.segment, (1 - np.arange(129) % 2) * 2)


@pytest.mark.simulator
def test_seam_round_trip(run):
    inputs = _straight(1)
    inputs.update(path=[[0, 0, 0], [1, 0, 0], [1, 0, 0], [1, 1, 0]])
    for position, expected, speed in [((.75, 0), 0, 1), ((1, 0), 0, 1), ((1, .25), 2, 1),
                                      ((1, 0), 2, -1), ((.75, 0), 0, -1)]:
        inputs.update(xpos=[*position, .125], qvel=[[speed, speed, 0]])
        result = run(**inputs)
        assert result.segment.item() == expected and result.endpoint.item() == 0
        inputs.update(previous_segment=result.segment, previous_arc=result.arc)


@pytest.mark.simulator
def test_crossing_prior_then_arc(run):
    inputs = _straight(7)
    inputs.update(path=[[-1, 0, 0], [1, 0, 0], [1, -1, 0], [0, -1, 0], [0, 1, 0]], xpos=[0, 0, .25],
                  previous_segment=[3, 0, -1, 1, 2, -1, 3], previous_arc=[1, 5, 1, 5, 3, 4, 0])
    np.testing.assert_array_equal(run(**inputs).segment, [3, 0, 0, 3, 0, 3, 3])


@pytest.mark.simulator
def test_disabled_collapsed_immobile(run):
    inputs = _straight(7)
    path = np.broadcast_to(inputs['path'], (7, 2, 3)).copy()
    path[1] = 3
    mass = inputs['mass_response'].copy()
    mass[2] = 0
    inputs.update(path=path, enabled=[False, True, True, True, True, True, True], mass_response=mass,
                  kp=[1, 1, 1, 0, 1, 1, 1], kd=0, previous_segment=0, previous_arc=1, force_min=.25, force_max=.5)
    result = run(**inputs)
    np.testing.assert_array_equal(result.segment[:2], -1)
    np.testing.assert_array_equal(result.qfrc_actuator[:4], 0)
    np.testing.assert_array_equal(result.qfrc_actuator[:, 0], 0)


def _dense(nenv):
    rng = np.random.default_rng(152)

    def sample(*shape):
        return rng.uniform(-.5, .5, (nenv, *shape)).astype(np.float32)

    basis = sample(4, 4)
    path = sample(6, 3)
    path[:, 2] = path[:, 1]
    return dict(xpos=sample(3), path=path, jacp=sample(4, 3), qvel=sample(4),
                mass_response=basis @ basis.swapaxes(1, 2) + np.eye(4, dtype=np.float32),
                kp=1 + sample(), kd=1 + sample(), timestep=.2 + sample() / 4,
                previous_segment=rng.integers(-1, 5, nenv), previous_arc=1 + sample(),
                force_min=-.3 + sample(4) / 2, force_max=.3 + sample(4) / 2)


@pytest.mark.simulator
def test_dense_coupled_clipping(run):
    result = run(**_dense(129))
    assert set(result.endpoint) == {-1, 0, 1}
    assert np.any(result.unlimited_force != result.qfrc_actuator)
