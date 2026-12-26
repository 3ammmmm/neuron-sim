"""Independent matrix and scalar trajectory checks.

Exercise real single-frame launches with independent device and reference histories.
"""

import math
from itertools import count
from pathlib import Path

import mujoco
import numpy as np
import pytest

from neuron_sim import ops
from neuron_sim.sensors.observation.trajectory_error_view.reference import trajectory_error_view
from neuron_sim.types import Model, Option


@pytest.fixture(params=[np.float32, np.float64])
def dtype(request):
    return request.param


def _frame(dtype, size=1, seed=0):
    rng = np.random.default_rng(seed)
    frame = {}
    for prefix in ("", "target_"):
        frame[prefix + "xpos"] = rng.uniform(-1, 1, (size, 3)).astype(dtype)
        quat = rng.normal(size=(size, 4))
        frame[prefix + "xquat"] = (quat / np.linalg.norm(quat, axis=1, keepdims=True)).astype(dtype)
        frame[prefix + "velocity"] = rng.uniform(-1, 1, (size, 6)).astype(dtype)
    frame["dt"] = rng.uniform(0.01, 0.4, size).astype(dtype)
    frame["valid"] = np.ones(size, bool)
    return frame


def _matrix(quat):
    mujoco.mju_normalize4(quat)
    matrix = np.empty(9)
    mujoco.mju_quat2Mat(matrix, quat)
    return matrix.reshape(3, 3)


def _reference(frame, row):
    pos, quat, vel, origin, orientation, motion = (
        frame[key][row].astype(float) for key in
        ("xpos", "xquat", "velocity", "target_xpos", "target_xquat", "target_velocity")
    )
    axes = _matrix(orientation).T
    relative = axes @ _matrix(quat)
    local = np.empty(4)
    rotation = np.empty(3)
    mujoco.mju_mat2Quat(local, relative.ravel())
    mujoco.mju_quat2Vel(rotation, local, 1.0)
    position = axes @ (pos - origin)
    linear = axes @ (vel[:3] - motion[:3]) + np.cross(position, axes @ motion[3:])
    return np.r_[position, rotation, linear, axes @ (vel[3:] - motion[3:])]


def _check(actual, expected, dtype):
    assert actual.shape == expected.shape and actual.dtype == dtype
    bound = 16 * np.finfo(dtype).eps * (1 + np.abs(expected))
    ratio = np.max(np.abs(actual.astype(float) - expected) / bound)
    assert ratio <= 1, ratio
    return ratio


def test_matrix_and_scalar_history(dtype):
    size = 129
    state = None
    samples = [[] for _ in range(size)]
    for step in range(6):
        frame = _frame(dtype, size, step)
        frame["valid"][:] = (np.arange(size) + step) % 5 != 0
        reset = [0, 17, 128] if step == 3 else []
        error = np.zeros((size, 12))
        duration = np.zeros(size)
        integral, rms, peak = (np.zeros_like(error) for _ in range(3))
        for row, history in enumerate(samples):
            if row in reset:
                history.clear()
            if frame["valid"][row]:
                error[row] = _reference(frame, row)
                history.append((float(frame["dt"][row]), error[row]))
            if history:
                duration[row] = sum(time for time, _ in history)
                for component in range(12):
                    total = sum(time * value[component] ** 2 for time, value in history)
                    integral[row, component] = total
                    rms[row, component] = math.sqrt(total / duration[row])
                    peak[row, component] = max(abs(value[component]) for _, value in history)
        result = trajectory_error_view(**frame, state=state, reset_ids=reset)
        state = result.state
        for actual, expected in zip((result.error, result.rms, *state),
                                    (error, rms, duration, integral, peak), strict=True):
            _check(actual, expected, dtype)


def test_reference_comoving_offset(dtype):
    frame = _frame(dtype)
    frame["target_xpos"][:] = [1, 2, 3]
    frame["xpos"][:] = [3, 1, 3]
    frame["target_velocity"][:] = [3, -2, 1, 0, 0, 4]
    frame["velocity"][:] = [7, 6, 1, 0, 0, 4]
    result = trajectory_error_view(**frame)
    np.testing.assert_array_equal(result.error[:, 6:], 0)
    np.testing.assert_array_equal(result.state.max_abs[:, 6:], 0)


def test_opposite_quaternions(dtype):
    frame = _frame(dtype, 7)
    frame["xquat"] = -frame["target_xquat"]
    result = trajectory_error_view(**frame)
    np.testing.assert_array_equal(result.error[:, 3:6], 0)
    np.testing.assert_array_equal(result.rms[:, 3:6], 0)


def test_short_arc_and_half_turn(dtype):
    frame = _frame(dtype, 4)
    frame["target_xquat"][:] = [1, 0, 0, 0]
    frame["xquat"][:] = [[-1, 0, 0, 1], [1, 0, 0, -1], [0, 0, 1, 0], [0, 0, -1, 0]]
    expected = np.array([[0, 0, -np.pi / 2]] * 2 + [[0, np.pi, 0]] * 2)
    _check(trajectory_error_view(**frame).error[:, 3:6], expected, dtype)


def test_common_rigid_transform(dtype):
    frame = _frame(dtype, 7)
    expected = np.stack([_reference(frame, row) for row in range(7)])
    _check(trajectory_error_view(**frame).error, expected, dtype)
    transform = np.array([0.5, 0.5, 0.5, 0.5])
    rotation = _matrix(transform)
    for prefix in ("", "target_"):
        pos = frame[prefix + "xpos"]
        pos[:] = pos @ rotation.T + [1, -2, 0.5]
        vectors = frame[prefix + "velocity"].reshape(-1, 3)
        vectors[:] = vectors @ rotation.T
        for quat in frame[prefix + "xquat"]:
            rotated = np.empty(4)
            mujoco.mju_mulQuat(rotated, transform, quat.astype(float))
            quat[:] = rotated
    after = trajectory_error_view(**frame)
    _check(after.error, expected, dtype)
    _check(after.state.squared_integral, frame["dt"][:, None] * expected**2, dtype)


def test_interruption_and_reset(dtype):
    frame = _frame(dtype, 3)
    previous = trajectory_error_view(**frame)
    saved = [field.copy() for field in previous.state]
    frame["valid"][:] = False
    for key, field in frame.items():
        if key != "valid":
            field.fill(np.nan)
    with np.errstate(all="raise"):
        paused = trajectory_error_view(**frame, state=previous.state, reset_ids=[1, 1])
    np.testing.assert_array_equal(paused.error, 0)
    for original, prior, current in zip(saved, previous.state, paused.state, strict=True):
        np.testing.assert_array_equal(prior, original)
        np.testing.assert_array_equal(current[[0, 2]], original[[0, 2]])
        np.testing.assert_array_equal(current[1], 0)
        assert not np.shares_memory(prior, current)
    np.testing.assert_array_equal(paused.rms[1], 0)
    np.testing.assert_array_equal(paused.rms[[0, 2]], previous.rms[[0, 2]])


def test_unequal_duration_and_zero_weight(dtype):
    frame = _frame(dtype)
    frame["target_xquat"][:] = [1, 0, 0, 0]
    frame["target_xpos"][:] = 0
    state = None
    for duration, value in [(1, -4), (3, 2), (0, 99)]:
        frame["dt"][:] = duration
        frame["xpos"][:, 0] = value
        result = trajectory_error_view(**frame, state=state)
        state = result.state
    assert result.error[0, 0] == 99
    assert state.duration[0] == 4
    assert state.squared_integral[0, 0] == 28
    assert state.max_abs[0, 0] == 4
    _check(result.rms[:, 0], np.array([math.sqrt(7)]), dtype)


def test_invalid_inputs(dtype):
    frame = _frame(dtype)
    with pytest.raises(IndexError):
        trajectory_error_view(**frame, reset_ids=[-1])
    with pytest.raises(ValueError):
        trajectory_error_view(**frame, reset_ids=[0.5])
    frame["dt"][:] = -1
    with pytest.raises(ValueError):
        trajectory_error_view(**frame)


_WRITES = ("error", "rms", "duration", "squared_integral", "max_abs")


def _compare(name, actual, expected):
    assert actual.dtype == expected.dtype == np.float32 and actual.shape == expected.shape
    difference = np.abs(actual.astype(float) - expected)
    bound = 16 * float(np.finfo(np.float32).eps) * (1 + np.abs(expected.astype(float)))
    ratio = difference / bound
    worst = np.unravel_index(ratio.argmax(), ratio.shape)
    assert ratio.max() <= 1, (name, worst, actual[worst], expected[worst])


@pytest.fixture(params=[pytest.param("nki", marks=pytest.mark.simulator),
                        pytest.param("trn2", marks=pytest.mark.compiled)])
def advance(request, monkeypatch, tmp_path):
    from neuron_sim.runtime import conv as _conv
    from neuron_sim.sensors.observation.trajectory_error_view import kernel
    from tests.support.kernel_contract_checks import simulator_only

    model = Model(Option(), {}, {}, {}, np.float32)
    program = kernel.build(model)
    assert program.writes == _WRITES and program.sbuf_peak <= 212984
    batches = count()
    if request.param == "trn2":
        from tests.support import compiled

    def run(data):
        if request.param == "nki":
            with simulator_only():
                result, info = _conv.run_segment(model, data, "trajectory_error_view")
            assert info["executed"] == "simulator" and info["kernel_module"] == ops.label("trajectory_error_view",
                                                                                         "kernel")
            assert info["instructions"]["DMA"] == 17 * ((data.nenv + 127) // 128)
            for name in set(program.reads) - set(_WRITES):
                assert getattr(result, name) is getattr(data, name)
            return result
        chunks = {name: [] for name in _WRITES}
        for args in program.batches(data):
            folder = tmp_path / str(next(batches))
            folder.mkdir()
            neff, outputs = compiled.compile_trn2(program.function, *args, artifacts_dir=str(folder),
                                                  simulate_compiled=True)
            size = Path(neff).stat().st_size
            assert size > 0
            for name, output in zip(_WRITES, outputs, strict=True):
                tail = getattr(data, name).shape[1:]
                assert output.shape == (128, 1, 1, 1 if not tail else tail[0])
                chunks[name].append(output.reshape(128, *tail))
        assert len(chunks["error"]) == (data.nenv + 127) // 128
        return data.replace(**{name: np.concatenate(parts)[:data.nenv] for name, parts in chunks.items()})

    state = reference = None

    def step(frame, reset_ids=()):
        nonlocal state, reference
        expected = trajectory_error_view(**frame, state=reference, reset_ids=reset_ids)
        reference = expected.state
        original_state = None if state is None else tuple(value.copy() for value in state)
        data = kernel.bind(**frame, state=state, reset_ids=reset_ids)
        for name, value in frame.items():
            assert getattr(data, name) is value
        if original_state is not None:
            for name, value in zip(_WRITES[2:], original_state, strict=True):
                np.testing.assert_array_equal(getattr(data, name), value)
        saved = {name: getattr(data, name).copy() for name in program.reads}
        result = run(data)
        for name, original in saved.items():
            np.testing.assert_array_equal(getattr(data, name), original)
        for name, value in zip(_WRITES, (expected.error, expected.rms, *reference), strict=True):
            _compare(name, getattr(result, name), value)
        np.testing.assert_array_equal(result.error[~frame["valid"]], 0)
        paused = ~frame["valid"] | (frame["dt"] == 0)
        paused[list(reset_ids)] = False
        for name in _WRITES[2:]:
            output = getattr(result, name)
            assert not np.shares_memory(output, getattr(data, name))
            np.testing.assert_array_equal(output[paused], saved[name][paused])
        state = kernel.TrajectoryErrorState(result.duration, result.squared_integral, result.max_abs)
        return result

    return step


def test_dynamic_tail(advance):
    for step in range(3):
        frame = _frame(np.float32, 129, step)
        frame["valid"][:] = (np.arange(129) + step) % 5 != 0
        for name, values in frame.items():
            if name != "valid":
                values[~frame["valid"]] = np.nan
        advance(frame, [1, 128] if step == 1 else [])


def test_kernel_comoving_offset(advance):
    frame = _frame(np.float32)
    frame["target_xpos"][:] = [1, 2, 3]
    frame["xpos"][:] = [3, 1, 3]
    frame["target_velocity"][:] = [3, -2, 1, 0, 0, 4]
    frame["velocity"][:] = [7, 6, 1, 0, 0, 4]
    result = advance(frame)
    np.testing.assert_array_equal(result.error[:, 6:], 0)
    np.testing.assert_array_equal(result.max_abs[:, 6:], 0)


def test_shortest_arc(advance):
    frame = _frame(np.float32, 7)
    frame["target_xquat"][:6] = [2, 0, 0, 0]
    frame["xquat"][:6] = [[-1, 0, 0, 1], [1, 0, 0, -1], [0, -1, 1, 0], [0, 1, -1, 0],
                          [0, 0, 1, -2], [0, 0, 0, 0]]
    frame["xquat"][6] = -frame["target_xquat"][6]
    rotation = advance(frame).error[:, 3:6]
    np.testing.assert_array_equal(rotation[:4:2], rotation[1:4:2])
    assert rotation[2, 0] > 0 and rotation[4, 2] > 0


def test_common_rotation(advance):
    frame = _frame(np.float32, 7)
    before = trajectory_error_view(**frame)
    transform = np.full(4, .5)
    for prefix in ("", "target_"):
        for name in ("xpos", "velocity"):
            vectors = frame[prefix + name].reshape(-1, 3)
            vectors[:] = vectors[:, [2, 0, 1]]
        for quat in frame[prefix + "xquat"]:
            rotated = np.empty(4)
            mujoco.mju_mulQuat(rotated, transform, quat.astype(float))
            quat[:] = rotated
    _compare("invariant", advance(frame).error, before.error)


def test_interruption_reset_recovery(advance):
    advance(_frame(np.float32, 7))
    frame = _frame(np.float32, 7, 1)
    frame["valid"][:] = False
    for name, values in frame.items():
        if name != "valid":
            values.fill(np.nan)
    paused = advance(frame, [2, 2])
    for name in _WRITES:
        np.testing.assert_array_equal(getattr(paused, name)[2], 0)
    advance(_frame(np.float32, 7, 2), [4])


def test_unequal_and_zero_time(advance):
    frame = _frame(np.float32)
    frame["target_xquat"][:] = [1, 0, 0, 0]
    frame["target_xpos"][:] = 0
    for duration, position in ((1, -4), (3, 2), (0, 99)):
        frame["dt"][:] = duration
        frame["xpos"][:, 0] = position
        result = advance(frame)
    assert result.error[0, 0] == 99 and result.max_abs[0, 0] == 4
    assert result.duration[0] == 4 and result.squared_integral[0, 0] == 28
