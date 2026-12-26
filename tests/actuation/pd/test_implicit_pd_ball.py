"""Rotation-matrix and dense end-velocity references for ball-joint PD, then the kernel against the reference.

The kernel tests cover runtime binding, local-frame rotation and coupled post-limit response on the NKI
simulator, and physical batches in the trn2 compiler's instruction simulator.
"""

from pathlib import Path

import mujoco
import numpy as np
import pytest

from neuron_sim.actuation.pd.implicit_pd_ball import reference as implicit_pd_ball
from neuron_sim.actuation.pd.implicit_pd_ball import reference as numpy_ref
from tests.support import fixtures as testing

CHANGES = {
    "target_qpos": [1, -2, 3, 4], "target_qvel": [2, 1, -3],
    "inertia": [[5, -1, 1], [-1, 2, 0], [1, 0, 4]],
    "kp": [0, 3, 4], "kd": [2, 0, 6], "force_min": [2, 1, 3], "force_max": [-1, -2, -3],
    "enabled": [False, True, False], "qpos": [-1, 2, 1, 0], "qvel": [-1, 3, 2],
    "qfrc_applied": [2, 3, -2], "timestep": 0.25,
}


def _inputs(dtype, nenv=1):
    def batch(values):
        return np.repeat(np.array(values, dtype=dtype)[None], nenv, axis=0)

    return dict(
        inertia=batch([[3, 1, -0.5], [1, 4, 0.75], [-0.5, 0.75, 2]]),
        qpos=batch([0.5, -0.5, 0.5, 0.5]), target_qpos=batch([2, 1, -3, 4]),
        qvel=batch([1, -2, 0.5]), target_qvel=batch([-1, 0.25, 2]),
        kp=batch([6, 2, 9]), kd=batch([1, 3, 2]), qfrc_applied=batch([-2, 1, 3]),
        timestep=np.arange(1, nenv + 1, dtype=dtype) / 8,
        force_min=batch([-np.inf] * 3), force_max=batch([np.inf] * 3),
        enabled=np.ones((nenv, 3), dtype=bool),
    )


def _matrix(quat):
    result = np.empty(9)
    mujoco.mju_quat2Mat(result, quat / np.hypot.reduce(quat))
    return result.reshape(3, 3)


def _log(rotation):
    skew = rotation - rotation.T
    vector = skew[[2, 0, 1], [1, 2, 0]]
    length = np.linalg.norm(vector)
    if length:
        return vector * (np.arctan2(length, np.trace(rotation) - 1) / length)
    if np.trace(rotation) > 0:
        return np.zeros(3)
    column = (rotation + np.eye(3))[:, np.argmax(np.diag(rotation))]
    return np.pi * column / np.linalg.norm(column)


def _reference(inertia, qpos, qvel, target_qpos, target_qvel, kp, kd, qfrc_applied, timestep,
               force_min, force_max, enabled):
    valid = enabled.astype(bool)
    if all(np.isfinite(quat).all() and quat.any() for quat in (qpos, target_qpos)):
        error = _log(_matrix(qpos).T @ _matrix(target_qpos))
    else:
        error = np.zeros(3)
        valid[:] = False
    identity = np.eye(3)
    system = np.block([
        [inertia, -timestep * identity],
        [np.diag(valid * (kd + timestep * kp)), identity],
    ])
    rhs = np.concatenate([inertia @ qvel + timestep * qfrc_applied, valid * (kp * error + kd * target_qvel)])
    raw = np.linalg.solve(system, rhs)[3:]
    torque = np.where(valid, np.maximum(force_min, np.minimum(raw, force_max)), 0)
    return error, raw, torque, np.linalg.solve(inertia, torque + qfrc_applied), valid


def _compare(actual, reference, segment, field, dtype, scale=None):
    if dtype == np.float64:
        testing.assert_fields({field: actual}, {field: reference}, segment, dtype=dtype)
        return
    reference = np.asarray(reference, dtype=np.float64)
    assert actual.dtype == np.float32 and actual.shape == reference.shape
    magnitude = np.abs(reference) if scale is None else scale
    ratio = np.max(np.abs(actual - reference) / (16 * np.finfo(np.float32).eps * (magnitude + 1)))
    assert ratio <= 1, (field, ratio)


def _reference_check(inputs):
    dtype = inputs["inertia"].dtype
    original = {name: value.copy() for name, value in inputs.items()}
    rows = [_reference(**{name: value[index].astype(np.float64) for name, value in inputs.items()})
            for index in range(len(inputs["inertia"]))]
    expected = [np.stack(column) for column in zip(*rows, strict=True)]
    result = implicit_pd_ball.step(**inputs)
    for name, value in original.items():
        np.testing.assert_array_equal(inputs[name], value)
    fields = [("integrate_euler", "qpos"), ("actuation", "actuator_force"),
              ("actuation", "actuator_force"), ("solve_m", "qacc_smooth")]
    for actual, reference, (segment, field) in zip(result[:-1], expected[:-1], fields, strict=True):
        _compare(actual, reference, segment, field, dtype)
    _, raw, torque, qacc, valid = result
    np.testing.assert_array_equal(valid, expected[-1], strict=True)
    np.testing.assert_array_equal(raw[~valid], 0)
    np.testing.assert_array_equal(torque[~valid], 0)
    balance = (inputs["inertia"] @ qacc[..., None])[..., 0]
    terms = inputs["inertia"] * expected[3][:, None, :]
    scale = np.abs(terms).sum(axis=2) + np.abs(expected[2]) + np.abs(inputs["qfrc_applied"]).astype(np.float64)
    _compare(balance, torque + inputs["qfrc_applied"], "solve_m", "solve_m_residual", dtype, scale)
    return result


@pytest.mark.parametrize("dtype", [np.float64, np.float32])
def test_local_frame_and_antipodes(dtype):
    inputs = _inputs(dtype, 4)
    inputs["qpos"][1::2] *= -1
    inputs["target_qpos"][2:] *= -1
    inputs["timestep"][:] = 0.125
    for field in _reference_check(inputs):
        np.testing.assert_array_equal(field, np.repeat(field[:1], 4, axis=0))


@pytest.mark.parametrize("dtype", [np.float64, np.float32])
def test_quaternion_scale(dtype):
    inputs = _inputs(dtype, 3)
    inputs["timestep"][:] = 0.125
    limits = np.finfo(dtype)
    for name in ("qpos", "target_qpos"):
        inputs[name][1] *= limits.tiny
        inputs[name][2] *= -limits.max / 8
    for field in _reference_check(inputs):
        np.testing.assert_array_equal(field[0], field[1])


@pytest.mark.parametrize("dtype", [np.float64, np.float32])
@pytest.mark.parametrize("axis", [[-1, 0, 0], [1, -3, 2], [-1, 1, 0], [0, 0, -1]])
def test_half_turn(dtype, axis):
    inputs = _inputs(dtype, 2)
    inputs["qpos"][:] = [1, 0, 0, 0]
    inputs["target_qpos"][:] = [0, *axis]
    inputs["target_qpos"][1] *= -1
    error = _reference_check(inputs)[0]
    np.testing.assert_array_equal(error[0], error[1])


@pytest.mark.parametrize("dtype", [np.float64, np.float32])
def test_half_turn_in_rotated_frame(dtype):
    inputs = _inputs(dtype, 2)
    inputs["qpos"] = [1, 3, 5, 7]
    inputs["target_qpos"][:] = [[3, -1, -7, 5], [-3, 1, 7, -5]]
    error = implicit_pd_ball.step(**inputs)[0]
    _compare(error, [[np.pi, 0, 0]] * 2, "integrate_euler", "qpos", dtype)


@pytest.mark.parametrize("dtype", [np.float64, np.float32])
@pytest.mark.parametrize("scalar", [-0.001, 0.001])
def test_either_side_of_pi(dtype, scalar):
    inputs = _inputs(dtype)
    inputs["qpos"][:] = [1, 0, 0, 0]
    inputs["target_qpos"][:] = [scalar, 0, -1, 0]
    error = _reference_check(inputs)[0]
    assert scalar * error[0, 1] < 0


@pytest.mark.parametrize("dtype", [np.float64, np.float32])
def test_stationary_antipodes(dtype):
    inputs = _inputs(dtype)
    inputs["target_qpos"] = -inputs["qpos"]
    for name in ("qvel", "target_qvel", "qfrc_applied"):
        inputs[name].fill(0)
    for value in _reference_check(inputs)[:-1]:
        np.testing.assert_array_equal(value, 0)


@pytest.mark.parametrize("dtype", [np.float64, np.float32])
@pytest.mark.parametrize("zero", [("kp",), ("kd",), ("kp", "kd"), ("qfrc_applied",)])
def test_feedback_terms(dtype, zero):
    inputs = _inputs(dtype)
    for name in zero:
        inputs[name].fill(0)
    _reference_check(inputs)


@pytest.mark.parametrize("dtype", [np.float64, np.float32])
@pytest.mark.parametrize("axis", [0, 1, 2])
def test_saturation_rebuilds_response(dtype, axis):
    inputs = _inputs(dtype)
    _, raw, _, trial, _ = _reference_check(inputs)
    inputs["force_min"][0, axis] = -0.25
    inputs["force_max"][0, axis] = 0.25
    _, limited_raw, torque, actual, _ = _reference_check(inputs)
    np.testing.assert_array_equal(raw, limited_raw)
    assert abs(torque[0, axis]) == 0.25
    assert np.all(actual != trial)


@pytest.mark.parametrize("dtype", [np.float64, np.float32])
def test_mixed_batch(dtype):
    inputs = _inputs(dtype, 7)
    rng = np.random.default_rng(19)
    for name in ("qpos", "target_qpos", "qvel", "target_qvel", "qfrc_applied"):
        inputs[name][:] = rng.normal(size=inputs[name].shape)
    inputs["inertia"][0] = np.eye(3)
    inputs["enabled"][::2, 1] = False
    inputs["enabled"][1] = False
    inputs["force_min"][:] = [-1, 1, -2]
    inputs["force_max"][:] = [2, 3, -1]
    _, _, torque, _, valid = _reference_check(inputs)
    np.testing.assert_array_equal(torque[~valid], 0)


@pytest.mark.parametrize("dtype", [np.float64, np.float32])
def test_fixed_torque_and_disabled_axis(dtype):
    inputs = _inputs(dtype)
    inputs["enabled"][0, 1] = False
    inputs["force_min"][:] = inputs["force_max"][:] = [0.5, 2, -1]
    torque = _reference_check(inputs)[2]
    np.testing.assert_array_equal(torque, [[0.5, 0, -1]])


@pytest.mark.parametrize("dtype", [np.float64, np.float32])
def test_invalid_orientation_is_local(dtype):
    inputs = _inputs(dtype, 4)
    inputs["qpos"][0] = 0
    inputs["target_qpos"][1, 2] = np.nan
    inputs["qpos"][2, 1] = np.inf
    error, raw, torque, _, valid = _reference_check(inputs)
    for value in (error, raw, torque, valid):
        np.testing.assert_array_equal(value[:3], 0)
    assert valid[3].all()


def _batch(count):
    inputs = _inputs(np.float32, count)
    inputs["timestep"][:] = (1 + np.arange(count) % 7) / 64
    inputs["qfrc_applied"][:, 0] += np.arange(count) / 128
    if count >= 7:
        inputs["target_qpos"][1] *= -1
        inputs["qpos"][2] *= -1
        for value in inputs.values():
            if value.ndim == 1 or value is inputs["qfrc_applied"]:
                value[1:3] = value[0]
        inputs["force_max"][3] = 0.25
        inputs["force_min"][3] = -0.25
        inputs["enabled"][4] = False
        inputs["enabled"][5, 1] = False
        inputs["force_min"][5] = inputs["force_max"][5] = [1, 2, -3]
    if count >= 17:
        inputs["qpos"][6:10] = [1, 0, 0, 0]
        inputs["target_qpos"][6:10] = [[0, -1, 1, 0], [0, 1, -1, 0], [.001, 0, -1, 0], [-.001, 0, -1, 0]]
        inputs["qpos"][10] = 0
        inputs["target_qpos"][11, 1] = np.nan
        inputs["qpos"][12, 2] = np.inf
        inputs["target_qpos"][13] *= np.finfo(np.float32).tiny
        inputs["target_qpos"][14] *= -np.finfo(np.float32).max / 8
        inputs["target_qpos"][15] = -inputs["qpos"][15]
        for field in ("qvel", "target_qvel", "qfrc_applied"):
            inputs[field][15] = 0
    return inputs


def _check(inputs, actual):
    from neuron_sim.actuation.pd.implicit_pd_ball import kernel as ball

    expected = numpy_ref.step(**inputs)
    np.testing.assert_array_equal(actual[-1], expected[-1], strict=True)
    valid = expected[-1]
    for name, got, ref in zip(ball.BINDING.writes[:-1], actual[:-1], expected[:-1], strict=True):
        assert got.dtype == ref.dtype == np.float32 and got.shape == ref.shape
        exact = ref == 0
        if name in ("unlimited_force", "actuator_force"):
            exact |= ~valid
        if name == "actuator_force":
            exact |= (inputs["force_min"] == inputs["force_max"])
        finite = np.isfinite(ref)
        np.testing.assert_array_equal(got[exact | ~finite], ref[exact | ~finite], strict=True)
        assert np.isfinite(got[finite]).all()
        ratio = np.zeros_like(ref, dtype=np.float64)
        target = ref[finite].astype(np.float64)
        ratio[finite] = np.abs(got[finite] - target) / (1 + np.abs(target))
        env, axis = np.unravel_index(ratio.argmax(), ratio.shape)
        fraction = ratio.max() / (16 * np.finfo(np.float32).eps)
        report = f"{name} n={len(valid)} env={env} axis={axis} ratio={ratio.max():.10g} fraction={fraction:.10g}"
        assert fraction <= 1, report
    if len(valid) >= 7 and np.array_equal(inputs["target_qpos"][1], -inputs["target_qpos"][0]):
        for field in actual:
            np.testing.assert_array_equal(field[1:3], np.repeat(field[:1], 2, axis=0))


def _run(kernel, inputs, launch):
    from neuron_sim.actuation.pd.implicit_pd_ball import kernel as ball

    data = ball.bind(**inputs)
    chunks = []
    for index, args in enumerate(kernel.batches(data)):
        outputs = launch(index, args)
        assert len(outputs) == 5
        for tile in outputs:
            assert tile.shape == (128, kernel.G, 3, 1) and tile.dtype == np.float32
        assert np.isin(outputs[-1], [0, 1]).all()
        chunks.append(outputs)
    assert len(chunks) == (data.nenv + 128 * kernel.G - 1) // (128 * kernel.G)
    result = [np.concatenate(parts).reshape(-1, 3)[:data.nenv] for parts in zip(*chunks, strict=True)]
    result[-1] = result[-1].astype(bool)
    _check(inputs, result)
    return result


def _rebind(kernel, count, field, run):
    inputs = _batch(count)
    before = run(kernel, inputs, "before")
    inputs[field][-1] = CHANGES[field]
    after = run(kernel, inputs, "after")
    for old, new in zip(before, after, strict=True):
        np.testing.assert_array_equal(old[:-1], new[:-1], strict=True)
    assert not np.array_equal(before[3][-1], after[3][-1])


def _simulate(kernel, inputs, label=None):
    return _run(kernel, inputs, lambda index, args: kernel.simulate_batch(*args))


@pytest.mark.simulator
@pytest.mark.parametrize("field", CHANGES)
def test_rebind(field):
    from neuron_sim.actuation.pd.implicit_pd_ball import kernel as ball

    _rebind(ball.build(), 129, field, _simulate)


@pytest.mark.simulator
@pytest.mark.parametrize("count", [1, 7, 129, 257])
def test_mixed(count):
    from neuron_sim.actuation.pd.implicit_pd_ball import kernel as ball

    inputs = _batch(count)
    actual = _simulate(ball.build(), inputs)
    reference = _reference(**{key: value[0].astype(np.float64) for key, value in inputs.items()})
    for field, target in zip(actual[:-1], reference[:-1], strict=True):
        assert np.all(np.abs(field[0] - target) <= 16 * np.finfo(np.float32).eps * (1 + np.abs(target)))


@pytest.mark.simulator
def test_rotated_half_turn_and_broadcast():
    from neuron_sim.actuation.pd.implicit_pd_ball import kernel as ball

    result = ball.step(np.eye(3, dtype=np.float32)[None], [1, 3, 5, 7], 0, [3, -1, -7, 5], 0, 0, 0, 0, .125)
    assert abs(result[0][0, 0] - np.pi) <= 16 * np.finfo(np.float32).eps * (1 + np.pi)
    np.testing.assert_array_equal(result[0][0, 1:], 0)
    for field in result[1:4]:
        np.testing.assert_array_equal(field, 0)


@pytest.mark.simulator
def test_padding_and_real_simulator(monkeypatch):
    import nki

    from neuron_sim.runtime import conv as _conv
    from neuron_sim.actuation.pd.implicit_pd_ball import kernel as ball

    kernel = ball.build(G=2)
    assert 0 < kernel.sbuf_peak <= _conv.CAPACITY
    args = next(kernel.batches(ball.bind(**_batch(7))))
    launches = []
    simulate = nki.simulate

    def trace(function):
        launches.append(function)
        return simulate(function)

    def forbidden(*args, **kwargs):
        pytest.fail("simulator must not run the reference")

    monkeypatch.setattr(nki, "simulate", trace)
    monkeypatch.setattr(numpy_ref, "step", forbidden)
    original = kernel.simulate_batch(*args)
    for tile in args:
        tile.reshape(256, -1)[7:] = tile.reshape(256, -1)[3]
    changed = kernel.simulate_batch(*args)
    assert launches == [kernel.function] * 2
    for first, second in zip(original, changed, strict=True):
        np.testing.assert_array_equal(first.reshape(-1, 3)[:7], second.reshape(-1, 3)[:7], strict=True)


@pytest.mark.simulator
def test_random_coupled():
    from neuron_sim.actuation.pd.implicit_pd_ball import kernel as ball

    rng = np.random.default_rng(119)
    inputs = _batch(2049)
    for name in ("qpos", "target_qpos", "qvel", "target_qvel", "qfrc_applied"):
        inputs[name][:] = rng.normal(size=inputs[name].shape)
    factors = rng.uniform(-.5, .5, inputs["inertia"].shape)
    inputs["inertia"][:] = factors @ factors.transpose(0, 2, 1) + np.eye(3)
    inputs["enabled"][:] = rng.random(inputs["enabled"].shape) > .2
    inputs["force_min"][:] = -1
    inputs["force_max"][:] = 1
    _simulate(ball.build(G=4), inputs)


@pytest.fixture
def compiled(tmp_path, monkeypatch):
    monkeypatch.setenv("NEURON_PLATFORM_TARGET_OVERRIDE", "trn2")
    monkeypatch.setenv("NEURON_LOGICAL_NC_CONFIG", "1")
    from tests.support import compiled

    def run(kernel, inputs, label):
        def launch(index, args):
            folder = tmp_path / label / str(index)
            folder.mkdir(parents=True)
            neff, outputs = compiled.compile_trn2(
                kernel.function, *args, artifacts_dir=str(folder), simulate_compiled=True,
            )
            size = Path(neff).stat().st_size
            assert size > 0 and outputs is not None
            return outputs

        return _run(kernel, inputs, launch)

    return run


@pytest.mark.compiled
@pytest.mark.parametrize("field", CHANGES)
def test_compiled_rebind(field, compiled):
    from neuron_sim.actuation.pd.implicit_pd_ball import kernel as ball

    _rebind(ball.build(), 129 if field in ("target_qpos", "force_max") else 7, field, compiled)


@pytest.mark.compiled
@pytest.mark.parametrize("count", [1, 7, 129, 257])
def test_compiled_mixed(count, compiled):
    from neuron_sim.actuation.pd.implicit_pd_ball import kernel as ball

    compiled(ball.build(), _batch(count), "mixed")
