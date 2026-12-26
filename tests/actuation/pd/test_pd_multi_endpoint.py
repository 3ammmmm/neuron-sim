"""Generalized-coordinate reference and closed forms for shared endpoint drives.

Shared endpoint feedback, including replay of one scheduled trn2 program.
"""

import subprocess
from importlib.util import find_spec
from pathlib import Path

import mujoco
import numpy as np
import pytest

from tests.support import fixtures as testing
from neuron_sim.actuation.pd.pd_multi_endpoint import reference as pd_multi_endpoint
from neuron_sim.actuation.pd.pose_implicit_pd import reference as pose_implicit_pd
from neuron_sim.actuation.pd.pd_multi_endpoint import reference as numpy_ref
from tests.support import compiled
from tests.support.chip_probe import resources


def _compare(actual, reference, field):
    expected = np.asarray(reference, dtype=float)
    assert actual.shape == expected.shape
    if actual.dtype == np.float32:
        bound = 16 * np.finfo(np.float32).eps * (np.abs(expected) + 1)
        ratio = np.max(np.abs(actual.astype(float) - expected) / bound)
        assert ratio <= 1, (field, ratio)
    else:
        segment = {"qpos": "integrate_euler", "qvel": "integrate_euler", "qacc_smooth": "solve_m"}
        testing.assert_fields({field: actual}, {field: expected}, segment.get(field, "actuation"))


def _inputs(dtype, nenv=1, ntask=3, nv=4):
    rng = np.random.default_rng(95)

    def sample(*shape):
        return rng.uniform(-0.5, 0.5, (nenv, *shape)).astype(dtype)

    def quat():
        value = sample(ntask, 4)
        return value / np.linalg.norm(value, axis=-1, keepdims=True)

    basis = sample(nv, nv)
    mass = basis @ basis.swapaxes(1, 2) + np.eye(nv, dtype=dtype)
    return dict(xpos=sample(ntask, 3), target_xpos=sample(ntask, 3), xquat=quat(), target_xquat=quat(),
                jac=sample(ntask, nv, 6), qvel=sample(nv), mass_response=mass, timestep=0.1 + sample() / 8,
                kp=1 + sample(ntask, 6), kd=1 + sample(ntask, 6), target_vel=sample(ntask, 6),
                enabled=sample(ntask) > -0.3, weight=1 + sample(ntask),
                force_min=sample(nv) - 0.5, force_max=sample(nv) + 0.5)


def _dense(xpos, target_xpos, xquat, target_xquat, jac, qvel, mass_response, timestep,
           kp, kd, target_vel, enabled, weight, force_min, force_max):
    angular = np.empty_like(xpos)
    for index, (current, goal) in enumerate(zip(xquat, target_xquat, strict=True)):
        current = current / np.linalg.norm(current)
        local, frame = np.empty(3), np.empty(9)
        mujoco.mju_subQuat(local, goal / np.linalg.norm(goal), current)
        mujoco.mju_quat2Mat(frame, current)
        angular[index] = frame.reshape(3, 3) @ local
    error = np.column_stack((target_xpos - xpos, angular))
    rows = np.vstack([block.T for block in jac])
    response = rows @ mass_response @ rows.T
    valid = ((np.diag(response).reshape(error.shape) > 0) & (kp + kd > 0)
             & (enabled & (weight > 0))[:, None])
    gain = valid * weight[:, None]
    bias = (gain * (kp * error + kd * target_vel)).ravel()
    slope = np.diag((gain * (kd + timestep * kp)).ravel())
    advance = timestep * mass_response @ rows.T
    prediction = np.linalg.solve(np.eye(qvel.size) + advance @ slope @ rows, qvel + advance @ bias)
    unlimited = bias - slope @ rows @ prediction
    raw = rows.T @ unlimited
    submitted = np.minimum(force_max, np.maximum(force_min, raw))
    submitted[(np.diag(mass_response) == 0) | ~np.any(rows[valid.ravel()], axis=0)] = 0
    qacc = mass_response @ submitted
    end = qvel + timestep * qacc
    velocity = (rows @ end).reshape(error.shape)
    feedback = (bias - slope @ velocity.ravel()).reshape(error.shape)
    return (error, response, unlimited.reshape(error.shape), raw, submitted, qacc, end, velocity,
            error - timestep * velocity, feedback, valid)


def _reference_check(inputs):
    before = {key: value.copy() for key, value in inputs.items()}
    references = [_dense(**{key: value[index].astype(bool if key == "enabled" else float)
                            for key, value in before.items()}) for index in range(len(inputs["qvel"]))]
    expected = tuple(map(np.stack, zip(*references, strict=True)))
    result = pd_multi_endpoint.step(**inputs)
    fields = ("qpos", "qacc_smooth", "actuator_force", "qfrc_actuator", "qfrc_actuator", "qacc_smooth",
              "qvel", "qvel", "qpos", "actuator_force")
    for actual, reference, field in zip(result[:-1], expected[:-1], fields, strict=True):
        assert actual.dtype == inputs["mass_response"].dtype
        _compare(actual, reference, field)
    assert result.valid.dtype == bool
    np.testing.assert_array_equal(result.valid, expected[-1])
    for force in (result.unlimited_feedback, result.feedback):
        np.testing.assert_array_equal(force[~result.valid], 0)
    for key, value in before.items():
        np.testing.assert_array_equal(inputs[key], value)
    return result


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_mixed_batch(dtype):
    inputs = _inputs(dtype, 129)
    inputs["mass_response"][::5, -1, :] = 0
    inputs["mass_response"][::5, :, -1] = 0
    inputs["mass_response"][::17] = 0
    inputs["jac"][::3, 1] = inputs["jac"][::3, 0]
    inputs["weight"][::4, 2] = 0
    inputs["enabled"][::11] = False
    inputs["kp"][::7, :, :3] = inputs["kd"][::7, :, :3] = 0
    result = _reference_check(inputs)
    np.testing.assert_array_equal(result.qvel[::5, -1], inputs["qvel"][::5, -1])
    np.testing.assert_array_equal(result.qfrc_actuator[::5, -1], 0)
    np.testing.assert_array_equal(result.qvel[::17], inputs["qvel"][::17])


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_single_endpoint(dtype):
    inputs = _inputs(dtype, 7, 1)
    inputs["weight"][:] = 1
    result = _reference_check(inputs)
    single = {key: value[:, 0] if key in ("jac", "xpos", "xquat", "target_xpos", "target_xquat",
                                          "kp", "kd", "target_vel") else value
              for key, value in inputs.items() if key != "weight"}
    pose = pose_implicit_pd.step(**single)
    _compare(result.unlimited_feedback[:, 0], pose.feedback, "actuator_force")
    _compare(result.qfrc_actuator, pose.qfrc_actuator, "qfrc_actuator")
    _compare(result.qvel, pose.qvel, "qvel")
    np.testing.assert_array_equal(result.valid[:, 0], pose.valid)


def _pair(dtype, targets, **kwargs):
    jac = np.zeros((1, 2, 1, 6), dtype)
    jac[..., 0] = 1
    return pd_multi_endpoint.step(0, [1, 0, 0, 0], jac, [[0]], np.ones((1, 1, 1), dtype),
                                  [[value, 0, 0] for value in targets], [1, 0, 0, 0], 0, 1, 0, 1, **kwargs)


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("targets,weight,end", [([3, 3], [1, 1], 2), ([3, -3], [1, 1], 0),
                                                ([3, -3], [2, 1], 0.75), ([3, -3], [1, 0], 1.5)])
def test_shared_axis(dtype, targets, weight, end):
    result = _pair(dtype, targets, weight=weight)
    _compare(result.qvel, [[end]], "qvel")
    _compare(result.unlimited_feedback[..., 0], [weight * (np.asarray(targets) - end)], "actuator_force")
    np.testing.assert_array_equal(result.response[0, ::6, ::6], np.ones((2, 2)))


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("sign", [-1, 1])
def test_joint_clip_recomputes_feedback(dtype, sign):
    result = _pair(dtype, [3 * sign, 3 * sign], force_min=-1, force_max=1)
    _compare(result.unlimited_force, [[2 * sign]], "qfrc_actuator")
    np.testing.assert_array_equal(result.qfrc_actuator, [[sign]])
    np.testing.assert_array_equal(result.qvel, [[sign]])
    np.testing.assert_array_equal(result.feedback[..., 0], [[2 * sign, 2 * sign]])


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_disabled_ignores_nonzero_bounds(dtype):
    result = _pair(dtype, [1, 2], enabled=[False, False], force_min=1)
    assert not result.valid.any()
    np.testing.assert_array_equal(result.qfrc_actuator, 0)
    np.testing.assert_array_equal(result.qvel, 0)


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_rank_one_mass_null_direction(dtype):
    jac = np.zeros((1, 2, 2, 6), dtype)
    jac[0, 0, :, 0] = [1, -1]
    jac[0, 1, :, 0] = [1, 1]
    result = pd_multi_endpoint.step(0, [1, 0, 0, 0], jac, [[0, 0]], np.ones((1, 2, 2), dtype),
                                    [[9, 0, 0], [5, 0, 0]], [1, 0, 0, 0], 0, 1, 0, 1, force_max=[0.5, 2])
    np.testing.assert_array_equal(result.valid[..., 0], [[False, True]])
    np.testing.assert_array_equal(result.feedback[:, 0], 0)
    _compare(result.unlimited_force, [[1, 1]], "qfrc_actuator")
    _compare(result.qfrc_actuator, [[0.5, 1]], "qfrc_actuator")
    _compare(result.qvel, [[1.5, 1.5]], "qvel")
    _compare(result.feedback[..., 0], [[0, 2]], "actuator_force")


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_permutation_and_quaternion_sign(dtype):
    inputs = _inputs(dtype, 7)
    original = _reference_check(inputs)
    order = [2, 0, 1]
    for key in ("jac", "xpos", "xquat", "target_xpos", "target_xquat", "target_vel", "kp", "kd", "enabled", "weight"):
        inputs[key] = inputs[key][:, order]
    inputs["target_xquat"] *= -1
    permuted = _reference_check(inputs)
    _compare(permuted.feedback, original.feedback[:, order], "actuator_force")
    _compare(permuted.qvel, original.qvel, "qvel")


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_position_and_half_turn_share_axis(dtype):
    jac = np.zeros((1, 2, 1, 6), dtype)
    jac[0, 0, 0, 0] = jac[0, 1, 0, 4] = 1
    result = pd_multi_endpoint.step(0, [1, 0, 0, 0], jac, [[0]], np.ones((1, 1, 1), dtype),
                                    [1, 0, 0], [[1, 0, 0, 0], [0, 0, -1, 0]], 0, 1, 0, 1)
    _compare(result.qvel, [[(1 + np.pi) / 3]], "qvel")
    _compare(result.error[:, 1, 3:], [[0, np.pi, 0]], "qpos")


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("key,value", [("kp", -1), ("kd", np.nan), ("timestep", 0), ("weight", -1),
                                       ("weight", np.inf), ("xquat", [0, 0, 0, 0]), ("target_xquat", [2, 0, 0, 0]),
                                       ("force_min", 2), ("force_max", np.nan), ("enabled", 2), ("jac", [1]),
                                       ("qvel", [1]), ("target_vel", np.inf)])
def test_invalid_task(dtype, key, value):
    inputs = _inputs(dtype)
    inputs[key] = value
    with pytest.raises(ValueError):
        pd_multi_endpoint.step(**inputs)


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("off_diagonal", [(2, 2), (0, 1)])
def test_invalid_mass(dtype, off_diagonal):
    inputs = _inputs(dtype, nv=2)
    inputs["mass_response"] = np.eye(2, dtype=dtype)[None]
    inputs["mass_response"][0, [0, 1], [1, 0]] = off_diagonal
    with pytest.raises(ValueError):
        pd_multi_endpoint.step(**inputs)


LIMIT = 16 * float(np.finfo(np.float32).eps)


def _check(inputs, outputs):
    from neuron_sim.actuation.pd.pd_multi_endpoint import kernel as pd

    reference = numpy_ref.step(**inputs)
    assert pd.BINDING.writes == reference._fields
    actual = pd.MultiEndpointResult(*outputs)
    np.testing.assert_array_equal(actual.valid, reference.valid, strict=True)
    for field in (actual.unlimited_feedback, actual.feedback):
        np.testing.assert_array_equal(field[~reference.valid], 0)
    fixed = inputs["mass_response"].diagonal(axis1=1, axis2=2) == 0
    np.testing.assert_array_equal(actual.qvel[fixed], inputs["qvel"][fixed])
    np.testing.assert_array_equal(actual.qfrc_actuator[fixed], 0)
    worst = (0., "", 0, 0.)
    for name, value, expected in zip(reference._fields[:-1], actual[:-1], reference[:-1], strict=True):
        assert value.dtype == expected.dtype == np.float32 and value.shape == expected.shape
        delta = abs(value.astype(float) - expected)
        ratio = delta / (LIMIT * (abs(expected.astype(float)) + 1))
        env = np.unravel_index(ratio.argmax(), ratio.shape)[0]
        assert ratio.max() <= 1, (name, env, ratio.max())
        worst = max(worst, (float(ratio.max()), name, int(env), float(delta.max())))
    return actual


@pytest.fixture(scope="module")
def nki():
    from neuron_sim.runtime import conv as _conv
    from tests.support import kernel_contract_checks as _testing
    from neuron_sim.actuation.pd.pd_multi_endpoint import kernel as pd

    model = pd.Spec(3, 4)
    kernel = pd.build(model)

    def run(inputs):
        with _testing.simulator_only():
            data, info = _conv.run_segment(model, pd.bind(**inputs), pd.BINDING.segment)
        assert info["executed"] == "simulator" and pd.build(model) is kernel
        assert info["instructions"]["DMA"] == 26 * ((data.nenv + 127) // 128)
        return _check(inputs, (getattr(data, name) for name in kernel.writes))

    return run


def _unpack(kernel, data, chunks):
    for name, arrays in zip(kernel.writes, zip(*chunks, strict=True), strict=True):
        host = getattr(data, name)
        output = np.concatenate(arrays).reshape(-1, *host.shape[1:])[:data.nenv]
        if name == "valid":
            assert output.dtype == np.int32 and np.isin(output, [0, 1]).all()
            output = output.astype(bool)
        yield output


@pytest.fixture(scope="module")
def trn2(tmp_path_factory):
    from nki import _config

    from neuron_sim.runtime import conv as _conv
    from neuron_sim.actuation.pd.pd_multi_endpoint import kernel as pd

    kernel = pd.build(pd.Spec(3, 4))
    folder = tmp_path_factory.mktemp("joint_pd")
    compiler = compiled.namespace()
    initial = _inputs(np.float32, 7)
    data = pd.bind(**initial)
    args, = kernel.batches(data)
    with _config.neuron_cc_flags("--internal-print-after=coloring_allocator_sb,hbm_usage"):
        neff, first = compiler["compile_trn2"](kernel.function, *args, artifacts_dir=str(folder),
                                               simulate_compiled=True)
    assert Path(neff).stat().st_size > 0
    log = (folder / "log-neuron-cc.txt").read_text()
    assert "--target trn2" in log and "--lnc 1" in log and "bir_sim finished" in log
    report = resources(folder)
    assert 0 < report["sbuf_bytes_per_partition"] <= _conv.CAPACITY
    assert report["instructions"]["DMA"] == kernel.instructions["DMA"]
    _check(initial, _unpack(kernel, data, [first]))
    work = folder / "sg00"
    program, = work.glob("bir_debug.*after-hbm_usage*.json")
    package = Path(find_spec("neuronxcc").origin).parent
    driver = package / "starfish/bin/walrus_driver"
    tables = package / "pwp/pwp_bin_trainium/act_info.json"
    paths = [work / f"value_output_{index}-birsim.npy" for index in range(len(kernel.writes))]

    def run(inputs):
        data = pd.bind(**inputs)
        chunks = []
        for batch in kernel.batches(data):
            for name, value in zip(kernel.reads, batch, strict=True):
                np.save(work / f"{name}.npy", value)
            for path in paths:
                path.unlink()
            subprocess.run([driver, "-i", program, "--pass=bir_sim", "--enable-birsim=true", "--mem-mode=physical",
                            "--enable-check-outputs=false", f"--program-dir={folder}", f"--act-root-json={tables}"],
                           cwd=work, check=True, capture_output=True)
            chunks.append(tuple(np.load(path) for path in paths))
        return _check(inputs, _unpack(kernel, data, chunks))

    return run


@pytest.fixture(params=["nki", pytest.param("trn2", marks=pytest.mark.compiled)])
def execute(request):
    return request.getfixturevalue(request.param)


def _shared():
    jac = np.zeros((1, 3, 4, 6), np.float32)
    jac[0, :2, 0, 0] = 1
    return dict(xpos=0, xquat=[1, 0, 0, 0], jac=jac, qvel=np.zeros((1, 4), np.float32),
                mass_response=np.eye(4, dtype=np.float32)[None], target_xpos=[[3, 0, 0], [-3, 0, 0], [0, 0, 0]],
                target_xquat=[1, 0, 0, 0], target_vel=0, kp=1, kd=0, timestep=1, weight=[2, 1, 1])


@pytest.mark.simulator
def test_conflict_and_retarget(execute):
    inputs = _shared()
    first = execute(inputs)
    np.testing.assert_array_equal(first.response[0, :12:6, :12:6], 1)
    assert first.qvel[0, 0] == pytest.approx(.75, abs=LIMIT * 1.75)
    second = execute(dict(inputs, target_xpos=[-3, 0, 0]))
    assert second.qvel[0, 0] == pytest.approx(-2.25, abs=LIMIT * 3.25)


@pytest.mark.simulator
@pytest.mark.parametrize("sign", [1, -1])
def test_saturation(execute, sign):
    inputs = dict(_shared(), weight=1, target_xpos=[3 * sign, 0, 0], force_min=-1, force_max=1)
    result = execute(inputs)
    assert sign * result.unlimited_force[0, 0] > 1
    np.testing.assert_array_equal(result.qvel, [[sign, 0, 0, 0]])
    np.testing.assert_array_equal(result.feedback[0, :2, 0], 2 * sign)


@pytest.mark.simulator
def test_inactive_at_positive_lower_bound(execute):
    inputs = dict(_shared(), enabled=[False, True, True], weight=[1, 0, 1], force_min=1)
    result = execute(inputs)
    assert not result.valid.any()
    np.testing.assert_array_equal(result.qfrc_actuator, 0)


@pytest.mark.simulator
def test_disabled_keeps_motion(execute):
    inputs = dict(_inputs(np.float32, 7), enabled=False, force_min=-2, force_max=-1)
    result = execute(inputs)
    assert not result.valid.any() and result.velocity.any()
    np.testing.assert_array_equal(result.qvel, inputs["qvel"])
    np.testing.assert_array_equal(result.qacc, 0)


@pytest.mark.simulator
def test_rank_deficient(execute):
    inputs = _shared()
    inputs["mass_response"][0, :2, :2] = 1
    inputs["jac"][0, :2, 1, 0] = [-1, 1]
    result = execute(inputs)
    np.testing.assert_array_equal(result.valid[0, :, 0], [False, True, False])
    assert result.response[0, 6, 6] == 4


@pytest.mark.simulator
def test_half_turn(execute):
    inputs = dict(_shared(), target_xquat=[[0, 0, -1, 0], [0, 0, 1, 0], [-1, 0, 0, 0]])
    inputs["jac"][0, :, 0, 4] = 1
    result = execute(inputs)
    np.testing.assert_array_equal(result.error[0, 0, 3:], result.error[0, 1, 3:])
    assert result.error[0, 0, 4] == pytest.approx(np.pi, abs=LIMIT * (np.pi + 1))


@pytest.mark.simulator
@pytest.mark.parametrize("nenv", [7, 129])
def test_mixed(execute, nenv):
    inputs = _inputs(np.float32, nenv)
    inputs["mass_response"][::5, -1, :] = 0
    inputs["mass_response"][::5, :, -1] = 0
    inputs["mass_response"][::17] = 0
    inputs["jac"][::3, 1] = inputs["jac"][::3, 0]
    inputs["kp"][::2, 0, 3] = inputs["kd"][::2, 0, 3] = 0
    result = execute(inputs)
    assert result.response[-1].any() and not result.response[0].any()
    assert np.any(result.response[:, :6, 6:] != 0)


@pytest.mark.simulator
def test_nki_single_dof():
    from tests.support import kernel_contract_checks as _testing
    from neuron_sim.actuation.pd.pd_multi_endpoint import kernel as pd

    inputs = _shared()
    inputs.update(jac=inputs["jac"][:, :2, :1], qvel=inputs["qvel"][:, :1],
                  mass_response=inputs["mass_response"][:, :1, :1], target_xpos=inputs["target_xpos"][:2], weight=1)
    with _testing.simulator_only():
        result = pd.step(**inputs)
    _check(inputs, result)
