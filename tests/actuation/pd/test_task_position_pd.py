"""Independent end-state equations and closed forms for Cartesian drives, then the kernel against the reference.

The kernel runs on the NKI simulator and as the compiled trn2 program.
"""

from pathlib import Path

import numpy as np
import pytest

from neuron_sim.actuation.pd.task_position_pd import reference as task_position_pd
from neuron_sim.actuation.pd.task_position_pd import reference as numpy_ref
from tests.support import fixtures as testing

LIMIT = 16 * np.finfo(np.float32).eps


def _inputs(dtype, nenv, ntask):
    rng = np.random.default_rng(184)
    shape = (nenv, ntask, 3)

    def sample(dims=shape):
        return rng.uniform(-1, 1, dims).astype(dtype)

    basis = sample((nenv, 4, 4))
    return dict(
        xpos=sample(), jacp=sample((nenv, ntask, 4, 3)), qvel=sample((nenv, 4)),
        mass_response=basis @ basis.swapaxes(1, 2) + np.eye(4, dtype=dtype),
        target_xpos=sample(), target_vel=sample(), kp=3 + sample(), kd=1 + sample(),
        timestep=rng.uniform(0.05, 0.25, nenv).astype(dtype),
        force_min=-1 + sample(), force_max=1 + sample(), enabled=rng.random(shape[:2]) > 0.2,
    )


def _dense(xpos, jacp, qvel, mass_response, target_xpos, target_vel, kp, kd, timestep,
           force_min, force_max, enabled):
    size = xpos.size
    jac = np.concatenate([point.T for point in jacp])
    valid = np.repeat(enabled, 3) & ((kp > 0) | (kd > 0)).ravel()
    valid &= np.any(jac @ mass_response != 0, axis=1)
    spring = np.diag(kp.ravel() * valid)
    damping = np.diag(kd.ravel() * valid)
    identity = np.eye(size)
    system = np.block([
        [identity, -timestep * jac, np.zeros_like(identity)],
        [np.zeros_like(jac.T), np.eye(qvel.size), -timestep * mass_response @ jac.T],
        [spring, damping @ jac, identity],
    ])
    rhs = np.concatenate([xpos.ravel(), qvel, spring @ target_xpos.ravel() + damping @ target_vel.ravel()])
    raw = np.linalg.solve(system, rhs)[-size:].reshape(xpos.shape)
    valid = valid.reshape(xpos.shape)
    submitted = np.where(valid, np.maximum(force_min, np.minimum(force_max, raw)), 0)
    qfrc = sum(point @ force for point, force in zip(jacp, submitted, strict=True))
    return raw, submitted, qfrc, mass_response @ qfrc, valid


def _reference_check(inputs, expected=None):
    original = {key: np.copy(value) for key, value in inputs.items()}
    result = task_position_pd.step(**inputs)
    for key, value in original.items():
        np.testing.assert_array_equal(inputs[key], value)
    if expected is None:
        batch = {key: value.astype(np.float64) for key, value in inputs.items()}
        batch["enabled"] = inputs["enabled"]
        rows = [_dense(**{key: value[env] for key, value in batch.items()}) for env in range(len(inputs["qvel"]))]
        expected = tuple(map(np.stack, zip(*rows, strict=True)))
    dtype = inputs["mass_response"].dtype
    fields = [("actuation", "actuator_force")] * 2 + [("actuation", "qfrc_actuator"), ("solve_m", "qacc_smooth")]
    for actual, reference, (segment, field) in zip(result[:4], expected[:4], fields, strict=True):
        assert actual.dtype == dtype and actual.shape == np.shape(reference)
        testing.assert_fields({field: actual}, {field: np.asarray(reference, dtype=np.float64)}, segment, dtype=dtype)
    np.testing.assert_array_equal(result[4], np.asarray(expected[4], dtype=bool), strict=True)
    return result


@pytest.mark.parametrize("dtype", [np.float64, np.float32])
@pytest.mark.parametrize("nenv", [1, 7, 129])
@pytest.mark.parametrize("ntask", [1, 3])
def test_dense_batch(dtype, nenv, ntask):
    inputs = _inputs(dtype, nenv, ntask)
    inputs["enabled"][0] = True
    _reference_check(inputs)


@pytest.mark.parametrize("dtype", [np.float64, np.float32])
@pytest.mark.parametrize("kp,kd", [(2, 1), (2, 0), (0, 3), (0, 0)])
def test_single_axis(dtype, kp, kd):
    inputs = dict(xpos=0, jacp=[[[[2, 0, 0]]]], qvel=[[1]], mass_response=np.array([[[0.5]]], dtype),
                  target_xpos=5, target_vel=-1, kp=kp, kd=kd, timestep=0.5)
    force = (4 * kp - 3 * kd) / (1 + 0.5 * kp + kd)
    raw = [[[force, 0, 0]]]
    _reference_check(inputs, (raw, raw, [[2 * force]], [[force]], [[[bool(kp or kd), False, False]]]))


@pytest.mark.parametrize("dtype", [np.float64, np.float32])
def test_shared_dof(dtype):
    inputs = dict(xpos=0, jacp=[[[[1, 0, 0]], [[1, 0, 0]]]], qvel=[[0]], mass_response=np.ones((1, 1, 1), dtype),
                  target_xpos=[[4, 0, 0], [1, 0, 0]], target_vel=0, kp=1, kd=0, timestep=1)
    raw = [[[7 / 3, 0, 0], [-2 / 3, 0, 0]]]
    _reference_check(inputs, (raw, raw, [[5 / 3]], [[5 / 3]], [[[True, False, False]] * 2]))


@pytest.mark.parametrize("dtype", [np.float64, np.float32])
@pytest.mark.parametrize("sign", [-1, 1])
def test_offset_point_clipped(dtype, sign):
    inputs = dict(xpos=[2, 0, 0], jacp=[[[[0, 1, 0], [0, 2, 0]]]], qvel=[[0, 0]],
                  mass_response=np.array([[[2, 0.5], [0.5, 1]]], dtype), target_xpos=[2, 18 * sign, 0],
                  target_vel=0, kp=1, kd=0, timestep=1, force_min=-1, force_max=1)
    _reference_check(inputs, ([[[0, 2 * sign, 0]]], [[[0, sign, 0]]], [[sign, 2 * sign]],
                              [[3 * sign, 2.5 * sign]], [[[False, True, False]]]))


@pytest.mark.parametrize("dtype", [np.float64, np.float32])
def test_immobile_and_gainless_axes(dtype):
    inputs = _inputs(dtype, 7, 1)
    inputs["enabled"][:] = True
    inputs["mass_response"][:] = np.diag([1, 0, 1, 0])
    inputs["jacp"][:] = np.eye(4, 3)
    inputs["kp"][..., 2] = inputs["kd"][..., 2] = 0
    inputs["force_min"][:] = 1
    inputs["force_max"][:] = 2
    raw, submitted, _, _, valid = _reference_check(inputs)
    assert valid[..., 0].all() and not valid[..., 1:].any()
    assert not raw[..., 1:].any() and not submitted[..., 1:].any()


@pytest.mark.parametrize("dtype", [np.float64, np.float32])
def test_revoke_and_clear(dtype):
    inputs = _inputs(dtype, 7, 2)
    inputs["enabled"][:] = True
    inputs["force_min"][:] = 1
    inputs["force_max"][:] = 3
    before = _reference_check(inputs)
    inputs["enabled"][:, 0] = False
    after = _reference_check(inputs)
    assert not after[1][:, 0].any() and np.any(before[0][:, 1] != after[0][:, 1])
    inputs["enabled"][:] = False
    assert not any(value.any() for value in _reference_check(inputs))


def _frames(case, nenv):
    if case == "shared":
        jac = np.zeros((nenv, 2, 1, 3), np.float32)
        jac[..., 0] = 1
        goal = np.zeros((nenv, 2, 3), np.float32)
        goal[..., 0] = [4, 1]
        inputs = dict(xpos=0, jacp=jac, qvel=np.zeros((nenv, 1), np.float32),
                      mass_response=np.ones((nenv, 1, 1), np.float32), target_xpos=goal,
                      target_vel=0, kp=1, kd=0, timestep=1)
        yield inputs
        goal[-1, 1, 0] = -2
        yield inputs
        jac[-1, 0, 0, 0] = -2
        yield inputs
        return
    ntask = {"single": 1, "dense": 3, "fixed": 1}.get(case, 2)
    inputs = _inputs(np.float32, nenv, ntask)
    inputs["enabled"][0] = True
    if case == "disabled":
        inputs["enabled"][:] = True
        inputs["force_min"][:] = 1
        inputs["force_max"][:] = 2
        yield inputs
        inputs["enabled"][:, 0] = False
        inputs["jacp"][:, 0] = np.nan
        inputs["target_xpos"][:, 0] = np.inf
        inputs["enabled"][-1] = False
    elif case == "fixed":
        inputs["enabled"][:] = True
        inputs["mass_response"][:] = np.diag([1, 0, 1, 0])
        inputs["jacp"][:] = np.eye(4, 3)
        inputs["kp"][..., 2] = inputs["kd"][..., 2] = 0
        inputs["force_min"][:] = 1
        inputs["force_max"][:] = 2
    elif case == "nonfinite":
        inputs["enabled"][:] = True
        inputs["target_xpos"][-1, -1, -1] = np.inf
        if nenv > 1:
            inputs["target_vel"][1, 0, 0] = np.nan
    yield inputs


def _compiled(kernel, data, folder):
    from tests.support import compiled

    chunks = []
    for batch, args in enumerate(kernel.batches(data)):
        artifacts = folder / str(batch)
        artifacts.mkdir(parents=True)
        neff, outputs = compiled.compile_trn2(kernel.function, *args, artifacts_dir=str(artifacts),
                                              simulate_compiled=True)
        size = Path(neff).stat().st_size
        assert size > 0
        chunks.append(outputs)
    result = []
    for name, tiles in zip(kernel.writes, zip(*chunks, strict=True), strict=True):
        host = getattr(data, name)
        dtype = np.int32 if host.dtype == bool else np.float32
        for tile in tiles:
            assert tile.dtype == dtype and tile.shape[:2] == (128, kernel.G)
            if dtype == np.int32:
                assert ((tile == 0) | (tile == 1)).all()
        joined = np.concatenate(tiles).reshape(-1, *host.shape[1:])
        result.append(joined[:data.nenv].astype(host.dtype, copy=False))
    return result


def _check(actual, expected, label):
    from neuron_sim.actuation.pd.task_position_pd import kernel as drive

    bad = np.zeros(expected[0].shape[0], bool)
    for name, value, reference in zip(drive.BINDING.writes[:4], actual[:4], expected[:4], strict=True):
        assert value.shape == reference.shape and value.dtype == reference.dtype == np.float32
        for predicate in (np.isnan, np.isposinf, np.isneginf):
            np.testing.assert_array_equal(predicate(value), predicate(reference))
        finite = np.isfinite(reference)
        bad |= ~finite.reshape(len(bad), -1).all(axis=1)
        ratio = np.zeros(reference.shape, np.float64)
        target = reference[finite].astype(np.float64)
        ratio[finite] = abs(value[finite] - target) / (1 + abs(target))
        index = tuple(map(int, np.unravel_index(ratio.argmax(), ratio.shape)))
        assert ratio[index] <= LIMIT, (name, index, value[index], reference[index], ratio[index])
        exact = reference == 0
        np.testing.assert_array_equal(value[exact], reference[exact], strict=True)
    np.testing.assert_array_equal(actual[4], expected[4], strict=True)
    np.testing.assert_array_equal(actual[5], bad, strict=True)


def _run(case, nenv, folder=None):
    from neuron_sim.actuation.pd.task_position_pd import kernel as drive

    kernel = previous = None
    for frame, inputs in enumerate(_frames(case, nenv)):
        data = drive.bind(**inputs)
        if kernel is None:
            kernel = drive.build(nv=data.qvel.shape[1], ntask=data.jacp.shape[1])
        with np.errstate(invalid="ignore"):
            expected = numpy_ref.step(**inputs)
            if folder is None:
                result = kernel.simulate(data)
                actual = [getattr(result, name) for name in kernel.writes]
            else:
                actual = _compiled(kernel, data, folder / str(frame))
        _check(actual, expected, f"{case} nenv={nenv} frame={frame}")
        if case == "shared":
            if frame == 0:
                np.testing.assert_allclose(actual[0][:, :, 0], np.tile([7 / 3, -2 / 3], (nenv, 1)),
                                           rtol=LIMIT, atol=LIMIT)
            else:
                np.testing.assert_array_equal(actual[0][:-1], previous[:-1])
                assert actual[0][-1, 0, 0] != previous[-1, 0, 0]
            previous = actual[0]
        if case == "disabled" and frame:
            assert not any(field[-1].any() for field in actual)


@pytest.mark.simulator
@pytest.mark.parametrize("case", ["single", "dense", "shared", "disabled", "fixed", "nonfinite"])
@pytest.mark.parametrize("nenv", [1, 7, 129])
def test_level1(case, nenv):
    _run(case, nenv)


@pytest.mark.compiled
@pytest.mark.parametrize("case", ["single", "dense", "shared", "disabled", "fixed", "nonfinite"])
@pytest.mark.parametrize("nenv", [1, 7, 129])
def test_level2(case, nenv, tmp_path):
    _run(case, nenv, tmp_path)
