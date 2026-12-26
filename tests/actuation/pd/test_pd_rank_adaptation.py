"""Independent response eigensystem, joint-space solve and low-rank closed forms.

Check all rank-adaptive PD fields at both CPU execution levels.
"""

from pathlib import Path

import numpy as np
import pytest

from neuron_sim.actuation.pd.pd_rank_adaptation import reference as pd_rank_adaptation
from neuron_sim.actuation.pd.pd_rank_adaptation import reference as numpy_ref
from tests.support import compiled as compiled_support
from tests.support import fixtures as testing
from tests.support.chip_probe import resources


def _check(actual, expected, dtype, name):
    expected = np.asarray(expected, dtype=float)
    assert actual.dtype == dtype and actual.shape == expected.shape
    assert np.isfinite(actual).all()
    if dtype == np.float32:
        bound = 16 * np.finfo(np.float32).eps * (1 + np.abs(expected))
        ratio = np.max(np.abs(actual.astype(float) - expected) / bound)
        assert ratio <= 1, (name, ratio)
    else:
        segment, field = {
            "qacc": ("solve_m", "qacc_smooth"), "qvel": ("integrate_euler", "qvel"),
            "velocity": ("integrate_euler", "qvel"), "end_error": ("integrate_euler", "qpos"),
            "unlimited_force": ("actuation", "qfrc_actuator"), "qfrc_actuator": ("actuation", "qfrc_actuator"),
        }.get(name, ("actuation", "actuator_force"))
        testing.assert_fields({field: actual}, {field: expected}, segment)


def _reference_case(dtype, rows, **changes):
    jac = np.array([rows], dtype=dtype)
    params = dict(inertia=np.eye(jac.shape[2], dtype=dtype)[None], jac=jac, xpos=0, qvel=0,
                  target_xpos=1, target_vel=0, kp=2, kd=1, timestep=0.5, cutoff=0.0625,
                  damping_start=0.8125, extra_damping=3, force_min=-np.inf, force_max=np.inf)
    params.update(changes)
    return params


def _reference(params, dtype):
    nenv, ntask, nv = params["jac"].shape

    def read(key, *shape):
        return np.broadcast_to(np.asarray(params[key], dtype=dtype), (nenv, *shape)).astype(float)

    mass, jac = read("inertia", nv, nv), read("jac", ntask, nv)
    qvel, lower, upper = (read(key, nv) for key in ("qvel", "force_min", "force_max"))
    error = read("target_xpos", ntask) - read("xpos", ntask)
    target = read("target_vel", ntask)
    gains = [read(key) for key in ("kp", "kd", "timestep", "cutoff", "damping_start", "extra_damping")]
    results = []
    for env, (kp, kd, dt, cutoff, start, extra) in enumerate(zip(*gains, strict=True)):
        rows = jac[env]
        response = rows @ np.linalg.inv(mass[env]) @ rows.T
        values, basis = np.linalg.eigh(response)
        spectrum = values[::-1][:nv]
        keep = values > cutoff
        directions = basis[:, keep]
        projector = directions @ directions.T
        rates = np.interp(values[keep], [cutoff, start], [kd + extra, kd])
        damping = directions @ np.diag(rates) @ directions.T
        spring = kp * projector
        drag = dt * spring + damping
        bias = spring @ error[env] + damping @ target[env]
        system = mass[env] + dt * rows.T @ drag @ rows
        free_end = np.linalg.solve(system, mass[env] @ qvel[env] + dt * rows.T @ bias)
        unlimited = bias - drag @ rows @ free_end
        raw = rows.T @ unlimited
        submitted = np.clip(raw, lower[env], upper[env])
        qacc = np.linalg.solve(mass[env], submitted)
        end = qvel[env] + dt * qacc
        velocity = rows @ end
        request = kp * error[env] + kd * target[env] - (kd + dt * kp) * rows @ qvel[env]
        results.append(dict(response=response, spectrum=spectrum, valid=spectrum > cutoff, rank=keep.sum(),
                            projector=projector, damping=damping, reachable=projector @ request,
                            unreachable=basis[:, ~keep] @ (basis[:, ~keep].T @ request),
                            unlimited_feedback=unlimited, unlimited_force=raw, qfrc_actuator=submitted,
                            qacc=qacc, qvel=end, velocity=velocity, end_error=error[env] - dt * velocity,
                            feedback=bias - drag @ velocity))
    return {key: np.stack([item[key] for item in results]) for key in results[0]}


def _verify(params, dtype):
    expected = _reference(params, dtype)
    result = pd_rank_adaptation.step(**params)
    assert result.valid.dtype == bool and result.rank.dtype.kind in "iu"
    if dtype == np.float32:
        cutoff = np.asarray(params["cutoff"], dtype=dtype).astype(float).reshape(-1, 1)
        near = np.abs(expected["spectrum"] - cutoff) < 16 * np.finfo(dtype).eps * (cutoff + 1)
        assert 100 * near.sum() <= near.size
    for name, reference in expected.items():
        actual = getattr(result, name)
        if name in ("valid", "rank"):
            np.testing.assert_array_equal(actual, reference)
        else:
            _check(actual, reference, dtype, name)
    return result


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_duplicate_and_zero(dtype):
    params = _reference_case(dtype, [[1], [1], [0]], inertia=np.array([[[2]]], dtype=dtype), target_xpos=[1, 0, 3])
    result = _verify(params, dtype)
    _check(result.unreachable, [[1, -1, 6]], dtype, "unreachable")
    _check(result.unlimited_feedback, [[0.5, 0.5, 0]], dtype, "unlimited_feedback")
    _check(result.qvel, [[0.25]], dtype, "qvel")
    np.testing.assert_array_equal(result.feedback[:, 2], 0)


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("scale", [0, 0.125])
def test_no_response(dtype, scale):
    result = _verify(_reference_case(dtype, [[scale, 0], [0, 0]], qvel=[1, -2]), dtype)
    for value in (result.rank, result.projector, result.damping, result.reachable, result.feedback,
                  result.unlimited_feedback, result.qfrc_actuator, result.qacc):
        np.testing.assert_array_equal(value, 0)
    np.testing.assert_array_equal(result.qvel, [[1, -2]])


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_approach_singularity(dtype):
    scales = np.linspace(1, 0, 129, dtype=dtype)
    params = _reference_case(dtype, [[1, 0], [0, 1]], target_vel=[0, 1], target_xpos=0)
    params["jac"] = np.repeat(params["jac"], len(scales), axis=0)
    params["jac"][:, 1, 1] = scales
    params["inertia"] = np.repeat(params["inertia"], len(scales), axis=0)
    result = _verify(params, dtype)
    np.testing.assert_array_equal(result.rank, 1 + (scales > 0.25))
    np.testing.assert_array_equal(result.qfrc_actuator[scales <= 0.25, 1], 0)
    assert np.all(np.diff(result.damping[:96, 1, 1]) >= 0)


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_opposing_requests(dtype):
    result = _verify(_reference_case(dtype, [[1], [1]], target_xpos=[2, -2]), dtype)
    _check(result.unreachable, [[4, -4]], dtype, "unreachable")
    _check(result.unlimited_feedback, [[0, 0]], dtype, "unlimited_feedback")
    _check(result.qfrc_actuator, [[0]], dtype, "qfrc_actuator")


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("sign", [-1, 1])
def test_shared_saturation(dtype, sign):
    params = _reference_case(dtype, [[1], [1]], target_xpos=3 * sign, force_min=-0.5, force_max=0.5)
    result = _verify(params, dtype)
    _check(result.unlimited_force, [[4 * sign]], dtype, "unlimited_force")
    np.testing.assert_array_equal(result.qfrc_actuator, [[0.5 * sign]])
    _check(result.feedback, [[5.5 * sign] * 2], dtype, "feedback")


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_inertia_sets_rank(dtype):
    params = _reference_case(dtype, [[1, 0], [0, 1]], inertia=np.diag([4, 64]).astype(dtype)[None], target_vel=1)
    result = _verify(params, dtype)
    np.testing.assert_array_equal(result.valid, [[True, False]])
    _check(result.damping, [[[3.25, 0], [0, 0]]], dtype, "damping")
    _check(result.unlimited_force, [[5.25 / (1 + 4.25 / 8), 0]], dtype, "unlimited_force")


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_rotation(dtype):
    params = _reference_case(dtype, [[1, 0], [0, 0.5], [0, 0]], target_xpos=[1, -1, 2], target_vel=[0.5, 0, -1],
                             qvel=[0.25, -0.5], force_max=0.75)
    original = _verify(params, dtype)
    rotation = np.array([[0.6, 0, -0.8], [0.64, 0.6, 0.48], [0.48, -0.8, 0.36]])
    for key in ("jac", "target_xpos", "target_vel"):
        params[key] = rotation @ params[key]
    rotated = _verify(params, dtype)
    for name in ("projector", "damping", "response"):
        _check(getattr(rotated, name), rotation @ getattr(original, name) @ rotation.T, dtype, name)
    for name in ("feedback", "unreachable", "end_error"):
        _check(getattr(rotated, name), getattr(original, name) @ rotation.T, dtype, name)
    _check(rotated.qfrc_actuator, original.qfrc_actuator, dtype, "qfrc_actuator")


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("nenv,ntask,nv", [(1, 2, 4), (7, 3, 3), (129, 5, 3)])
def test_coupled_batch(dtype, nenv, ntask, nv):
    rng = np.random.default_rng(93)

    def sample(*shape):
        return rng.uniform(-0.5, 0.5, (nenv, *shape)).astype(dtype)

    factor = sample(nv, nv)
    inertia = factor @ factor.swapaxes(1, 2) + np.eye(nv, dtype=dtype)
    jac = sample(ntask, nv)
    if nenv > 1:
        jac[::4, -1] = jac[::4, 0]
        jac[1::5, 0] = 0
        jac[-1] = 0
    params = dict(inertia=inertia, jac=jac, xpos=sample(ntask), qvel=sample(nv), target_xpos=sample(ntask),
                  target_vel=sample(ntask), kp=2 + sample(), kd=1 + sample(), timestep=0.1 + sample() / 8,
                  cutoff=0.08 + sample() / 16, damping_start=0.5 + sample() / 4, extra_damping=1 + sample(),
                  force_min=-0.3 + sample(nv) / 2, force_max=0.4 + sample(nv) / 2)
    result = _verify(params, dtype)
    if nenv == 129:
        np.testing.assert_array_equal(np.unique(result.rank), [0, 1, 2, 3])
        np.testing.assert_array_equal(result.qvel[-1], params["qvel"][-1])


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("change", [dict(cutoff=0), dict(damping_start=0.05), dict(extra_damping=-1),
                                    dict(kp=-1), dict(timestep=0), dict(target_vel=np.nan), dict(force_min=1),
                                    dict(jac=[[1, 0]]), dict(inertia=[[[1, 1], [1, 1]]]),
                                    dict(inertia=[[[1, 1], [0, 1]]])])
def test_invalid(dtype, change):
    if "inertia" in change:
        change = dict(inertia=np.array(change["inertia"], dtype=dtype))
    with pytest.raises(ValueError):
        pd_rank_adaptation.step(**_reference_case(dtype, [[1, 0]], **change))


BOUND = 16 * np.finfo(np.float32).eps


def _compare(actual, expected, cutoff):
    limit = np.asarray(cutoff, np.float32).reshape(-1, 1)
    near = abs(expected.spectrum - limit) < BOUND * (1 + limit)
    assert 100 * near.sum() <= near.size
    worst = (0., "", 0, 0.)
    for name, reference in expected._asdict().items():
        result = getattr(actual, name)
        assert result.shape == reference.shape
        if name in ("valid", "rank"):
            np.testing.assert_array_equal(result, reference)
            continue
        assert result.dtype == np.float32 and np.isfinite(result).all()
        error = abs(result.astype(float) - reference)
        ratio = error / (BOUND * (1 + abs(reference.astype(float))))
        env = np.unravel_index(ratio.argmax(), ratio.shape)[0]
        worst = max(worst, (float(ratio.max()), name, int(env), float(error.max())))
        if name in ("projector", "damping", "reachable", "unlimited_feedback", "unlimited_force",
                    "qfrc_actuator", "qacc", "qvel", "feedback"):
            idle = expected.rank == 0
            np.testing.assert_array_equal(result[idle], reference[idle])
    assert worst[0] <= 1, worst


@pytest.fixture(params=["nki", pytest.param("trn2", marks=pytest.mark.compiled)])
def run(request, monkeypatch, tmp_path):
    from nki import _config

    from neuron_sim.runtime import conv as _conv
    from tests.support import kernel_contract_checks as _testing
    from neuron_sim.actuation.pd.pd_rank_adaptation import kernel as device

    launches = []
    if request.param == "trn2":
        monkeypatch.setenv("NEURON_PLATFORM_TARGET_OVERRIDE", "trn2")
        monkeypatch.setenv("NEURON_LOGICAL_NC_CONFIG", "1")
        compile_trn2 = compiled_support.namespace()["compile_trn2"]

        def compiled(kernel, *args):
            folder = tmp_path / str(len(launches))
            folder.mkdir()
            with _config.neuron_cc_flags("--internal-print-after=coloring_allocator_sb"):
                neff, outputs = compile_trn2(kernel.function, *args, artifacts_dir=str(folder), simulate_compiled=True)
            assert Path(neff).stat().st_size > 0
            assert "--target trn2" in (folder / "log-neuron-cc.txt").read_text()
            stats = resources(folder)
            assert 0 < stats["sbuf_bytes_per_partition"] <= _conv.CAPACITY
            launches.append(folder)
            for name, output in zip(kernel.writes, outputs, strict=True):
                if name in ("valid", "rank"):
                    assert output.dtype == np.int32
                    if name == "valid":
                        assert np.isin(output, [0, 1]).all()
            return outputs

        monkeypatch.setattr(_conv.Kernel, "simulate_batch", compiled)

    def evaluate(params, kernel=None):
        expected = numpy_ref.step(**params)
        data = device.bind(**params)
        nenv, ntask, nv = data.jac.shape
        if kernel is None:
            kernel = device.build(ntask=ntask, nv=nv)
        assert 0 < kernel.sbuf_peak <= _conv.CAPACITY
        if request.param == "nki":
            with _testing.simulator_only():
                actual = kernel.simulate(data)
        else:
            start = len(launches)
            actual = kernel.simulate(data)
            assert len(launches) - start == (nenv + 127) // 128
        _compare(actual, expected, params["cutoff"])
        return actual

    return evaluate


def _case(rows, nenv=1, **changes):
    jac = np.repeat(np.asarray(rows, np.float32)[None], nenv, axis=0)
    mass = np.repeat(np.eye(jac.shape[-1], dtype=np.float32)[None], nenv, axis=0)
    params = dict(inertia=mass, jac=jac, xpos=0, qvel=0, target_xpos=1, target_vel=0, kp=2, kd=1,
                  timestep=.5, cutoff=.0625, damping_start=.8125, extra_damping=3)
    params.update(changes)
    return params


@pytest.mark.simulator
def test_zero_and_conflicting_requests(run):
    result = run(_case([[1], [1], [0]], target_xpos=[2, -2, 3]))
    np.testing.assert_array_equal(result.unreachable, [[4, -4, 6]])
    np.testing.assert_array_equal(result.qfrc_actuator, 0)
    np.testing.assert_array_equal(result.end_error, [[2, -2, 3]])


@pytest.mark.simulator
def test_shared_load(run):
    targets = np.array([3, -3, 0, 1, -1, .1, -.1], np.float32)[:, None]
    result = run(_case([[1], [1]], 7, target_xpos=targets, force_min=-.5, force_max=.5))
    np.testing.assert_array_equal(result.qfrc_actuator[:2, 0], [.5, -.5])
    np.testing.assert_allclose(result.unlimited_force[:2, 0], [4, -4], rtol=BOUND, atol=BOUND)
    np.testing.assert_allclose(result.feedback[:2], [[5.5, 5.5], [-5.5, -5.5]], rtol=BOUND, atol=BOUND)


@pytest.mark.simulator
def test_degeneracy_tail(run):
    scales = np.linspace(1, 0, 129, dtype=np.float32)
    params = _case([[1, 0], [0, 1]], 129, target_vel=[0, 1], target_xpos=0)
    params["jac"][:, 1, 1] = scales
    result = run(params)
    np.testing.assert_array_equal(result.rank, 1 + (scales > .25))
    np.testing.assert_array_equal(result.qfrc_actuator[scales <= .25, 1], 0)
    assert np.all(np.diff(result.damping[:96, 1, 1]) >= 0)


@pytest.mark.simulator
def test_runtime_policy(run):
    from neuron_sim.actuation.pd.pd_rank_adaptation import kernel as device

    kernel = device.build(ntask=2, nv=2)
    params = _case([[1, 0], [0, 1]], 7, target_vel=1)
    params["inertia"][:, 1, 1] = 4
    baseline = run(params, kernel)
    params.update(cutoff=np.linspace(.1, .4, 7, dtype=np.float32) + .01,
                  damping_start=np.linspace(.5, 1.5, 7, dtype=np.float32), extra_damping=np.arange(7, dtype=np.float32))
    params["inertia"][-1, 0, 0] = 64
    changed = run(params, kernel)
    np.testing.assert_array_equal(baseline.rank, 2)
    np.testing.assert_array_equal(changed.rank, [2, 2, 2, 1, 1, 1, 0])
    assert changed.damping[0, 1, 1] != baseline.damping[0, 1, 1]


@pytest.mark.simulator
def test_rotated_subspace(run):
    rotation = np.array([[.6, 0, -.8], [.64, .6, .48], [.48, -.8, .36]], np.float32)
    params = _case([[1, 0], [0, 1], [0, 0]], 5, qvel=[.25, -.5], force_max=.75,
                   target_xpos=rotation @ [1, -1, 2], target_vel=rotation @ [.5, 0, -1])
    params["jac"][:, 1, 1] = [1, .99999, .5, .001, 0]
    params["jac"] = rotation @ params["jac"]
    result = run(params)
    np.testing.assert_array_equal(result.rank, [2, 2, 2, 1, 1])
    np.testing.assert_allclose(result.unreachable @ rotation[:, 2], 3., rtol=BOUND, atol=BOUND)


@pytest.mark.simulator
@pytest.mark.parametrize("nenv, ntask, nv", [(1, 2, 4), (7, 3, 3), (129, 5, 3)])
def test_coupled(run, nenv, ntask, nv):
    rng = np.random.default_rng(93)

    def sample(*shape):
        return rng.uniform(-.5, .5, (nenv, *shape)).astype(np.float32)

    factor = sample(nv, nv)
    mass = factor @ factor.swapaxes(1, 2) + np.eye(nv, dtype=np.float32)
    jac = sample(ntask, nv)
    if nenv > 1:
        jac[::4, -1] = jac[::4, 0]
        jac[1::5, 0] = 0
        jac[-1] = 0
    params = dict(inertia=mass, jac=jac, xpos=sample(ntask), qvel=sample(nv), target_xpos=sample(ntask),
                  target_vel=sample(ntask), kp=2 + sample(), kd=1 + sample(), timestep=.1 + sample() / 8,
                  cutoff=.08 + sample() / 16, damping_start=.5 + sample() / 4, extra_damping=1 + sample(),
                  force_min=-.3 + sample(nv) / 2, force_max=.4 + sample(nv) / 2)
    result = run(params)
    if nenv == 129:
        np.testing.assert_array_equal(np.unique(result.rank), [0, 1, 2, 3])
        np.testing.assert_array_equal(result.qvel[-1], params["qvel"][-1])
