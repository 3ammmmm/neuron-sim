"""Independent end-state and constrained momentum checks for hierarchical PD.

Run the same runtime frames under NKI and the lowered trn2 program.
"""

import subprocess
from importlib.util import find_spec
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest
from numpy.testing import assert_array_equal

from neuron_sim.actuation.pd.pd_nullspace import reference as pd_nullspace
from neuron_sim.actuation.pd.pd_nullspace import reference as numpy_ref
from tests.support.chip_probe import resources


def _reference_inputs(dtype, nenv=1):
    rng = np.random.default_rng(650)

    def sample(*shape):
        return rng.uniform(-0.5, 0.5, (nenv, *shape)).astype(dtype)

    basis = sample(4, 4)
    return dict(
        inertia=basis @ basis.swapaxes(1, 2) + np.eye(4, dtype=dtype),
        jac=sample(2, 4) + np.eye(2, 4, dtype=dtype), xpos=sample(2), qpos=sample(4), qvel=sample(4),
        target_xpos=sample(2), target_vel=sample(2), kp=3 + sample(2), kd=1 + sample(2),
        ref_qpos=sample(4), posture_kp=2 + sample(4), posture_kd=1 + sample(4), timestep=0.15 + sample() / 5,
        force_min=np.full((nenv, 4), -np.inf, dtype), force_max=np.full((nenv, 4), np.inf, dtype),
        fixed=np.zeros((nenv, 4), bool),
    )


def _dense(inertia, jac, xpos, qpos, qvel, target_xpos, target_vel, kp, kd, ref_qpos, posture_kp, posture_kd,
           timestep, force_min, force_max, fixed):
    free = ~fixed
    mass = inertia[np.ix_(free, free)]
    valid = np.any(jac[:, free] != 0, axis=1) & (kp + kd > 0)
    task = jac[valid][:, free]
    size = len(task)
    velocity = qvel[free]
    spring = np.diag(kp[valid])
    damping = np.diag(kd[valid])
    identity = np.eye(size)
    system = np.block([
        [mass, np.zeros_like(task.T), -timestep * task.T],
        [-timestep * task, identity, np.zeros_like(identity)],
        [damping @ task, spring, identity],
    ])
    rhs = np.concatenate([mass @ velocity, xpos[valid], (kp * target_xpos + kd * target_vel)[valid]])
    solution = np.linalg.solve(system, rhs)
    end = solution[:len(velocity)]
    force = np.zeros_like(kp)
    force[valid] = solution[len(velocity) + size:]
    primary, secondary, submitted, delta = np.zeros((4, len(qpos)))
    primary[free] = task.T @ force[valid]

    if len(velocity):
        joint_gain = np.diag(posture_kp[free])
        joint_damping = np.diag(posture_kd[free])
        unit = np.eye(len(velocity))
        system = np.block([
            [mass + timestep * joint_damping, timestep * joint_gain, task.T],
            [-timestep * unit, unit, np.zeros_like(task.T)],
            [task, np.zeros_like(task), np.zeros((size, size))],
        ])
        rhs = np.concatenate([mass @ end + timestep * joint_gain @ ref_qpos[free], qpos[free], task @ end])
        combined = np.linalg.lstsq(system, rhs, rcond=None)[0][:len(velocity)]
        secondary[free] = mass @ (combined - end) / timestep
        if size or np.any((posture_kp + posture_kd)[free]):
            total = primary + secondary
            submitted[free] = np.maximum(force_min, np.minimum(force_max, total))[free]
        delta[free] = timestep * np.linalg.solve(mass, submitted[free])
    return force, primary, secondary, submitted, delta, valid


def _compare(actual, expected):
    assert actual.shape == expected.shape
    assert np.isfinite(actual).all()
    if actual.dtype == np.float32:
        ratio = np.abs(actual.astype(np.float64) - expected) / ((1 + np.abs(expected)) * 16 * np.finfo(np.float32).eps)
        assert np.all(ratio <= 1), ratio.max()
    else:
        np.testing.assert_allclose(actual, expected, rtol=1e-11, atol=1e-11)


def _reference_check(inputs):
    original = {key: value.copy() for key, value in inputs.items()}
    result = pd_nullspace.step(**inputs)
    for key, value in original.items():
        np.testing.assert_array_equal(inputs[key], value, strict=True)
    batch = {key: value.astype(np.float64) if key != "fixed" else value for key, value in inputs.items()}
    rows = [_dense(**{key: value[index] for key, value in batch.items()}) for index in range(len(batch["jac"]))]
    expected = tuple(map(np.stack, zip(*rows, strict=True)))
    for actual, reference in zip(result[:-1], expected[:-1], strict=True):
        assert actual.dtype == inputs["inertia"].dtype
        _compare(actual, reference)
    np.testing.assert_array_equal(result[-1], expected[-1], strict=True)
    np.testing.assert_array_equal(result[0][~expected[-1]], 0)
    for vector in result[1:5]:
        np.testing.assert_array_equal(vector[inputs["fixed"]], 0)
    return result


@pytest.mark.parametrize("dtype", [np.float64, np.float32])
def test_redundant_preserves_task(dtype):
    data = _reference_inputs(dtype, 7)
    _, primary, secondary, submitted, delta, _ = _reference_check(data)
    assert np.all(np.linalg.norm(secondary, axis=1) > 0)
    np.testing.assert_array_equal(submitted, primary + secondary)
    mass = data["inertia"].astype(np.float64)
    jac = data["jac"].astype(np.float64)
    primary_delta = data["timestep"][:, None, None] * np.linalg.solve(mass, primary[..., None])
    _compare((jac @ delta[..., None]).astype(dtype), jac @ primary_delta)
    _compare((jac @ np.linalg.solve(mass, secondary[..., None])).astype(dtype), np.zeros((7, 2, 1)))


@pytest.mark.parametrize("dtype", [np.float64, np.float32])
def test_full_rank(dtype):
    data = _reference_inputs(dtype)
    data["jac"] = np.concatenate([data["jac"], np.eye(4, dtype=dtype)[None, 2:]], axis=1)
    for key in ("xpos", "target_xpos", "target_vel", "kp", "kd"):
        data[key] = np.tile(data[key], (1, 2))
    result = _reference_check(data)
    np.testing.assert_array_equal(result[2], 0)


@pytest.mark.parametrize("dtype", [np.float64, np.float32])
def test_duplicate_conflicting_targets(dtype):
    data = _reference_inputs(dtype)
    data["jac"][:, 1] = -2 * data["jac"][:, 0]
    result = _reference_check(data)
    assert result[-1].all() and np.all(result[0] != 0)


@pytest.mark.parametrize("dtype", [np.float64, np.float32])
def test_fixed_only_task_row(dtype):
    data = _reference_inputs(dtype)
    data["fixed"][0, 0] = True
    data["jac"][0, 0] = [2, 0, 0, 0]
    data["force_min"][0, 0] = 1
    np.testing.assert_array_equal(_reference_check(data)[-1], [[False, True]])


@pytest.mark.parametrize("dtype", [np.float64, np.float32])
@pytest.mark.parametrize("mode", ["fixed", "zero_gain", "zero_jac"])
def test_no_response(dtype, mode):
    data = _reference_inputs(dtype)
    data["force_min"][:] = 1
    data["posture_kp"][:] = data["posture_kd"][:] = 0
    if mode == "fixed":
        data["fixed"][:] = True
        data["inertia"][:] = 0
    elif mode == "zero_gain":
        data["kp"][:] = data["kd"][:] = 0
    else:
        data["jac"][:] = 0
    for vector in _reference_check(data):
        np.testing.assert_array_equal(vector, 0)


@pytest.mark.parametrize("dtype", [np.float64, np.float32])
def test_posture_only(dtype):
    data = _reference_inputs(dtype)
    data["kp"][:] = data["kd"][:] = 0
    result = _reference_check(data)
    np.testing.assert_array_equal(result[1], 0)
    assert np.any(result[2])


@pytest.mark.parametrize("dtype", [np.float64, np.float32])
def test_joint_saturation(dtype):
    data = _reference_inputs(dtype)
    data["force_min"][:] = -0.05
    data["force_max"][:] = 0.05
    _, primary, secondary, submitted, delta, _ = _reference_check(data)
    assert np.any(submitted == data["force_min"]) and np.any(submitted == data["force_max"])
    assert np.any(submitted != primary + secondary)
    assert np.any(submitted != np.clip(primary, -0.05, 0.05) + np.clip(secondary, -0.05, 0.05))
    _compare((data["inertia"] @ delta[..., None])[..., 0], data["timestep"][:, None].astype(float) * submitted)


@pytest.mark.parametrize("dtype", [np.float64, np.float32])
def test_rank_cutoff(dtype):
    small = np.sqrt(np.finfo(dtype).eps)
    result = pd_nullspace.step(np.eye(2, dtype=dtype)[None], [[[1, 0], [1, small]]], 0, 0, 0, 0, 0, 1, 0,
                               [0, 2], 1, 0, 1)
    for vector in (result[2], result[4]):
        _compare(vector, np.array([[0., 1.]]))
        np.testing.assert_array_equal(vector[:, 0], 0)


@pytest.mark.parametrize("dtype", [np.float64, np.float32])
def test_heterogeneous_129(dtype):
    data = _reference_inputs(dtype, 129)
    data["fixed"][::4, 3] = True
    data["fixed"][::17] = True
    data["jac"][1::5, 1] = data["jac"][1::5, 0]
    data["kp"][2::7, 0] = data["kd"][2::7, 0] = 0
    data["posture_kp"][::9] = 0
    data["force_min"][::3] = -0.25
    data["force_max"][1::3] = 0.125
    result = _reference_check(data)
    order = np.random.default_rng(23).permutation(129)
    shuffled = pd_nullspace.step(**{key: value[order] for key, value in data.items()})
    for actual, original in zip(shuffled, result, strict=True):
        np.testing.assert_array_equal(actual, original[order], strict=True)


CASES = ("redundant", "duplicate", "cutoff", "disabled", "fixed", "saturation", "full_rank", "posture",
         "frames", "mixed")
BOUND = 16 * np.finfo(np.float32).eps


def _inputs(case, frame=0, nenv=None):
    if nenv is None:
        nenv = {"redundant": 1, "mixed": 129}.get(case, 7)
    rng = np.random.default_rng(1650 + frame)

    def sample(*shape):
        return rng.uniform(-.5, .5, (nenv, *shape)).astype(np.float32)

    basis = sample(4, 4)
    values = dict(inertia=basis @ basis.swapaxes(1, 2) + np.eye(4, dtype=np.float32),
                  jac=sample(2, 4) + np.eye(2, 4, dtype=np.float32), xpos=sample(2), qpos=sample(4), qvel=sample(4),
                  target_xpos=sample(2), target_vel=sample(2), kp=3 + sample(2), kd=1 + sample(2),
                  ref_qpos=sample(4), posture_kp=2 + sample(4), posture_kd=1 + sample(4), timestep=.15 + sample() / 5,
                  force_min=np.full((nenv, 4), -np.inf, np.float32), force_max=np.full((nenv, 4), np.inf, np.float32),
                  fixed=np.zeros((nenv, 4), bool))
    if case == "duplicate":
        values["jac"][:, 1] = -2 * values["jac"][:, 0]
    elif case == "cutoff":
        values["inertia"][:] = np.eye(4)
        values["jac"][:] = [[1, 0, 0, 0], [1, 2.**-12, 0, 0]]
        values["jac"][1::2, 1, 1] = 2.**-7
        for name in ("qpos", "qvel", "xpos", "target_xpos", "target_vel", "posture_kd"):
            values[name].fill(0)
        values["ref_qpos"][:] = [0, 2, 0, 0]
        values["posture_kp"].fill(1)
        values["timestep"].fill(1)
    elif case == "disabled":
        for name in ("kp", "kd", "posture_kp", "posture_kd"):
            values[name].fill(0)
        values["force_min"].fill(2)
    elif case == "fixed":
        values["fixed"][:, 1] = True
        values["jac"][:, 1] = [0, 1, 0, 0]
        values["fixed"][0] = True
    elif case == "saturation":
        values["force_min"].fill(-.06)
        values["force_max"].fill(.08)
    elif case == "full_rank":
        values["fixed"][:, 2:] = True
    elif case == "posture":
        values["kp"].fill(0)
        values["kd"].fill(0)
    elif case in ("mixed", "frames"):
        values["fixed"][1::3, 2] = True
        values["jac"][2::4, 1] = values["jac"][2::4, 0]
        values["kp"][::5, 0] = values["kd"][::5, 0] = 0
        values["force_max"][::3] = .1
        if frame:
            values["fixed"][-1] = True
    return values


def _check(case, values, actual):
    from neuron_sim.actuation.pd.pd_nullspace import kernel

    reference = numpy_ref.step(**values)
    assert_array_equal(actual[-1], reference[-1], strict=True)
    assert_array_equal(actual[0][~reference[-1]], 0)
    for name, result, expected in zip(kernel.BINDING.writes[:-1], actual[:-1], reference[:-1], strict=True):
        assert result.shape == expected.shape and result.dtype == expected.dtype == np.float32
        assert np.isfinite(result).all()
        error = np.abs(result.astype(np.float64) - expected)
        ratio = error / (BOUND * (1 + np.abs(expected.astype(np.float64))))
        assert ratio.max() <= 1, name
    force, primary, secondary, submitted, delta, valid = actual
    for field in actual[1:5]:
        assert_array_equal(field[values["fixed"]], 0)
    if case == "disabled":
        for field in actual:
            assert_array_equal(field, 0)
    elif case == "full_rank":
        assert_array_equal(secondary, 0)
    elif case == "cutoff":
        expected = np.zeros_like(secondary)
        expected[::2, 1] = 1
        for field in (secondary, delta):
            assert np.all(np.abs(field - expected) <= BOUND * (1 + expected))
    elif case == "posture":
        assert_array_equal(primary, 0)
        assert np.any(secondary)
    elif case in ("redundant", "duplicate", "saturation"):
        assert valid.all() and np.any(force) and np.any(secondary)
        mass = values["inertia"].astype(np.float64)
        response = np.linalg.solve(mass, secondary[..., None])
        terms = values["jac"] * response.swapaxes(1, 2)
        assert np.all(np.abs(terms.sum(2)) <= BOUND * (1 + np.abs(terms).sum(2)))
        momentum = mass * delta[:, None, :]
        impulse = values["timestep"][:, None].astype(np.float64) * submitted
        residual = np.abs(momentum.sum(2) - impulse)
        assert np.all(residual <= BOUND * (1 + np.abs(momentum).sum(2) + np.abs(impulse)))
        if case == "saturation":
            assert np.any(submitted == values["force_min"]) and np.any(submitted == values["force_max"])
        else:
            assert_array_equal(submitted, primary + secondary)


@pytest.fixture(scope="module")
def program():
    from neuron_sim.actuation.pd.pd_nullspace import kernel

    return kernel.build(nv=4, ntask=2)


@pytest.fixture(scope="module")
def compiled(program, tmp_path_factory):
    from nki import _config

    from neuron_sim.runtime import conv as _conv
    from neuron_sim.actuation.pd.pd_nullspace import kernel
    from tests.support import compiled as compiled_support

    folder = tmp_path_factory.mktemp("pd_nullspace")
    initial = next(program.batches(kernel.bind(**_inputs("mixed"))))
    compile_trn2 = compiled_support.namespace()["compile_trn2"]
    with _config.neuron_cc_flags("--internal-print-after=coloring_allocator_sb,hbm_usage"):
        neff, first = compile_trn2(program.function, *initial, artifacts_dir=str(folder), simulate_compiled=True)
    assert Path(neff).stat().st_size > 0
    assert "--target trn2" in (folder / "log-neuron-cc.txt").read_text()
    stats = resources(folder)
    assert 0 < stats["sbuf_bytes_per_partition"] <= _conv.CAPACITY
    assert stats["instructions"]["DMA"] == program.instructions["DMA"] == 22
    work = folder / "sg00"
    graph, = work.glob("bir_debug.*after-hbm_usage*.json")
    compiler = Path(find_spec("neuronxcc").origin).parent
    driver = compiler / "starfish/bin/walrus_driver"
    outputs = [work / f"value_output_{index}-birsim.npy" for index in range(len(program.writes))]

    def replay(batch):
        for name, array in zip(program.reads, batch, strict=True):
            np.save(work / f"{name}.npy", array)
        for path in outputs:
            path.unlink()
        subprocess.run([driver, "-i", graph, "--pass=bir_sim", "--enable-birsim=true", "--mem-mode=physical",
                        "--enable-check-outputs=false", f"--program-dir={folder}",
                        "--act-root-json", compiler / "pwp/pwp_bin_trainium/act_info.json",
                        "--dve-root-json", compiler / "dve/dve_bin_gen3/dve_info.json"],
                       cwd=work, check=True, timeout=30)
        return tuple(np.load(path) for path in outputs)

    for actual, expected in zip(replay(initial), first, strict=True):
        assert_array_equal(actual, expected, strict=True)
    return replay


@pytest.mark.simulator
@pytest.mark.parametrize("case", CASES)
def test_nki(program, case):
    import nki

    from neuron_sim.actuation.pd.pd_nullspace import kernel

    for frame in range(2 if case == "frames" else 1):
        values = _inputs(case, frame)
        with patch.object(numpy_ref, "step", side_effect=AssertionError("reference fallback")), \
                patch.object(nki, "simulate", wraps=nki.simulate) as simulator:
            data = program.simulate(kernel.bind(**values))
        assert simulator.call_count == (data.nenv + 127) // 128
        _check(case, values, tuple(getattr(data, name) for name in program.writes))


@pytest.mark.compiled
@pytest.mark.parametrize("case", CASES)
def test_trn2(program, compiled, case):
    from neuron_sim.actuation.pd.pd_nullspace import kernel

    for frame in range(2 if case == "frames" else 1):
        values = _inputs(case, frame)
        data = kernel.bind(**values)
        batches = [compiled(batch) for batch in program.batches(data)]
        fields = []
        for name, parts in zip(program.writes, zip(*batches, strict=True), strict=True):
            raw = np.concatenate(parts)[:data.nenv].reshape(getattr(data, name).shape)
            if name == "valid":
                assert raw.dtype == np.int32 and np.isin(raw, (0, 1)).all()
                raw = raw.astype(bool)
            fields.append(raw)
        _check(case, values, fields)


@pytest.mark.simulator
@pytest.mark.parametrize("fault", ["projection", "response"])
def test_nki_detect_fault(monkeypatch, fault):
    from neuron_sim.actuation.pd.pd_nullspace import kernel

    values = _inputs("saturation")
    if fault == "projection":
        reciprocal = kernel.emit_recip_or

        def wrong_sign(cx, pivot, keep, fill, **options):
            inverse = reciprocal(cx, pivot, keep, fill, **options)
            cx.issue("neg", inverse, inverse)
            return inverse

        monkeypatch.setattr(kernel, "emit_recip_or", wrong_sign)
        field = "secondary"
    else:
        solve = kernel._Tiles.solve

        def omit_mass(self, matrix, rhs):
            if rhs.shape[1] == 1 and getattr(self, "primary_solved", False):
                return rhs
            self.primary_solved = True
            return solve(self, matrix, rhs)

        monkeypatch.setattr(kernel._Tiles, "solve", omit_mass)
        field = "delta_qvel"
    result = kernel.step(**values)
    with pytest.raises(AssertionError, match=field):
        _check("saturation", values, result)
