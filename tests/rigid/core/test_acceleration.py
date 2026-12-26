"""Unconstrained acceleration checked against MuJoCo 4.1 C, then the kernel against the reference.

The middle part measures each launched acceleration batch after trn2 SBUF coloring.
The last part replays the acceleration segment from frozen ports, not from a precomputed RHS.
"""

from copy import copy
from dataclasses import fields, replace
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import mujoco
import numpy as np
import pytest

from neuron_sim import ops
from neuron_sim.rigid.core.acceleration import reference as acceleration
from neuron_sim.rigid.core.acceleration import reference as numpy_ref
from neuron_sim.rigid.core.acceleration import static
from neuron_sim.rigid.core.acceleration.static import BINDING
from neuron_sim.rigid.core.solve_m import reference as solve_m
from neuron_sim.runtime import launcher, loader
from neuron_sim.types import EnableBit, IntegratorType, make_data_class
from tests.constraint.core.test_efc_jac import compile_program
from tests.support import compiled as compiled_support
from tests.support import fixtures as testing
from tests.support.cases import cases
from tests.support.chip_probe import resources


def _staged(name, nenv, mode="all"):
    mjm = testing.model(name)
    sources = testing.states(mjm, nenv, seed=22022)
    for source in sources:
        mujoco.mj_fwdPosition(mjm, source)
        mujoco.mj_fwdVelocity(mjm, source)
        mujoco.mj_fwdActuation(mjm, source)
        if mode != "all":
            source.qfrc_passive[:] = 0
            source.qfrc_bias[:] = 0
            source.qfrc_actuator[:] = 0
            if mode != "qfrc":
                source.qfrc_applied[:] = 0
            if mode not in ("xfrc", "force", "torque"):
                source.xfrc_applied[:] = 0
            if mode == "force":
                source.xfrc_applied[..., 3:] = 0
            if mode == "torque":
                source.xfrc_applied[..., :3] = 0
            if mode == "world":
                source.xfrc_applied[0] = np.arange(1, 7)
    return mjm, sources


def _check(name, nenv, dtype, mode="all", factor=False):
    mjm, sources = _staged(name, nenv, mode)
    model = loader.put_model(mjm).cast(dtype)
    data = loader.put_data(mjm, sources, model, dtype=dtype)
    if factor:
        data = launcher.run_segment(model, data, "factor_m", device="reference")
    data.qfrc_smooth.fill(np.nan)
    data.qacc_smooth.fill(np.nan)
    originals = {field.name: getattr(data, field.name).copy() for field in fields(data)
                 if field.name not in ("nenv", "dtype")}
    for field in originals:
        getattr(data, field).flags.writeable = False
    output = launcher.run_segment(model, data, "acceleration", device="reference")
    assert output is not data
    for field, original in originals.items():
        np.testing.assert_array_equal(getattr(data, field), original, err_msg=field)
        if field not in BINDING.writes:
            assert getattr(output, field) is getattr(data, field)
    for source in sources:
        mujoco.mj_fwdAcceleration(mjm, source)
    testing.assert_fields(
        {field: getattr(output, field) for field in BINDING.writes},
        {field: np.stack([getattr(source, field) for source in sources]) for field in BINDING.writes},
        "acceleration", model=name, dtype=dtype,
    )
    for field in BINDING.writes:
        assert getattr(output, field).shape == (nenv, mjm.nv)
        for original in originals:
            assert not np.shares_memory(getattr(output, field), getattr(data, original))
    return output


@pytest.mark.parametrize("name", ["pendula", "humanoid", "arm"])
@pytest.mark.parametrize("nenv", [1, 4])
@pytest.mark.parametrize("dtype", [np.float64, np.float32])
@pytest.mark.parametrize("mode", ["all", "xfrc", "qfrc"])
def test_c_reference(name, nenv, dtype, mode):
    _check(name, nenv, dtype, mode)


@pytest.mark.parametrize("name", ["pendula", "humanoid"])
@pytest.mark.parametrize("dtype", [np.float64, np.float32])
@pytest.mark.parametrize("mode", ["force", "torque", "zero", "world"])
def test_wrench_components_and_zero(name, dtype, mode):
    output = _check(name, 4, dtype, mode)
    if mode in ("zero", "world"):
        for field in BINDING.writes:
            np.testing.assert_array_equal(getattr(output, field), 0)


@pytest.mark.parametrize("name", ["pendula", "humanoid", "arm"])
@pytest.mark.parametrize("dtype", [np.float64, np.float32])
def test_reference_factor_m_input(name, dtype):
    _check(name, 4, dtype, factor=True)


def test_binding_and_solver_dependency(monkeypatch):
    assert acceleration.BINDING is BINDING
    assert BINDING.segment == "acceleration"
    assert BINDING.calls == ("solve_m",)
    assert BINDING.writes == ("qfrc_smooth", "qacc_smooth")
    assert set(BINDING.reads) == {
        "qfrc_passive", "qfrc_bias", "qfrc_applied", "qfrc_actuator",
        "xfrc_applied", "xipos", "subtree_com", "cdof", "qLD", "qLDiagInv",
    }
    mjm, sources = _staged("pendula", 4)
    model = loader.put_model(mjm)
    data = loader.put_data(mjm, sources, model)
    original_solve = solve_m.solve
    calls = []

    def checked_solve(model_arg, qLD, qLDiagInv, rhs):
        assert model_arg is model
        assert qLD is data.qLD
        assert qLDiagInv is data.qLDiagInv
        calls.append(rhs)
        return original_solve(model_arg, qLD, qLDiagInv, rhs)

    monkeypatch.setattr(solve_m, "solve", checked_solve)
    output = acceleration.run(model, data)
    assert len(calls) == 1
    assert calls[0] is output.qfrc_smooth


@pytest.mark.parametrize("option", ["sleep", "discrete"])
def test_unsupported_options(option):
    mjm, sources = _staged("pendula", 1)
    model = loader.put_model(mjm)
    data = loader.put_data(mjm, sources, model)
    opt = (replace(model.opt, enableflags=model.opt.enableflags | EnableBit.SLEEP)
           if option == "sleep" else replace(model.opt, integrator=IntegratorType.DISCRETE))
    model = replace(model, opt=opt)
    with pytest.raises(NotImplementedError, match="SLEEP" if option == "sleep" else "DISCRETE"):
        acceleration.run(model, data)


MODELS = ("pendula", "humanoid", "arm")


@pytest.fixture
def stages(monkeypatch):
    from tests.support import kernel_contract_checks as _testing

    monkeypatch.setitem(_testing.STAGES, "acceleration", ("mj_fwdPosition", "mj_fwdVelocity", "mj_fwdActuation"))


@pytest.mark.simulator
@pytest.mark.usefixtures("stages")
def test_binding():
    from neuron_sim.rigid.core.acceleration import kernel as acceleration

    assert acceleration.BINDING is numpy_ref.BINDING is static.BINDING


@pytest.mark.simulator
@pytest.mark.usefixtures("stages")
@pytest.mark.parametrize("name", MODELS)
def test_against_reference(name):
    from tests.support import kernel_contract_checks as _testing

    _testing.check_against_reference("acceleration", name, 7, 2, 122)


@pytest.mark.simulator
@pytest.mark.usefixtures("stages")
@pytest.mark.parametrize("name", MODELS)
def test_padding(name):
    from tests.support import kernel_contract_checks as _testing

    _testing.check_padding("acceleration", name)


@pytest.mark.simulator
@pytest.mark.usefixtures("stages")
@pytest.mark.parametrize("name", MODELS)
@pytest.mark.parametrize("group", (1, 4))
def test_capacity(name, group):
    from tests.support import kernel_contract_checks as _testing

    assert _testing.check_capacity("acceleration", name, group) > 0


@pytest.mark.compiled
@pytest.mark.usefixtures("stages")
@pytest.mark.parametrize("name", MODELS)
def test_compiles(name):
    from tests.support import kernel_contract_checks as _testing

    assert _testing.check_compiles("acceleration", name) > 0


@pytest.mark.simulator
@pytest.mark.compiled
@pytest.mark.usefixtures("stages")
@pytest.mark.parametrize("name", MODELS)
def test_external_wrench(name, tmp_path):
    from neuron_sim.rigid.core.acceleration import kernel as acceleration
    from tests.support import kernel_contract_checks as _testing

    model, data = _testing.fixture("acceleration", name, 7, 122)
    data = data.replace(**{field: np.zeros_like(getattr(data, field)) for field in (
        "qfrc_passive", "qfrc_bias", "qfrc_applied", "qfrc_actuator")})
    expected = numpy_ref.run(model, data)
    assert np.any(expected.qfrc_smooth)
    kernel = acceleration.build(model)
    want = {field: getattr(expected, field) for field in kernel.writes}
    with _testing.simulator_only():
        actual = kernel.simulate(data)
    compiler = compiled_support.fresh()
    neff, outputs = compiler.compile_trn2(kernel.function, *next(kernel.batches(data)),
                                          artifacts_dir=str(tmp_path), simulate_compiled=True)
    assert neff
    compiled = {field: value[:data.nenv, 0] for field, value in zip(kernel.writes, outputs, strict=True)}
    for _backend, got in (("sim", {field: getattr(actual, field) for field in kernel.writes}), ("bir", compiled)):
        _testing.assert_kernel_fields("acceleration", name, got, want)


def _frame(name, nenv):
    from tests.support.mujoco_reference.kernel_compare import mjref

    if name == "pendula":
        original = testing.model(name)
        pose, = testing.states(original, 1, seed=33)
    else:
        recipe, = (case for case in cases.CASES if case.xml.startswith(name + "/")
                   and case.solver == mujoco.mjtSolver.mjSOL_CG)
        original, pose = cases.rebuild(recipe)
    scene = mjref.round_model_f32(original)
    signature = mujoco.mjtState.mjSTATE_INTEGRATION
    state_vector = np.empty(mujoco.mj_stateSize(original, signature))
    mujoco.mj_getState(original, pose, state_vector, signature)
    source = mujoco.MjData(scene)
    mujoco.mj_setState(scene, source, state_vector.astype(np.float32).astype(np.float64), signature)
    mujoco.mj_fwdPosition(scene, source)
    mujoco.mj_fwdVelocity(scene, source)
    mujoco.mj_fwdActuation(scene, source)
    mass = np.empty((scene.nv, scene.nv))
    mujoco.mj_fullM(scene, source, mass)
    alternate = copy(source)
    rows = np.zeros(nenv, dtype=int)
    if name == "pendula":
        source.xfrc_applied[:] = 0
        alternate.qfrc_applied[:] = 0
        rows[1::2] = 1
    else:
        alternate.qfrc_applied[0] += 1
    if nenv > 128:
        rows[-1] = 1
    states = (source, alternate)
    inputs = {}
    for key in BINDING.reads:
        values = np.stack([getattr(state, key) for state in states]).astype(np.float32)
        assert np.isfinite(values).all(), key
        for state, value in zip(states, values, strict=True):
            getattr(state, key)[:] = value
        inputs[key] = values[rows]
    refs = testing.staged(scene, states, "mj_fwdAcceleration")
    expected = {key: np.stack([getattr(ref, key) for ref in refs])[rows] for key in BINDING.writes}
    if nenv > 128:
        assert not np.array_equal(inputs["qfrc_applied"][0], inputs["qfrc_applied"][-1])
    model = loader.put_model(scene).cast(np.float32)
    for key in BINDING.writes:
        inputs[key] = np.full((nenv, scene.nv), np.nan, np.float32)
    data = make_data_class(inputs)(nenv=nenv, dtype=np.float32, **inputs)
    return model, data, expected, np.broadcast_to(mass, (nenv, *mass.shape))


def _compile(kernel, args):
    from nki.compiler import driver

    compile_neff = driver._compile_bir_to_neff

    def observe(graph, options, inputs):
        flags = (*options.neuronx_cc_args, "--internal-print-after=coloring_allocator_sb")
        result = compile_neff(graph, replace(options, neuronx_cc_args=flags), inputs)
        assert result.target == "trn2"
        assert Path(result.neff_path) == folder / "kernel.neff"
        return result

    with TemporaryDirectory() as directory, patch.object(driver, "_compile_bir_to_neff", observe):
        folder = Path(directory)
        outputs, _, _ = compile_program(kernel, args, folder)
        return outputs, resources(folder)


def _check_bound(kernel, used):
    from neuron_sim.runtime import conv as _conv

    assert 0 < used <= kernel.sbuf_peak <= _conv.CAPACITY, "physical SBUF bound"


def _compare(name, actual, expected, mass):
    from tests.support.mujoco_reference.kernel_compare import metrics

    testing.assert_fields(actual, expected, BINDING.segment, name, np.float32)
    residual = metrics.backward_error(mass, actual["qacc_smooth"], expected["qfrc_smooth"])
    table = metrics.Tolerances.load().for_model(name)
    floor, tol = table.lookup("solve_m", "solve_m_residual", "kernel")
    tol = max(tol, 4 * mass.shape[-1] * metrics.EPS32)
    result = metrics.check_array("solve_m_residual", residual, np.zeros_like(residual), floor, tol, np.float64)
    assert result.ok, result.line()


def _run(name, nenv):
    from neuron_sim.rigid.core.acceleration import kernel as acceleration
    from neuron_sim.runtime import conv as _conv
    from tests.support import kernel_contract_checks as _testing

    model, data, expected, mass = _frame(name, nenv)
    kernel = acceleration.build(model)
    launches = []
    simulate = _conv.Kernel.simulate_batch

    def capture(leaf, *args):
        assert leaf is kernel
        launches.append((leaf, args))
        return simulate(leaf, *args)

    with patch.object(_conv.Kernel, "simulate_batch", capture), _testing.simulator_only():
        result = launcher.run_segment(model, data, BINDING.segment, device="sim")
    record = launcher.last_run()
    assert record["execution"] == "simulator" and record["kernel_module"] == ops.label("acceleration", "kernel")
    assert record["sbuf_peak"] == acceleration.sbuf_bytes(model) == kernel.sbuf_peak
    assert (kernel.reads, kernel.writes, kernel.G) == (BINDING.reads, BINDING.writes, 1)
    assert len(launches) == (nenv + 127) // 128
    _compare(name, {key: getattr(result, key) for key in BINDING.writes}, expected, mass)
    chunks = {key: [] for key in BINDING.writes}
    for leaf, args in launches:
        for key, value in zip(BINDING.reads, args, strict=True):
            assert value.shape == (128, 1, *getattr(data, key).shape[1:]) and value.dtype == np.float32
        outputs, stats = _compile(leaf, args)
        used = stats["sbuf_bytes_per_partition"]
        _check_bound(leaf, used)
        with pytest.raises(AssertionError, match="physical SBUF bound"):
            _check_bound(replace(leaf, sbuf_peak=used - 1), used)
        for key, value in zip(BINDING.writes, outputs, strict=True):
            assert value.shape == (128, 1, model.nv)
            chunks[key].append(value[:, 0])
    _compare(name, {key: np.concatenate(parts)[:nenv] for key, parts in chunks.items()}, expected, mass)
    return model, kernel


GATES = ("boxstack", "humanoid")
CASES = [(name, size) for name in GATES for size in (1, 7, 127, 128)]


@pytest.mark.simulator
@pytest.mark.compiled
@pytest.mark.parametrize("name,nenv", [*CASES, ("pendula", 7), ("pendula", 129)])
def test_physical_bounds(name, nenv):
    _run(name, nenv)


@pytest.mark.simulator
@pytest.mark.compiled
@pytest.mark.parametrize("order,nenv", [(GATES, 129), (GATES[::-1], 130)])
def test_model_switch(order, nenv):
    from neuron_sim.rigid.core.acceleration import kernel as acceleration

    built = [_run(name, nenv) for name in order]
    assert {model.nC == model.nv for model, _ in built} == {False, True}
    for model, kernel in built:
        assert acceleration.build(model) is kernel
        assert acceleration.sbuf_bytes(model) == kernel.sbuf_peak


@pytest.fixture(scope="module")
def packet():
    name = "pendula"
    mjm = testing.model(name)
    pose, = testing.states(mjm, 1, seed=33)
    sources = testing.staged(mjm, [pose, pose], "mj_fwdPosition", "mj_fwdVelocity", "mj_fwdActuation")
    sources[0].xfrc_applied[:] = 0
    sources[1].qfrc_applied[:] = 0
    data = loader.put_data(mjm, sources, loader.put_model(mjm), np.float32)
    reference = testing.staged(mjm, sources, "mj_fwdAcceleration")
    inputs = {key: getattr(data, key) for key in BINDING.reads}
    for key, values in inputs.items():
        if key in ("qfrc_applied", "xfrc_applied"):
            assert not np.array_equal(*values), key
        else:
            np.testing.assert_array_equal(*values, err_msg=key)
    expected = {f"c_{key}": np.stack([getattr(state, key) for state in reference]) for key in BINDING.writes}
    for values in expected.values():
        assert values.dtype == np.float64 and not np.array_equal(*values)
    with BytesIO() as stream:
        np.savez(stream, model=name, **inputs, **expected)
        return stream.getvalue()


def replay(model, inputs, backend):
    from neuron_sim.rigid.core.acceleration import kernel as acceleration
    from tests.support import kernel_contract_checks as _testing

    nenv = len(inputs["qfrc_applied"])
    group = (nenv + 127) // 128
    data = loader.make_data(model, nenv, np.float32).replace(**inputs)
    kernel = acceleration.build(model, G=group)
    if backend == "nki-sim":
        with _testing.simulator_only():
            result = kernel.simulate(data)
        return {key: getattr(result, key) for key in BINDING.writes}

    compile_trn2 = compiled_support.namespace()["compile_trn2"]
    tiles, = kernel.batches(data)
    with TemporaryDirectory(dir="/dev/shm", prefix="acceleration-") as folder:
        neff, outputs = compile_trn2(kernel.function, *tiles, artifacts_dir=folder, simulate_compiled=True)
        assert Path(neff).stat().st_size > 0
    return {key: tile.reshape(128 * group, model.nv)[:nenv] for key, tile in zip(BINDING.writes, outputs, strict=True)}


@pytest.mark.parametrize("backend", [pytest.param("nki-sim", marks=pytest.mark.simulator),
                                     pytest.param("compiled-sim", marks=pytest.mark.compiled)])
@pytest.mark.parametrize("rows,swap", [([0], False), ([1], False), (np.arange(129) % 2, False), ([0, 1], True)],
                         ids=["generalized", "cartesian", "mixed129", "swapped-loads"])
def test_replay(packet, backend, rows, swap):
    with np.load(BytesIO(packet), allow_pickle=False) as archive:
        name = archive["model"].item()
        inputs = {key: archive[key][rows] for key in BINDING.reads}
        expected = {key: archive[f"c_{key}"][rows] for key in BINDING.writes}
    if swap:
        for key in ("qfrc_applied", "xfrc_applied"):
            inputs[key] = inputs[key][::-1].copy()
    model = loader.put_model(testing.model(name)).cast(np.float32)
    actual = replay(model, inputs, backend)
    if swap:
        for key in BINDING.writes:
            with pytest.raises(AssertionError, match=f"{key}:"):
                testing.assert_fields(actual, {key: expected[key]}, BINDING.segment, name, np.float32)
        expected = {key: values[::-1] for key, values in expected.items()}
    testing.assert_fields(actual, expected, BINDING.segment, name, np.float32)
