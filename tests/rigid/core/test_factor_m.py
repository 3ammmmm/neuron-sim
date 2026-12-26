"""Sparse factors checked independently against MuJoCo 4.1 C, then the kernel against the reference.

The last part replays pendula factorization from frozen, unfactored mass matrices.
"""

from dataclasses import fields, replace

import mujoco
import numpy as np
import pytest

from neuron_sim.rigid.core.factor_m import reference as factor_m
from neuron_sim.rigid.core.factor_m import reference as numpy_ref
from neuron_sim.rigid.core.factor_m import static
from neuron_sim.rigid.core.factor_m.static import BINDING
from neuron_sim.rigid.core.factor_m.static import diagonal_addresses, factor_levels
from neuron_sim.runtime import launcher, loader
from neuron_sim.types import EnableBit
from tests.support import compiled as compiled_support
from tests.support import fixtures as testing


def _reconstruct(mjm, qLD):
    lower = np.broadcast_to(np.eye(mjm.nv, dtype=qLD.dtype), (len(qLD), mjm.nv, mjm.nv)).copy()
    diagonal = np.empty((len(qLD), mjm.nv), dtype=qLD.dtype)
    for row in range(mjm.nv):
        start = mjm.M_rowadr[row]
        end = start + mjm.M_rownnz[row] - 1
        lower[:, row, mjm.M_colind[start:end]] = qLD[:, start:end]
        diagonal[:, row] = qLD[:, end]
    return lower.swapaxes(-1, -2) @ (diagonal[..., None] * lower)


def _check(mjm, nenv, dtype, name="*", modified=False):
    sources = testing.states(mjm, nenv, seed=726)
    rng = np.random.default_rng(174)
    for source in sources:
        mujoco.mj_integratePos(mjm, source.qpos, rng.normal(size=mjm.nv), 0.4)
        mujoco.mj_fwdPosition(mjm, source)
        if modified:
            diag = mjm.M_rowadr + mjm.M_rownnz - 1
            source.M[diag] += rng.uniform(0.1, 1.0, mjm.nv)
        mujoco.mj_factorM(mjm, source)
    model = loader.put_model(mjm).cast(dtype)
    data = loader.put_data(mjm, sources, model, dtype=dtype)
    data.qLD.fill(np.nan)
    data.qLDiagInv.fill(np.nan)
    before = {field.name: getattr(data, field.name).copy() for field in fields(data)
              if field.name not in ("nenv", "dtype")}
    if modified:
        qLD, qLDiagInv = factor_m.factor(model, data.M)
        output = data.replace(qLD=qLD, qLDiagInv=qLDiagInv)
    else:
        output = launcher.run_segment(model, data, "factor_m", device="reference")
    assert output is not data
    for field, original in before.items():
        np.testing.assert_array_equal(getattr(data, field), original, err_msg=field)
        if field not in factor_m.BINDING.writes:
            assert getattr(output, field) is getattr(data, field)
    for field in factor_m.BINDING.writes:
        assert not np.shares_memory(getattr(output, field), getattr(data, field))
    testing.assert_fields(
        {field: getattr(output, field) for field in factor_m.BINDING.writes},
        {field: np.stack([getattr(source, field) for source in sources]) for field in factor_m.BINDING.writes},
        "factor_m", model=name, dtype=dtype,
    )
    dense = np.empty((nenv, mjm.nv, mjm.nv))
    for env, source in enumerate(sources):
        mujoco.mj_fullM(mjm, source, dense[env])
    testing.assert_fields({"M": _reconstruct(mjm, output.qLD)}, {"M": dense}, "crb", model=name, dtype=dtype)
    return model, output


@pytest.mark.parametrize("name", ["pendula", "humanoid", "arm", "constraints"])
@pytest.mark.parametrize("nenv", [1, 4])
@pytest.mark.parametrize("dtype", [np.float64, np.float32])
def test_smooth_factors(name, nenv, dtype):
    _check(testing.model(name), nenv, dtype, name)


@pytest.mark.parametrize("dtype", [np.float64, np.float32])
@pytest.mark.parametrize("name", ["pendula", "humanoid", "arm", "constraints"])
def test_modified_matrix(name, dtype):
    _check(testing.model(name), 4, dtype, name, modified=True)


@pytest.mark.parametrize("dtype", [np.float64, np.float32])
@pytest.mark.parametrize("nenv", [1, 4])
def test_single_dof(nenv, dtype):
    mjm = mujoco.MjModel.from_xml_string(
        '<mujoco><worldbody><body><joint/><geom size="0.1" pos="0 0 0.2"/></body></worldbody></mujoco>'
    )
    _check(mjm, nenv, dtype)


@pytest.mark.parametrize("dtype", [np.float64, np.float32])
def test_branch_scatter_and_cache(dtype):
    branches = ''.join(
        f'<body pos="{offset} 0 0.3"><joint axis="0 1 0"/><geom size="0.1" pos="0.2 0 0.1"/></body>'
        for offset in [0.1, 0.2, -0.3, -0.4]
    )
    mjm = mujoco.MjModel.from_xml_string(
        '<mujoco><worldbody><body><joint axis="0 1 0"/><geom size="0.2"/>'
        + branches + '</body></worldbody></mujoco>'
    )
    model, _ = _check(mjm, 7, dtype)
    levels = factor_levels(model)
    assert factor_levels(model) is levels
    assert any(len(np.unique(level[-1])) < len(level[-1]) for level in levels)
    assert all(array.dtype == np.int32 and not array.flags.writeable for level in levels for array in level)
    diagonal = diagonal_addresses(model)
    assert diagonal_addresses(model) is diagonal
    np.testing.assert_array_equal(diagonal, mjm.M_rowadr + mjm.M_rownnz - 1)
    assert not diagonal.flags.writeable


@pytest.mark.parametrize("dtype", [np.float64, np.float32])
@pytest.mark.parametrize("name", ["pendula", "humanoid"])
def test_arbitrary_spd(name, dtype):
    mjm = testing.model(name)
    model = loader.put_model(mjm).cast(dtype)
    rng = np.random.default_rng(421)
    factors = rng.uniform(-0.3, 0.3, (4, mjm.nC))
    factors[:, mjm.M_rowadr + mjm.M_rownnz - 1] = rng.uniform(0.5, 3, (4, mjm.nv))
    dense = _reconstruct(mjm, factors)
    matrix = np.empty((4, mjm.nC), dtype=dtype)
    for row in range(mjm.nv):
        span = slice(mjm.M_rowadr[row], mjm.M_rowadr[row] + mjm.M_rownnz[row])
        matrix[:, span] = dense[:, row, mjm.M_colind[span]]
    original = matrix.copy()
    qLD, qLDiagInv = factor_m.factor(model, matrix)
    expected = []
    for values in original:
        source = mujoco.MjData(mjm)
        source.M[:] = values
        mujoco.mj_factorM(mjm, source)
        expected.append((source.qLD.copy(), source.qLDiagInv.copy()))
    np.testing.assert_array_equal(matrix, original)
    testing.assert_fields(
        {"qLD": qLD, "qLDiagInv": qLDiagInv},
        {"qLD": np.stack([pair[0] for pair in expected]), "qLDiagInv": np.stack([pair[1] for pair in expected])},
        "factor_m", model=name, dtype=dtype,
    )
    testing.assert_fields({"M": _reconstruct(mjm, qLD)}, {"M": dense}, "crb", model=name, dtype=dtype)


@pytest.mark.parametrize("dtype", [np.float64, np.float32])
def test_clamped_pivots(dtype, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    mjm = mujoco.MjModel.from_xml_string(
        '<mujoco><worldbody><body><joint/><geom size="0.1"/></body></worldbody></mujoco>'
    )
    model = loader.put_model(mjm).cast(dtype)
    matrix = np.array([[0], [-1], [1e-18], [2]], dtype=dtype)
    expected = []
    for row in matrix:
        source = mujoco.MjData(mjm)
        source.M[:] = row
        mujoco.mj_factorM(mjm, source)
        assert source.warning[mujoco.mjtWarning.mjWARN_INERTIA].number == int(row[0] < mujoco.mjMINVAL)
        expected.append((source.qLD.copy(), source.qLDiagInv.copy()))
    qLD, qLDiagInv = factor_m.factor(model, matrix)
    testing.assert_fields(
        {"qLD": qLD, "qLDiagInv": qLDiagInv},
        {"qLD": np.stack([pair[0] for pair in expected]), "qLDiagInv": np.stack([pair[1] for pair in expected])},
        "factor_m", dtype=dtype,
    )


@pytest.mark.parametrize("dtype", [np.float64, np.float32])
def test_clamped_pivots_during_elimination(dtype, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    mjm = mujoco.MjModel.from_xml_string(
        '<mujoco><worldbody><body><joint/><geom size="0.1"/>'
        '<body pos="0 0 0.3"><joint/><geom size="0.1"/></body></body></worldbody></mujoco>'
    )
    model = loader.put_model(mjm).cast(dtype)
    matrix = np.array([[1, 1, 1], [1, 2, 1], [2, 0, 0], [2, 1e-16, 0]], dtype=dtype)
    original = matrix.copy()
    expected = []
    for row in matrix:
        source = mujoco.MjData(mjm)
        source.M[:] = row
        mujoco.mj_factorM(mjm, source)
        assert source.warning[mujoco.mjtWarning.mjWARN_INERTIA].number == 1
        expected.append((source.qLD.copy(), source.qLDiagInv.copy()))
    qLD, qLDiagInv = factor_m.factor(model, matrix)
    np.testing.assert_array_equal(matrix, original)
    testing.assert_fields(
        {"qLD": qLD, "qLDiagInv": qLDiagInv},
        {"qLD": np.stack([pair[0] for pair in expected]), "qLDiagInv": np.stack([pair[1] for pair in expected])},
        "factor_m", dtype=dtype,
    )


@pytest.mark.parametrize("dtype", [np.float64, np.float32])
@pytest.mark.parametrize("nenv", [0, 1, 4])
def test_empty_model(nenv, dtype):
    model = loader.put_model(mujoco.MjModel.from_xml_string('<mujoco/>')).cast(dtype)
    output = factor_m.run(model, loader.make_data(model, nenv, dtype))
    assert output.qLD.shape == output.qLDiagInv.shape == (nenv, 0)
    assert output.qLD.dtype == output.qLDiagInv.dtype == dtype


def test_empty_batch_and_sleep_rejection():
    model = loader.put_model(testing.model("pendula"))
    output = factor_m.run(model, loader.make_data(model, 0))
    assert output.qLD.shape == (0, model.nC)
    assert output.qLDiagInv.shape == (0, model.nv)
    sleeping = replace(model, opt=replace(model.opt, enableflags=EnableBit.SLEEP))
    with pytest.raises(NotImplementedError, match="SLEEP"):
        factor_m.run(sleeping, loader.make_data(sleeping, 1))


def test_binding_and_invalid_inputs():
    assert factor_m.BINDING.segment == "factor_m"
    assert factor_m.BINDING.reads == ("M",)
    assert factor_m.BINDING.writes == ("qLD", "qLDiagInv")
    model = loader.put_model(testing.model("pendula"))
    with pytest.raises(ValueError, match="shape"):
        factor_m.factor(model, np.zeros(model.nC))
    with pytest.raises(TypeError, match="float32 or float64"):
        factor_m.factor(model, np.zeros((1, model.nC), dtype=np.int32))


MODELS = ("pendula", "humanoid", "arm", "constraints")


@pytest.fixture
def stages(monkeypatch):
    from tests.support import kernel_contract_checks as _testing

    monkeypatch.setitem(_testing.STAGES, "factor_m", ("mj_fwdPosition",))


def perturbed_seed(cx, value):
    seed = cx.binary("recip_lut", value)
    exponent = cx.binary("mask_bits", seed, 0x7f800000)
    cx.issue("scale", exponent, exponent, 400 * 2.**-23)
    cx.issue("add", seed, seed, exponent)
    cx.release(exponent)
    return seed


def compare(model, name, matrix, outputs):
    from tests.support import kernel_contract_checks as _testing

    expected = numpy_ref.factor(model, matrix)
    fields = static.BINDING.writes
    _testing.assert_kernel_fields("factor_m", name, dict(zip(fields, outputs, strict=True)),
                                  dict(zip(fields, expected, strict=True)))


@pytest.mark.simulator
@pytest.mark.usefixtures("stages")
@pytest.mark.parametrize("name", (*MODELS, "boxstack", "primitives"))
@pytest.mark.parametrize("perturb", (False, True))
def test_factor(name, perturb, monkeypatch):
    from neuron_sim.rigid.core.factor_m import kernel as factor_m
    from tests.support import kernel_contract_checks as _testing

    assert factor_m.BINDING is numpy_ref.BINDING is static.BINDING
    if perturb:
        reciprocal = factor_m.emit_recip
        def with_perturbation(cx, value, **options):
            return reciprocal(cx, value, **(options | {"seed": perturbed_seed}))

        monkeypatch.setattr(factor_m, 'emit_recip', with_perturbation)
    model, data = _testing.fixture("factor_m", name, 7, 125)
    original = data.M.copy()
    with _testing.simulator_only():
        actual = factor_m.build(model, G=2).simulate(data)
    compare(model, name, original, (actual.qLD, actual.qLDiagInv))
    np.testing.assert_array_equal(data.M, original)


@pytest.mark.simulator
@pytest.mark.usefixtures("stages")
@pytest.mark.parametrize("name", MODELS)
def test_padding(name):
    from tests.support import kernel_contract_checks as _testing

    _testing.check_padding("factor_m", name)


@pytest.mark.simulator
@pytest.mark.usefixtures("stages")
def test_clamp_after_child_update():
    from neuron_sim.rigid.core.factor_m import kernel as factor_m
    from tests.support import kernel_contract_checks as _testing

    model, data = _testing.fixture("factor_m", "pendula", 1, 54)
    diagonal = static.diagonal_addresses(model)
    child = int(np.flatnonzero(model.M_rownnz == 2)[0])
    parent = model.dof_parentid[child]
    matrix = np.zeros_like(data.M)
    matrix[:, diagonal] = 1.
    matrix[:, model.M_rowadr[child]] = 2.
    with _testing.simulator_only():
        result = factor_m.build(model).simulate(data.replace(M=matrix))
    assert result.qLD[0, diagonal[parent]] == np.float32(1e-15)
    compare(model, 'pendula', matrix, (result.qLD, result.qLDiagInv))


@pytest.mark.simulator
@pytest.mark.usefixtures("stages")
@pytest.mark.parametrize("name", MODELS)
@pytest.mark.parametrize("group", (1, 4, 16))
def test_capacity(name, group):
    from tests.support import kernel_contract_checks as _testing

    assert _testing.check_capacity("factor_m", name, group) > 0


@pytest.mark.simulator
@pytest.mark.usefixtures("stages")
@pytest.mark.parametrize("name,limit", [("pendula", 650), ("humanoid", 2100)])
def test_instruction_budget(name, limit):
    from neuron_sim.rigid.core.factor_m import kernel as factor_m
    from tests.support import kernel_contract_checks as _testing

    model, _ = _testing.fixture("factor_m", name, 1, 0)
    report = _testing.instruction_report(factor_m.build(model))
    assert sum(report["emitted"].values()) <= limit


@pytest.mark.compiled
@pytest.mark.usefixtures("stages")
def test_compiles():
    from tests.support import kernel_contract_checks as _testing

    assert _testing.check_compiles("factor_m", "pendula") > 0


@pytest.mark.compiled
@pytest.mark.usefixtures("stages")
@pytest.mark.parametrize("name", (*MODELS, "boxstack", "primitives"))
def test_compiled_program(name, tmp_path):
    from neuron_sim.rigid.core.factor_m import kernel as factor_m
    from tests.support import kernel_contract_checks as _testing

    compiler = compiled_support.fresh()
    model, data = _testing.fixture("factor_m", name, 7, 125)
    kernel = factor_m.build(model)
    neff, outputs = compiler.compile_trn2(kernel.function, *next(kernel.batches(data)),
                                          artifacts_dir=str(tmp_path), simulate_compiled=True)
    assert neff
    compare(model, name, data.M, tuple(array[:data.nenv, 0] for array in outputs))


@pytest.mark.simulator
@pytest.mark.usefixtures("stages")
def test_emit_shifted():
    import nki
    import nki.isa as nisa
    import nki.language as nl

    from neuron_sim.rigid.core.factor_m import kernel as factor_m
    from neuron_sim.runtime import conv as _conv
    from tests.support import kernel_contract_checks as _testing

    model, data = _testing.fixture("factor_m", "humanoid", 7, 543)
    cx = _conv.Context(1)
    matrix, factors, inverse = (cx.temp(rows, 1) for rows in (model.nC, model.nC, model.nv))
    diagonal = static.diagonal_addresses(model)
    shifts = _conv.gather_static(cx, matrix, diagonal)
    cx.issue("offset", shifts, shifts, .375)
    _conv.scatter_static(cx, matrix, diagonal, shifts)
    cx.release(shifts)
    factor_m.emit_factor(cx, model, matrix, factors, inverse)
    shapes, ops = tuple(cx.shapes), tuple(cx.ops)

    @nki.jit
    def shifted(source):
        slots = [nl.ndarray(shape, dtype=nl.float32, buffer=nl.sbuf) for shape in shapes]
        nisa.dma_copy(dst=slots[0], src=source)
        _conv.execute_ops(slots, ops)
        lower = nl.ndarray(shapes[1], dtype=nl.float32, buffer=nl.shared_hbm)
        inv = nl.ndarray(shapes[2], dtype=nl.float32, buffer=nl.shared_hbm)
        nisa.dma_copy(dst=lower, src=slots[1])
        nisa.dma_copy(dst=inv, src=slots[2])
        return lower, inv

    source, = next(factor_m.build(model).batches(data))
    with _testing.simulator_only():
        outputs = nki.simulate(shifted)(source.reshape(shapes[0]))
    modified = data.M.copy()
    modified[:, diagonal] += .375
    compare(model, 'humanoid', modified, tuple(array[:data.nenv, 0, :, 0] for array in outputs))


@pytest.fixture(scope="module")
def packet(tmp_path_factory):
    mjm = testing.model("pendula")
    model = loader.put_model(mjm).cast(np.float32)
    states = testing.states(mjm, 129, seed=37)
    for state in states:
        mujoco.mj_integratePos(mjm, state.qpos, state.qvel, 0.4)
        mujoco.mj_kinematics(mjm, state)
        mujoco.mj_comPos(mjm, state)
        mujoco.mj_tendon(mjm, state)
        mujoco.mj_makeM(mjm, state)
    matrix = np.stack([state.M for state in states]).astype(np.float32)
    assert np.unique(matrix, axis=0).shape[0] == len(states)
    data = loader.make_data(model, len(states), np.float32).replace(M=matrix)
    reference = numpy_ref.run(model, data)
    binary = np.empty(mujoco.mj_sizeModel(mjm), dtype=np.uint8)
    mujoco.mj_saveModel(mjm, buffer=binary)
    path = tmp_path_factory.mktemp("factor_m") / "pendula.npz"
    np.savez(path, mjb=binary, M=matrix, **{name: getattr(reference, name) for name in BINDING.writes})
    with np.load(path, allow_pickle=False) as archive:
        assert set(archive.files) == {"mjb", "M", "qLD", "qLDiagInv"}
        restored = mujoco.MjModel.from_binary_path("pendula.mjb", {"pendula.mjb": archive["mjb"].tobytes()})
        return (loader.put_model(restored).cast(np.float32), archive["M"],
                {name: archive[name] for name in BINDING.writes})


def check(actual, expected):
    testing.assert_fields(actual, expected, BINDING.segment, "pendula", np.float32)


def replay(packet, nenv):
    from neuron_sim.rigid.core.factor_m import kernel as factor_m
    from tests.support import kernel_contract_checks as _testing

    model, matrix, expected = packet
    assert BINDING.reads == ("M",)
    data = loader.make_data(model, nenv, np.float32).replace(M=matrix[:nenv])
    with _testing.simulator_only():
        output = factor_m.build(model, G=1).simulate(data)
    actual = {name: getattr(output, name) for name in BINDING.writes}
    reference = {name: array[:nenv] for name, array in expected.items()}
    check(actual, reference)
    return actual, reference


@pytest.mark.simulator
@pytest.mark.parametrize("nenv", [1, 7])
def test_frozen_matrices(packet, nenv):
    replay(packet, nenv)


@pytest.fixture(scope="module")
def boundary_batch(packet):
    return replay(packet, 129)


@pytest.mark.simulator
def test_tile_boundary(boundary_batch):
    actual, expected = boundary_batch
    for row in (127, 128):
        check({name: value[row] for name, value in actual.items()},
              {name: value[row] for name, value in expected.items()})


@pytest.mark.simulator
@pytest.mark.parametrize("field", ["qLD", "qLDiagInv"])
def test_reject_previous_row(boundary_batch, field):
    actual, expected = boundary_batch
    wrong = actual[field].copy()
    wrong[128] = wrong[127]
    with pytest.raises(AssertionError, match=rf"^{field}: "):
        check({**actual, field: wrong}, expected)


@pytest.mark.simulator
def test_reject_zero_multiplier(packet, boundary_batch):
    model, _, _ = packet
    actual, expected = boundary_batch
    rows = np.repeat(np.arange(model.nv), model.M_rownnz)
    lower = np.flatnonzero(model.M_colind < rows)
    slot = lower[np.argmax(np.abs(expected["qLD"][128, lower]))]
    assert expected["qLD"][128, slot] != 0
    wrong = actual["qLD"].copy()
    wrong[128, slot] = 0
    with pytest.raises(AssertionError, match=r"^qLD: "):
        check({**actual, "qLD": wrong}, expected)
