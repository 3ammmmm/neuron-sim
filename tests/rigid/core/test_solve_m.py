"""Sparse solves checked against MuJoCo 4.1 C and backward error, then the kernel against the reference.

The last part generates once, then grades the actual factor -> solve outputs from both simulators.
"""

from dataclasses import fields, replace
from pathlib import Path

import mujoco
import numpy as np
import pytest

from neuron_sim.rigid.core.factor_m import reference as factor_m
from neuron_sim.rigid.core.factor_m import reference as reference_factor
from neuron_sim.rigid.core.solve_m import reference as solve_m
from neuron_sim.rigid.core.solve_m import reference as numpy_ref
from neuron_sim.rigid.core.solve_m import static
from neuron_sim.rigid.core.solve_m.static import solve_levels
from neuron_sim.runtime import launcher, loader
from neuron_sim.types import EnableBit
from tests.support import compiled as compiled_support
from tests.support import fixtures as testing
from tests.support.cases.solve_m_cases import CASES, PORTS, STRUCTURE, generate, read, rebuild, score


def _check(mjm, nenv, dtype, name="*", rhs_shape=(), modified=False):
    rng = np.random.default_rng(913)
    sources = testing.states(mjm, nenv, seed=172)
    for source in sources:
        mujoco.mj_integratePos(mjm, source.qpos, rng.normal(size=mjm.nv), 0.3)
        mujoco.mj_fwdPosition(mjm, source)
        if modified:
            source.M[mjm.M_rowadr + mjm.M_rownnz - 1] += rng.uniform(0.2, 1, mjm.nv)
        mujoco.mj_factorM(mjm, source)
    model = loader.put_model(mjm).cast(dtype)
    data = loader.put_data(mjm, sources, model, dtype=dtype)
    rhs = rng.normal(size=(nenv, *rhs_shape, mjm.nv)).astype(dtype)
    expected = np.empty(rhs.shape, dtype=np.float64)
    dense = np.empty((nenv, mjm.nv, mjm.nv))
    for env, source in enumerate(sources):
        mujoco.mj_solveM(
            mjm, source, expected[env].reshape(-1, mjm.nv),
            rhs[env].astype(np.float64).reshape(-1, mjm.nv),
        )
        mujoco.mj_fullM(mjm, source, dense[env])
    data = data.replace(qfrc_smooth=rhs if not rhs_shape else data.qfrc_smooth)
    data.qLD.fill(np.nan)
    data.qLDiagInv.fill(np.nan)
    factored = launcher.run_segment(model, data, "factor_m", device="reference")
    originals = {field.name: getattr(factored, field.name).copy() for field in fields(factored)
                 if field.name not in ("nenv", "dtype")}
    original_rhs = rhs.copy()
    if rhs_shape:
        actual = solve_m.solve(model, factored.qLD, factored.qLDiagInv, rhs)
    else:
        output = launcher.run_segment(model, factored, "solve_m", device="reference")
        assert output is not factored
        actual = output.qacc_smooth
        for field in originals:
            if field not in solve_m.BINDING.writes:
                assert getattr(output, field) is getattr(factored, field)
    for field, original in originals.items():
        np.testing.assert_array_equal(getattr(factored, field), original, err_msg=field)
    np.testing.assert_array_equal(rhs, original_rhs)
    assert not np.shares_memory(actual, rhs)
    testing.assert_fields(
        {"qacc_smooth": actual, "qLD": factored.qLD, "qLDiagInv": factored.qLDiagInv},
        {"qacc_smooth": expected, "qLD": np.stack([source.qLD for source in sources]),
         "qLDiagInv": np.stack([source.qLDiagInv for source in sources])},
        "solve_m", model=name, dtype=dtype,
    )
    flat_x = actual.astype(np.float64).reshape(nenv, -1, mjm.nv)
    flat_b = rhs.astype(np.float64).reshape(flat_x.shape)
    restored = np.einsum("eij,erj->eri", dense, flat_x)
    scale = np.einsum("eij,erj->eri", np.abs(dense), np.abs(flat_x)) + np.abs(flat_b)
    residual = np.divide(np.abs(restored - flat_b), scale, out=np.zeros_like(scale), where=scale != 0)
    testing.assert_fields(
        {"solve_m_residual": residual.astype(dtype)}, {"solve_m_residual": np.zeros_like(residual)},
        "solve_m", model=name, dtype=dtype,
    )
    return model


@pytest.mark.parametrize("name", ["pendula", "humanoid", "arm"])
@pytest.mark.parametrize("nenv", [1, 4])
@pytest.mark.parametrize("dtype", [np.float64, np.float32])
def test_segment_c_reference(name, nenv, dtype):
    _check(testing.model(name), nenv, dtype, name)


@pytest.mark.parametrize("name", ["pendula", "humanoid", "arm"])
@pytest.mark.parametrize("rhs_shape", [(5,), (2, 3)])
@pytest.mark.parametrize("nenv", [1, 4])
@pytest.mark.parametrize("dtype", [np.float64, np.float32])
def test_multiple_rhs_c_reference(name, rhs_shape, nenv, dtype):
    _check(testing.model(name), nenv, dtype, name, rhs_shape)


@pytest.mark.parametrize("dtype", [np.float64, np.float32])
def test_modified_inertia(dtype):
    _check(testing.model("arm"), 4, dtype, "arm", (3,), modified=True)


def test_branched_model_acceleration(monkeypatch):
    from tests.support.mujoco_reference import metrics
    from tests.support.mujoco_reference import mjref
    from tests.support.mujoco_reference import runner
    from tests.support.mujoco_reference import segments

    monkeypatch.setattr(runner, '_STATES', {})
    name = 'quadruped'
    case = runner.build_case(segments.get('solve_m'), name, mjref.model_files(name)[0], nenv=14, seed=1)
    model = loader.put_model(case.mjm_e)
    data = loader.put_data(case.mjm_e, case.inputs, model, np.float32)
    solution = solve_m.run(model, factor_m.run(model, data)).qacc_smooth
    results = runner.compare(case, {'qacc_smooth': solution}, metrics.Tolerances.load(), 'float32', 'float32')
    assert all(check.ok for check in results), [check.line() for check in results if not check.ok]


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_free_fall_with_offset_mass(dtype):
    from tests.support.mujoco_reference import metrics
    from tests.support.mujoco_reference import runner
    from tests.support.mujoco_reference import segments

    mjm = mujoco.MjModel.from_xml_string(
        '<mujoco><worldbody><body><freejoint/><geom type="box" pos=".12 -.15 .21" '
        'size=".1 .2 .3"/></body></worldbody></mujoco>')
    sources = testing.states(mjm, 16, seed=314)
    matrices = np.empty((len(sources), mjm.nv, mjm.nv))
    rhs = np.empty((len(sources), mjm.nv), dtype=np.float64)
    expected = np.empty_like(rhs)
    for env, source in enumerate(sources):
        mujoco.mj_integratePos(mjm, source.qpos, source.qvel, 1.)
        source.qvel[:] = 0
        source.qfrc_applied[:] = 0
        source.xfrc_applied[:] = 0
        mujoco.mj_forward(mjm, source)
        rhs[env] = source.qfrc_smooth
        mujoco.mj_solveM(mjm, source, expected[env, None], rhs[env, None])
        mujoco.mj_fullM(mjm, source, matrices[env])

    field = 'solve_m_residual'
    segment = segments.get('solve_m')
    snapshots = [{'M': matrix, 'b': force, 'dense': {'qacc_smooth': solution}}
                 for matrix, force, solution in zip(matrices, rhs, expected, strict=True)]
    case = runner.Case(segment, segment.name, '*', '', None, len(sources), 314, 0, 1,
                       mjm, mjm, sources, snapshots, {})
    table = metrics.CaseTolerances(metrics.Tolerances.load(), {})

    def assert_residual(label, solution):
        results = runner.compare(case, {'qacc_smooth': solution}, table, np.dtype(dtype).name, dtype)
        result = next(check for check in results if check.field == field)
        assert result.ok, f'{label}: {result.line()}'

    assert_residual('mj_solveM', expected)
    model = loader.put_model(mjm).cast(dtype)
    data = loader.put_data(mjm, sources, model, dtype=dtype)
    actual = solve_m.run(model, factor_m.run(model, data)).qacc_smooth
    testing.assert_fields({'qacc_smooth': actual}, {'qacc_smooth': expected}, 'solve_m', dtype=dtype)
    assert_residual('reference', actual)


@pytest.mark.parametrize("dtype", [np.float64, np.float32])
def test_shared_parent_and_static_cache(dtype):
    branches = ''.join(
        f'<body pos="{position} 0 0.3"><joint/><geom size="0.1" pos="0 0 0.1"/></body>'
        for position in (-0.4, -0.2, 0.2, 0.4)
    )
    mjm = mujoco.MjModel.from_xml_string(
        '<mujoco><worldbody><body><joint/><geom size="0.1" pos="0 0 0.2"/>'
        + branches + '</body></worldbody></mujoco>'
    )
    model = _check(mjm, 4, dtype, rhs_shape=(2, 3))
    tables = solve_levels(model)
    assert solve_levels(model) is tables
    transpose, lower = tables
    assert any(len(np.unique(target)) < len(target) for target, _, _ in transpose)
    assert lower
    for levels in tables:
        for arrays in levels:
            for array in arrays:
                assert array.dtype == np.int32
                assert not array.flags.writeable


@pytest.mark.parametrize("dtype", [np.float64, np.float32])
@pytest.mark.parametrize("nenv", [1, 4])
def test_single_dof(dtype, nenv):
    mjm = mujoco.MjModel.from_xml_string(
        '<mujoco><worldbody><body><joint/><geom size="0.1"/></body></worldbody></mujoco>'
    )
    _check(mjm, nenv, dtype, rhs_shape=(3,))


@pytest.mark.parametrize("dtype", [np.float64, np.float32])
def test_zero_rhs_and_noncontiguous_inputs(dtype):
    mjm = testing.model("pendula")
    source = mujoco.MjData(mjm)
    mujoco.mj_fwdPosition(mjm, source)
    model = loader.put_model(mjm).cast(dtype)
    data = loader.put_data(mjm, [source] * 4, model, dtype=dtype)
    qLD, qLDiagInv = factor_m.factor(model, data.M)
    zero = np.zeros((4, 2, model.nv), dtype=dtype)
    np.testing.assert_array_equal(solve_m.solve(model, qLD, qLDiagInv, zero), zero)
    rng = np.random.default_rng(647)
    rhs = rng.normal(size=(4, model.nv, 3)).astype(dtype).swapaxes(-1, -2)
    assert not rhs.flags.c_contiguous
    actual = solve_m.solve(model, qLD[::-1], qLDiagInv[::-1], rhs[::-1])
    expected = np.empty(rhs.shape, dtype=np.float64)
    for env in range(4):
        mujoco.mj_solveM(mjm, source, expected[env], np.ascontiguousarray(rhs[::-1][env], dtype=np.float64))
    testing.assert_fields({"qacc_smooth": actual}, {"qacc_smooth": expected}, "solve_m", "pendula", dtype)


@pytest.mark.parametrize("dtype", [np.float64, np.float32])
@pytest.mark.parametrize("empty_model,nenv,rhs_shape", [(True, 0, ()), (True, 4, (2, 3)),
                                                       (False, 0, (2,)), (False, 4, (0,))])
def test_empty_axes(dtype, empty_model, nenv, rhs_shape):
    mjm = mujoco.MjModel.from_xml_string('<mujoco/>') if empty_model else testing.model("pendula")
    model = loader.put_model(mjm).cast(dtype)
    data = loader.make_data(model, nenv, dtype)
    factored = factor_m.run(model, data)
    output = solve_m.run(model, factored)
    assert output.qacc_smooth.shape == (nenv, model.nv)
    rhs = np.zeros((nenv, *rhs_shape, model.nv), dtype=dtype)
    actual = solve_m.solve(model, factored.qLD, factored.qLDiagInv, rhs)
    assert actual.shape == rhs.shape
    assert actual.dtype == dtype


def test_binding_validation_and_sleep():
    assert solve_m.BINDING.segment == "solve_m"
    assert solve_m.BINDING.reads == ("qLD", "qLDiagInv", "qfrc_smooth")
    assert solve_m.BINDING.writes == ("qacc_smooth",)
    model = loader.put_model(testing.model("pendula"))
    data = loader.make_data(model, 1)
    with pytest.raises(ValueError, match="shape"):
        solve_m.solve(model, data.qLD, data.qLDiagInv, data.qfrc_smooth[0])
    with pytest.raises(ValueError, match="shape"):
        solve_m.solve(model, data.qLD[:, :-1], data.qLDiagInv, data.qfrc_smooth)
    with pytest.raises(ValueError, match="shape"):
        solve_m.solve(model, data.qLD, data.qLDiagInv[:0], data.qfrc_smooth)
    with pytest.raises(TypeError, match="float32 or float64"):
        solve_m.solve(model, data.qLD, data.qLDiagInv, data.qfrc_smooth.astype(np.int32))
    with pytest.raises(TypeError, match="same dtype"):
        solve_m.solve(model, data.qLD.astype(np.float32), data.qLDiagInv, data.qfrc_smooth)
    sleeping = replace(model, opt=replace(model.opt, enableflags=EnableBit.SLEEP))
    with pytest.raises(NotImplementedError, match="SLEEP"):
        solve_m.run(sleeping, data)


MODELS = ("pendula", "humanoid", "arm", "constraints")


@pytest.mark.simulator
@pytest.mark.usefixtures("stages")
def test_independent_diagonal_cancellation():
    from neuron_sim.rigid.core.solve_m import kernel as solve_m
    from tests.support import kernel_contract_checks as _testing

    mjm = mujoco.MjModel.from_xml_string('''<mujoco><worldbody><body><joint/><geom size=".1"/>
        <body><joint/><geom size=".1"/></body></body></worldbody></mujoco>''')
    model = loader.put_model(mjm)
    reference = mujoco.MjData(mjm)
    reference.qLD[:] = [7, 1, 1]
    reference.qLDiagInv[:] = [1 / 7, 1]
    rhs = np.array([[22380544., 2797568.]])
    expected = np.empty_like(rhs)
    mujoco.mj_solveM(mjm, reference, expected, rhs)
    np.testing.assert_array_equal(expected, [[2797568, 0]])
    data = loader.make_data(model, 1, np.float32).replace(
        qLD=reference.qLD[None].astype(np.float32), qLDiagInv=reference.qLDiagInv[None].astype(np.float32),
        qfrc_smooth=rhs.astype(np.float32))
    with _testing.simulator_only():
        result = solve_m.build(model).simulate(data)
    np.testing.assert_array_equal(result.qacc_smooth, numpy_ref.run(model, data).qacc_smooth)
    np.testing.assert_allclose(result.qacc_smooth, expected, rtol=0,
                               atol=np.spacing(np.float32(expected.max())))


def original_case(monkeypatch, name, seed, group=1):
    from tests.support.mujoco_reference import mjref
    from tests.support.mujoco_reference import runner
    from tests.support.mujoco_reference import segments

    segment = segments.get('solve_m')
    monkeypatch.setattr(runner, '_STATES', {})
    case = runner.build_case(segment, name, mjref.model_files(name)[0], nenv=129, group=group, seed=seed)
    model = loader.put_model(case.mjm_e)
    data = loader.put_data(case.mjm_e, case.inputs, model, np.float32)
    return case, model, data


def original_residual(case, solution):
    from tests.support.mujoco_reference import metrics
    from tests.support.mujoco_reference import runner

    table = metrics.CaseTolerances(metrics.Tolerances.load(), {})
    results = runner.compare(case, {'qacc_smooth': solution}, table, 'float32', 'float32')
    return next(result for result in results if result.field == 'solve_m_residual')


@pytest.mark.simulator
@pytest.mark.usefixtures("stages")
@pytest.mark.parametrize('name', MODELS)
@pytest.mark.parametrize('seed', (0, 1, 2, 374))
def test_original_matrix_factor_solve(monkeypatch, name, seed):
    from neuron_sim.rigid.core.factor_m import kernel as factor_m
    from neuron_sim.rigid.core.solve_m import kernel as solve_m
    from tests.support import kernel_contract_checks as _testing

    case, model, data = original_case(monkeypatch, name, seed)
    with _testing.simulator_only():
        resident = factor_m.build(model).simulate(data)
    reference = reference_factor.run(model, data)
    errors = {}
    for label, factors in [('kernel', resident), ('reference', reference)]:
        with _testing.simulator_only():
            actual = solve_m.build(model).simulate(factors)
        for solver, output in [('kernel', actual), ('reference', numpy_ref.run(model, factors))]:
            errors[label, solver] = original_residual(case, output.qacc_smooth)
    assert all(val.ok for val in errors.values()), {key: val.line() for key, val in errors.items()}


@pytest.mark.simulator
@pytest.mark.usefixtures("stages")
def test_wrong_rank_update(monkeypatch):
    from neuron_sim.rigid.core.factor_m import kernel as factor_m
    from neuron_sim.rigid.core.solve_m import kernel as solve_m
    from neuron_sim.runtime import conv as _conv
    from tests.support import kernel_contract_checks as _testing

    case, model, data = original_case(monkeypatch, 'pendula', 0)
    issue = _conv.Context.issue
    flipped = False

    def flip_update(cx, op, *args):
        nonlocal flipped
        if op == 'sub' and not flipped:
            flipped = True
            op = 'add'
        return issue(cx, op, *args)

    with monkeypatch.context() as patch:
        patch.setattr(_conv.Context, 'issue', flip_update)
        kernel = factor_m.build(model)
    assert flipped
    with _testing.simulator_only():
        solution = solve_m.build(model).simulate(kernel.simulate(data))
    residual = original_residual(case, solution.qacc_smooth)
    assert not residual.ok and residual.err > residual.tol


def test_forward_error_after_factor_solve(monkeypatch):
    case, model, data = original_case(monkeypatch, 'pendula', 374, group=0)
    from tests.support.mujoco_reference import metrics
    from tests.support.mujoco_reference import runner

    solution = numpy_ref.run(model, reference_factor.run(model, data))
    results = runner.compare(case, {'qacc_smooth': solution.qacc_smooth},
                             metrics.Tolerances.load(), 'float32', 'float32')
    forward = next(result for result in results if result.field == 'qacc_smooth')
    assert forward.ok, forward.line()


@pytest.mark.compiled
@pytest.mark.usefixtures("stages")
def test_compiled_original_matrix(monkeypatch, tmp_path):
    from neuron_sim.rigid.core.factor_m import kernel as factor_m
    from neuron_sim.rigid.core.solve_m import kernel as solve_m

    case, model, data = original_case(monkeypatch, 'pendula', 0)

    factor = factor_m.build(model, G=2)
    solver = solve_m.build(model, G=2)
    factors = compiled_output(factor, next(factor.batches(data)), tmp_path / 'factor')
    rhs_tile = next(solver.batches(data))[-1]
    solution = compiled_output(solver, (*factors, rhs_tile), tmp_path / 'solve').reshape(-1, model.nv)
    residual = original_residual(case, solution[:data.nenv])
    assert residual.ok, residual.line()


@pytest.fixture
def stages(monkeypatch):
    from tests.support import kernel_contract_checks as _testing

    monkeypatch.setitem(_testing.STAGES, "solve_m", ("mj_forward",))


@pytest.mark.simulator
@pytest.mark.usefixtures("stages")
@pytest.mark.parametrize("name", MODELS)
def test_against_reference(name):
    from neuron_sim.rigid.core.solve_m import kernel as solve_m
    from tests.support import kernel_contract_checks as _testing

    assert solve_m.BINDING is numpy_ref.BINDING is static.BINDING
    _testing.check_against_reference("solve_m", name, 7, 2, 106)


@pytest.mark.simulator
@pytest.mark.usefixtures("stages")
@pytest.mark.parametrize("name", MODELS)
def test_padding(name):
    from tests.support import kernel_contract_checks as _testing

    _testing.check_padding("solve_m", name)


@pytest.mark.simulator
@pytest.mark.usefixtures("stages")
@pytest.mark.parametrize("name", MODELS)
@pytest.mark.parametrize("group", (1, 4, 16))
def test_capacity(name, group):
    from tests.support import kernel_contract_checks as _testing

    assert _testing.check_capacity("solve_m", name, group) > 0


@pytest.mark.simulator
@pytest.mark.usefixtures("stages")
@pytest.mark.parametrize("name,limit", [("pendula", 985), ("humanoid", 4356), ("arm", 1280), ("constraints", 948)])
def test_instruction_budget(name, limit):
    from neuron_sim.rigid.core.solve_m import kernel as solve_m
    from tests.support import kernel_contract_checks as _testing

    # Earlier G=1 counts: pendula 2463, humanoid 10891, arm 3202, constraints 2370 (emitted).
    model, _ = _testing.fixture("solve_m", name, 1, 0)
    report = _testing.instruction_report(solve_m.build(model))
    assert sum(report["emitted"].values()) <= limit


@pytest.mark.compiled
@pytest.mark.usefixtures("stages")
@pytest.mark.parametrize("name", MODELS)
def test_compiles(name):
    from tests.support import kernel_contract_checks as _testing

    assert _testing.check_compiles("solve_m", name) > 0


def compiled_output(kernel, inputs, folder):
    compiler = compiled_support.fresh()
    folder.mkdir(exist_ok=True)
    neff, output = compiler.compile_trn2(kernel.function, *inputs, artifacts_dir=str(folder), simulate_compiled=True)
    assert neff
    return output


@pytest.mark.simulator
@pytest.mark.compiled
@pytest.mark.usefixtures("stages")
@pytest.mark.parametrize("name", MODELS)
def test_compiled_result(name, tmp_path):
    from neuron_sim.rigid.core.solve_m import kernel as solve_m
    from tests.support import kernel_contract_checks as _testing

    model, data = _testing.fixture("solve_m", name, 7, 106)
    kernel = solve_m.build(model)
    output = compiled_output(kernel, next(kernel.batches(data)), tmp_path)
    expected = {"qacc_smooth": numpy_ref.run(model, data).qacc_smooth}
    for actual in (output[:data.nenv, 0], kernel.simulate(data).qacc_smooth):
        _testing.assert_kernel_fields("solve_m", name, {"qacc_smooth": actual}, expected)


@pytest.mark.simulator
@pytest.mark.usefixtures("stages")
def test_emit_multiple_rhs():
    import nki
    import nki.isa as nisa
    import nki.language as nl

    from neuron_sim.rigid.core.solve_m import kernel as solve_m
    from neuron_sim.runtime import conv as _conv
    from tests.support import kernel_contract_checks as _testing

    model, data = _testing.fixture("solve_m", "humanoid", 7, 106)
    cx = _conv.Context(1)
    cx.model = model
    factors, inverse, first, second, result = [cx.temp(rows, 1) for rows in (model.nC, *(model.nv,) * 4)]
    solve_m.emit_solve(cx, factors, inverse, first, result)
    solve_m.emit_solve(cx, factors, inverse, second, second)
    shapes, ops = tuple(cx.shapes), tuple(cx.ops)

    @nki.jit
    def fused(lower, diag, rhs1, rhs2):
        slots = [nl.ndarray(shape, dtype=nl.float32, buffer=nl.sbuf) for shape in shapes]
        for index, field in enumerate((lower, diag, rhs1, rhs2)):
            nisa.dma_copy(dst=slots[index], src=field.reshape(shapes[index]))
        _conv.execute_ops(slots, ops)
        out1 = nl.ndarray(shapes[4], dtype=nl.float32, buffer=nl.shared_hbm)
        out2 = nl.ndarray(shapes[3], dtype=nl.float32, buffer=nl.shared_hbm)
        nisa.dma_copy(dst=out1, src=slots[4])
        nisa.dma_copy(dst=out2, src=slots[3])
        return out1, out2

    lower, diag, rhs = next(solve_m.build(model).batches(data))
    other = np.random.default_rng(106).normal(size=rhs.shape).astype(np.float32)
    with _testing.simulator_only():
        outputs = nki.simulate(fused)(lower, diag, rhs, other)
    for output, source in zip(outputs, (rhs, other), strict=True):
        expected = numpy_ref.solve(model, data.qLD, data.qLDiagInv, source[:data.nenv, 0])
        _testing.assert_kernel_fields("solve_m", "humanoid", {"qacc_smooth": output[:data.nenv, 0, :, 0]},
                                     {"qacc_smooth": expected})


def same_bits(actual, expected):
    assert (actual.dtype, actual.shape) == (expected.dtype, expected.shape)
    assert actual.tobytes() == expected.tobytes()


@pytest.fixture(scope='module', params=CASES)
def packet(request, tmp_path_factory):
    path = tmp_path_factory.mktemp('solve-m') / f'{request.param}.npz'
    settings = CASES[request.param]
    fields = generate(*settings)
    np.savez(path, **fields)
    restored = read(path)
    for field, expected in fields.items():
        same_bits(restored[field], expected)
    return restored


def check(packet, source, solution):
    results = score(packet, solution, source=source)
    assert {item.field for item in results} == {'qacc_smooth', 'solve_m_residual'}
    for item in results:
        assert item.ok and item.n == packet['c_solution'].size, item.line()


def test_rebuild_and_c_control(packet):
    model, data = rebuild(packet)
    for field in STRUCTURE:
        same_bits(getattr(model, field), packet[field])
    same_bits(packet['env'], np.arange(data.nenv, dtype='<i4') + 1000 * int(packet['group']))
    for field in PORTS:
        host = getattr(data, field)
        assert host.dtype == np.float32 and host.flags.c_contiguous
        assert host.shape == (data.nenv, model.nC if field in ('M', 'qLD') else model.nv)
        same_bits(host, packet[field])
    assert packet['dense_M'].shape == (data.nenv, model.nv, model.nv)
    assert packet['b'].shape == packet['c_solution'].shape == (data.nenv, model.nv)
    assert all(packet[key].dtype == np.float64 for key in ('dense_M', 'b', 'c_solution'))
    rows = np.repeat(np.arange(model.nv), model.M_rownnz)
    same_bits(data.M, packet['dense_M'][:, rows, model.M_colind].astype('<f4'))
    same_bits(data.qfrc_smooth, packet['b'].astype('<f4'))
    check(packet, 'mujoco-c', packet['c_solution'])


@pytest.mark.simulator
def test_device_axes(packet):
    from neuron_sim.rigid.core.factor_m import kernel as factor_m
    from neuron_sim.rigid.core.solve_m import kernel as solve_m

    model, data = rebuild(packet)
    group = (data.nenv + 127) // 128
    for stage in (factor_m, solve_m):
        kernel = stage.build(model, G=group)
        (tiles,) = kernel.batches(data)
        for name, tile in zip(kernel.reads, tiles, strict=True):
            assert tile.shape == (128, group, packet[name].shape[1])
            for env in range(data.nenv):
                same_bits(tile[env // group, env % group], packet[name][env])


def compiled(kernel, inputs, folder):
    compiler = compiled_support.fresh()
    folder.mkdir()
    neff, output = compiler.compile_trn2(kernel.function, *inputs, artifacts_dir=str(folder), simulate_compiled=True)
    assert Path(neff).stat().st_size > 0
    return output


@pytest.mark.parametrize('source', [pytest.param('nki-sim', marks=pytest.mark.simulator),
                                    pytest.param('compiled-sim', marks=pytest.mark.compiled)])
def test_composed_replay(packet, source, tmp_path):
    from neuron_sim.rigid.core.factor_m import kernel as factor_m
    from neuron_sim.rigid.core.solve_m import kernel as solve_m
    from tests.support import kernel_contract_checks as _testing

    model, data = rebuild(packet)
    group = (data.nenv + 127) // 128
    factor, solver = factor_m.build(model, G=group), solve_m.build(model, G=group)
    if source == 'nki-sim':
        with _testing.simulator_only():
            factors = factor.simulate(data)
        with _testing.simulator_only():
            solution = solver.simulate(factors).qacc_smooth
    else:
        (matrix_tile,) = factor.batches(data)
        (solve_tile,) = solver.batches(data)
        factors = compiled(factor, matrix_tile, tmp_path / 'factor')
        output = compiled(solver, (*factors, solve_tile[-1]), tmp_path / 'solve')
        solution = output.reshape(128 * group, model.nv)[:data.nenv]
    output_path = tmp_path / f'{source}.npy'
    np.save(output_path, solution, allow_pickle=False)
    restored = np.load(output_path, allow_pickle=False)
    same_bits(restored, solution)
    check(packet, source, restored)
    if data.nenv > 128:
        wrong = restored.copy()
        assert not np.array_equal(wrong[127], wrong[128])
        wrong[128] = wrong[127]
        checks = score(packet, wrong, source=source)
        residual = next(item for item in checks if item.field == 'solve_m_residual')
        assert not residual.ok and residual.err > residual.tol and residual.worst[0] == 128, residual.line()
