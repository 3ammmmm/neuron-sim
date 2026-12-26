"""CRB and tendon-armature checks against MuJoCo 4.1.0 C, then the kernel against the reference.

The chained part carries physical CRB and factor outputs straight into the next leaf.
The last part replays pendula CRB from a self-contained snapshot taken before mj_makeM.
"""

from dataclasses import fields, replace
from pathlib import Path

import mujoco
import numpy as np
import pytest

from neuron_sim.rigid.core.crb import reference as crb
from neuron_sim.rigid.core.crb import reference as numpy_ref
from neuron_sim.rigid.core.crb import reference as reference_crb
from neuron_sim.rigid.core.crb import static
from neuron_sim.rigid.core.crb.static import BINDING, indices
from neuron_sim.rigid.core.factor_m import reference as reference_factor
from neuron_sim.rigid.core.solve_m import reference as reference_solve
from neuron_sim.runtime import launcher, layout, loader
from neuron_sim.types import EnableBit
from tests.support import compiled as compiled_support
from tests.support import fixtures as testing

_TREE = """
<mujoco>
  <worldbody>
    <body pos="0 0 2">
      <freejoint/>
      <geom type="box" size="0.2 0.3 0.4"/>
      <body pos="0.3 0.1 0.4">
        <joint name="hinge" axis="1 2 3" range="-40 70" armature="0.2"/>
        <joint name="slide" type="slide" axis="0 1 0" range="-0.2 0.4" armature="0.1"/>
        <geom size="0.12" pos="0.1 0.2 0"/>
        <body pos="0.2 0 0"><geom size="0.1"/></body>
      </body>
      <body pos="-0.2 0.4 0.1">
        <joint type="ball"/><geom type="box" size="0.1 0.2 0.15"/>
      </body>
      <body pos="0 0.2 -0.3">
        <geom size="0.1"/>
        <body pos="0.1 0.2 0.3">
          <joint axis="1 0 0"/><geom size="0.15" pos="0 0.2 0.1"/>
        </body>
      </body>
    </body>
    <body pos="2 0 1">
      <joint name="simple" type="slide" axis="1 0 1" armature="0.7"/><geom size="0.2"/>
    </body>
    <body pos="3 0 1">
      <joint type="slide" axis="1 0 0" armature="0.3"/><geom size="0.1"/>
    </body>
  </worldbody>
  <tendon>
    <fixed armature="3"><joint joint="hinge" coef="2"/><joint joint="slide" coef="-0.7"/></fixed>
    <fixed armature="5"><joint joint="hinge" coef="-1"/><joint joint="slide" coef="0.4"/></fixed>
    <fixed armature="0"><joint joint="simple" coef="3"/></fixed>
  </tendon>
</mujoco>
"""


def _check(mjm, nenv, dtype, *, boundary=False, keyframe=False, world=False):
    sources = testing.states(mjm, nenv, seed=914)
    rng = np.random.default_rng(223)
    for source in sources:
        if keyframe:
            mujoco.mj_resetDataKeyframe(mjm, source, 0)
        else:
            mujoco.mj_integratePos(mjm, source.qpos, rng.normal(size=mjm.nv), 0.4)
        if boundary:
            source.qvel[:] = 0
            for joint in range(mjm.njnt):
                if mjm.jnt_limited[joint] and mjm.jnt_type[joint] in (
                    mujoco.mjtJoint.mjJNT_HINGE, mujoco.mjtJoint.mjJNT_SLIDE
                ):
                    source.qpos[mjm.jnt_qposadr[joint]] = mjm.jnt_range[joint, 1]
        mujoco.mj_kinematics(mjm, source)
        mujoco.mj_comPos(mjm, source)
        mujoco.mj_tendon(mjm, source)
        if world:
            source.cinert[0] = np.arange(10) + 1

    model = loader.put_model(mjm).cast(dtype)
    data = loader.put_data(mjm, sources, model, dtype=dtype)
    data.crb.fill(np.nan)
    data.M.fill(np.nan)
    snapshot = {field.name: getattr(data, field.name).copy() for field in fields(data)
                if field.name not in ("nenv", "dtype")}
    output = launcher.run_segment(model, data, "crb", device="reference")
    assert output is not data
    assert output.crb.dtype == output.M.dtype == np.dtype(dtype)
    assert output.crb.shape == (nenv, mjm.nbody, 10)
    assert output.M.shape == (nenv, mjm.nC)
    for name, value in snapshot.items():
        np.testing.assert_array_equal(getattr(data, name), value, err_msg=name)
        if name not in crb.BINDING.writes:
            assert getattr(output, name) is getattr(data, name)

    expected_crb, expected_mass, expected_dense = [], [], []
    for source in sources:
        mujoco.mj_makeM(mjm, source)
        dense = np.empty((mjm.nv, mjm.nv))
        mujoco.mj_fullM(mjm, source, dense)
        expected_crb.append(source.crb.copy())
        expected_mass.append(source.M.copy())
        expected_dense.append(dense)
    testing.assert_fields(
        {"crb": output.crb, "M": output.M},
        {"crb": np.stack(expected_crb), "M": np.stack(expected_mass)}, "crb", dtype=dtype,
    )
    dense = loader.get_data(model, output)["M"]
    np.testing.assert_array_equal(dense, dense.swapaxes(-1, -2))
    testing.assert_fields({"M": dense}, {"M": np.stack(expected_dense)}, "crb", dtype=dtype)
    return model, data, output


@pytest.mark.parametrize("name,index", [("pendula", 0), ("humanoid", 0)] + [("tendon", n) for n in range(13)])
@pytest.mark.parametrize("nenv", [1, 4])
@pytest.mark.parametrize("dtype", [np.float64, np.float32])
def test_smooth_and_tendons(name, index, nenv, dtype):
    _check(testing.model(name, index), nenv, dtype)


@pytest.mark.parametrize("jacobian", [mujoco.mjtJacobian.mjJAC_DENSE, mujoco.mjtJacobian.mjJAC_SPARSE])
@pytest.mark.parametrize("dtype", [np.float64, np.float32])
def test_tendon_armature_keyframe(jacobian, dtype):
    mjm = testing.model("tendon")
    mjm.opt.jacobian = jacobian
    _check(mjm, 4, dtype, keyframe=True)


@pytest.mark.parametrize("dtype", [np.float64, np.float32])
def test_branching_welds_simple_dof_limits_and_world(dtype):
    mjm = mujoco.MjModel.from_xml_string(_TREE)
    assert np.any(mjm.dof_simplenum)
    model, data, output = _check(mjm, 4, dtype, boundary=True, world=True)
    np.testing.assert_array_equal(output.crb[:, 0], data.cinert[:, 0])
    tables = indices(model)
    assert indices(model) is tables
    assert all(not table.flags.writeable for table in tables)


@pytest.mark.parametrize("dtype", [np.float64, np.float32])
def test_zero_dofs(dtype):
    _check(mujoco.MjModel.from_xml_string("<mujoco><worldbody><geom size='0.2'/></worldbody></mujoco>"),
           4, dtype)


@pytest.mark.parametrize("dtype", [np.float64, np.float32])
def test_empty_environment_batch(dtype):
    model = loader.put_model(testing.model("tendon")).cast(dtype)
    data = loader.make_data(model, 0, dtype)
    output = crb.run(model, data)
    assert output.M.shape == (0, model.nC)
    assert output.crb.shape == (0, model.nbody, 10)
    assert output.M.dtype == output.crb.dtype == np.dtype(dtype)


def test_unsupported_options():
    model = loader.put_model(testing.model("pendula"))
    data = loader.make_data(model, 1)
    sleeping = replace(model, opt=replace(model.opt, enableflags=EnableBit.SLEEP))
    with pytest.raises(NotImplementedError, match="SLEEP"):
        crb.run(sleeping, data)
    arrays = dict(model.arrays)
    arrays["actuator_armature"] = np.ones_like(model.actuator_armature)
    with pytest.raises(NotImplementedError, match="actuator_armature"):
        crb.run(replace(model, arrays=arrays), data)


def test_binding():
    assert crb.BINDING.segment == "crb"
    assert crb.BINDING.reads == ("cinert", "cdof", "ten_J")
    assert crb.BINDING.writes == ("crb", "M")


MODELS = ('pendula', 'humanoid', 'tendon')


@pytest.fixture
def position_stage(monkeypatch):
    from tests.support import kernel_contract_checks as _testing

    monkeypatch.setitem(_testing.STAGES, 'crb', ('mj_fwdPosition',))


@pytest.mark.simulator
@pytest.mark.usefixtures('position_stage')
@pytest.mark.parametrize('model', MODELS)
def test_against_reference(model):
    from neuron_sim.rigid.core.crb import kernel as crb
    from tests.support import kernel_contract_checks as _testing

    assert crb.BINDING is numpy_ref.BINDING is static.BINDING
    if model == 'tendon':
        np.testing.assert_array_equal(testing.model(model).tendon_armature,
                                      testing.model('tendon/armature.xml').tendon_armature)
    _testing.check_against_reference('crb', model, 7, 4, 42)


@pytest.mark.simulator
@pytest.mark.usefixtures('position_stage')
def test_split_rows(monkeypatch):
    from neuron_sim.runtime import conv as _conv
    from tests.support import kernel_contract_checks as _testing

    monkeypatch.setattr(_conv, 'CAPACITY', 20000)
    _testing.check_against_reference('crb', 'humanoid', 7, 1, 42)


@pytest.mark.simulator
@pytest.mark.usefixtures('position_stage')
@pytest.mark.parametrize('joint', ('', '<joint type="slide" armature="0.5"/>'))
def test_world_and_simple_diagonal(joint):
    from neuron_sim.rigid.core.crb import kernel as crb
    from tests.support import kernel_contract_checks as _testing

    mjm = mujoco.MjModel.from_xml_string(f'<mujoco><worldbody><body>{joint}<geom size=".1"/>'
                                          '</body></worldbody></mujoco>')
    model = loader.put_model(mjm).cast(np.float32)
    data = loader.put_data(mjm, [mujoco.MjData(mjm)], model, np.float32)
    data.cinert[:] = np.arange(data.cinert.size).reshape(data.cinert.shape)
    data.cdof.fill(0)
    with _testing.simulator_only():
        actual = crb.build(model).simulate(data)
    np.testing.assert_array_equal(actual.crb, data.cinert)
    np.testing.assert_array_equal(actual.M, model.dof_M0[None, :])


@pytest.mark.simulator
@pytest.mark.usefixtures('position_stage')
@pytest.mark.parametrize('model', MODELS)
def test_padding(model):
    from tests.support import kernel_contract_checks as _testing

    _testing.check_padding('crb', model)


@pytest.mark.simulator
@pytest.mark.usefixtures('position_stage')
@pytest.mark.parametrize('model', MODELS)
@pytest.mark.parametrize('group', (1, 4))
def test_capacity(model, group):
    from tests.support import kernel_contract_checks as _testing

    assert _testing.check_capacity('crb', model, group) > 0


@pytest.mark.compiled
@pytest.mark.usefixtures('position_stage')
@pytest.mark.parametrize('model', MODELS)
def test_compiles(model):
    from tests.support import kernel_contract_checks as _testing

    assert _testing.check_compiles('crb', model) > 0


@pytest.mark.compiled
@pytest.mark.usefixtures('position_stage')
@pytest.mark.parametrize('name', MODELS)
def test_compiled_outputs(name, tmp_path):
    from neuron_sim.rigid.core.crb import kernel as crb
    from tests.support import kernel_contract_checks as _testing

    compiler = compiled_support.fresh()
    model, data = _testing.fixture('crb', name, 7, 42)
    model = model.cast(np.float32)
    kernel = crb.build(model)
    path, outputs = compiler.compile_trn2(kernel.function, *next(kernel.batches(data)),
                                          artifacts_dir=str(tmp_path), simulate_compiled=True)
    assert path
    want = numpy_ref.run(model, data)
    got = dict(zip(kernel.writes, (field[:data.nenv, 0] for field in outputs), strict=True))
    expected = {key: getattr(want, key) for key in kernel.writes}
    _testing.assert_kernel_fields('crb', name, got, expected)


@pytest.fixture
def launch(monkeypatch, tmp_path, level):
    from tests.support import kernel_contract_checks as _testing

    monkeypatch.setitem(_testing.STAGES, 'crb', ('mj_fwdPosition',))
    monkeypatch.setenv('NEURON_PLATFORM_TARGET_OVERRIDE', 'trn2')
    monkeypatch.setenv('NEURON_LOGICAL_NC_CONFIG', '1')
    from tests.support.mujoco_reference.kernel_compare import SimWatch
    from tests.support.compiled import compile_trn2

    def run(kernel, args, batch, sources):
        label = f'{batch}-{kernel.segment}'
        with SimWatch(str(Path(__file__).resolve().parents[3])) as watch:
            if level == 1:
                outputs = kernel.simulate_batch(*args)
            else:
                folder = tmp_path / label
                folder.mkdir()
                neff, outputs = compile_trn2(kernel.function, *args, artifacts_dir=str(folder), simulate_compiled=True)
                assert neff and Path(neff).stat().st_size > 0
        assert not watch.reference_hits
        if level == 1:
            assert watch.sim_calls == len(watch.kernels) == 1
            for result in watch.verdict():
                assert result.ok, result.line()
        else:
            assert not watch.sim_calls and not watch.kernels
        return outputs

    return run


def residual_case(name, model, mass, rhs, seed):
    from tests.support.mujoco_reference import metrics
    from tests.support.mujoco_reference import runner
    from tests.support.mujoco_reference import segments

    dense = layout._full_mass(model, mass)
    reference = reference_solve.solve(model, *reference_factor.factor(model, mass.copy()), rhs.copy())
    expected = [dict(M=matrix, b=force, dense={'qacc_smooth': acceleration})
                for matrix, force, acceleration in zip(dense, rhs, reference, strict=True)]
    segment = segments.get('solve_m')
    case = runner.Case(segment, segment.name, name, '', None, len(rhs), seed, 0, 1, model, model, [], expected, {})
    table = metrics.CaseTolerances(metrics.Tolerances.load(), {})

    def check(solution):
        assert solution.shape == rhs.shape and solution.dtype == np.float32 and np.isfinite(solution).all()
        results = runner.compare(case, {'qacc_smooth': solution}, table, 'kernel', 'float32')
        result, = [item for item in results if item.field == 'solve_m_residual']
        return result

    return check


def check_fields(name, kernel, outputs, reference):
    from tests.support import kernel_contract_checks as _testing

    got = dict(zip(kernel.writes, outputs, strict=True))
    want = {field: getattr(reference, field) for field in kernel.writes}
    _testing.assert_kernel_fields(kernel.segment, name, got, want)


@pytest.mark.parametrize('level', [pytest.param(1, marks=pytest.mark.simulator),
                                   pytest.param(2, marks=pytest.mark.compiled)])
@pytest.mark.parametrize('name', ['humanoid', 'quadruped'])
@pytest.mark.parametrize('nenv', [1, 7, 129])
def test_current_mass(launch, name, nenv):
    from neuron_sim.rigid.core.crb import kernel as crb
    from neuron_sim.rigid.core.factor_m import kernel as factor_m
    from neuron_sim.rigid.core.solve_m import kernel as solve_m
    from tests.support import kernel_contract_checks as _testing

    model, initial = _testing.fixture('crb', name, nenv, 42)
    inertia, factor, solver = crb.build(model), factor_m.build(model), solve_m.build(model)
    previous = None
    for frame in range(2 if nenv == 1 else 1):
        data = initial if not frame else _testing.fixture('crb', name, nenv, 43)[1]
        rhs = np.random.default_rng(1043 + frame).normal(size=(nenv, model.nv)).astype(np.float32)
        assert np.all(np.any(rhs != 0, axis=1))
        if nenv > 1:
            assert not np.array_equal(rhs[0], rhs[-1])
        chunks = []
        for index, upstream in enumerate(inertia.batches(data)):
            start = 128 * index
            count = min(128, nenv - start)
            batch = f'{name}-frame{frame}-env{start}:{start + count}'
            assert all(np.isfinite(value).all() for value in upstream)
            force = np.broadcast_to(rhs[0], solver.shapes[-1]).copy()
            force[:count, 0] = rhs[start:start + count]
            composite, matrix = launch(inertia, upstream, batch, inertia.input_names)
            original = matrix.copy()
            factors, inverse = launch(factor, (matrix,), batch, 'crb.M')
            solution = launch(solver, (factors, inverse, force), batch, 'factor_m.qLD/qLDiagInv + independent RHS')
            np.testing.assert_array_equal(matrix, original)
            np.testing.assert_array_equal(force[:count, 0], rhs[start:start + count])
            chunks.append(tuple(value[:count, 0] for value in (composite, original, factors, inverse, solution)))
        assert len(chunks) == (nenv + 127) // 128
        composite, mass, qld, diagonal, answer = map(np.concatenate, zip(*chunks, strict=True))
        inputs = data.replace(**{field: getattr(data, field).copy() for field in inertia.reads})
        check_fields(name, inertia, (composite, mass), reference_crb.run(model, inputs))
        check_fields(name, factor, (qld, diagonal), reference_factor.run(model, inputs.replace(M=mass.copy())))
        check = residual_case(name, model, mass, rhs, 42 + frame)
        result = check(answer)
        assert result.ok, result.line()
        off_diagonal = layout._full_mass(model, mass)
        rows = np.arange(model.nv)
        off_diagonal[:, rows, rows] = 0
        assert np.all(np.any(off_diagonal @ answer[..., None] != 0, axis=(1, 2)))

        if nenv > 1:
            assert not np.array_equal(mass[0], mass[-1])
            corrupted = answer.copy()
            corrupted[-1] = answer[0]
            bad = check(corrupted)
            assert not bad.ok and bad.err > bad.tol
        elif previous is None:
            previous = mass, factors, inverse
        else:
            old_mass, old_factors, old_inverse = previous
            assert not np.array_equal(old_mass, mass)
            assert not np.array_equal(old_factors, factors)
            stale = launch(solver, (old_factors, old_inverse, force), batch + '-stale', 'frame0 factors + frame1 RHS')
            bad = check(stale[:1, 0])
            assert not bad.ok and bad.err > bad.tol


CSR = ("M_rowadr", "M_rownnz", "M_colind")


def freeze(path):
    mjm = testing.model("pendula")
    sources = testing.states(mjm, 7, seed=26)
    for source in sources:
        mujoco.mj_integratePos(mjm, source.qpos, source.qvel, 0.4)
    staged = testing.staged(mjm, sources, "mj_kinematics", "mj_comPos", "mj_tendon")
    inputs = loader.put_data(mjm, staged, loader.put_model(mjm), dtype=np.float32)
    reference = testing.staged(mjm, staged, "mj_makeM")
    mjb = np.empty(mujoco.mj_sizeModel(mjm), dtype=np.uint8)
    mujoco.mj_saveModel(mjm, buffer=mjb)
    np.savez(path, mjb=mjb, **{name: getattr(mjm, name) for name in CSR},
             **{name: getattr(inputs, name) for name in BINDING.reads},
             **{name: np.stack([getattr(row, name) for row in reference]) for name in BINDING.writes})


@pytest.fixture(scope="module")
def packet(tmp_path_factory):
    path = tmp_path_factory.mktemp("crb") / "pendula.npz"
    freeze(path)
    with np.load(path, allow_pickle=False) as archive:
        model = loader.put_model(mujoco.MjModel.from_binary_path(
            "pendula.mjb", assets={"pendula.mjb": archive["mjb"].tobytes()}))
        for name in CSR:
            np.testing.assert_array_equal(archive[name], getattr(model, name), strict=True)
        inputs = {name: archive[name] for name in BINDING.reads}
        expected = {name: archive[name] for name in BINDING.writes}
    return model, inputs, expected


def check(actual, expected):
    testing.assert_fields(actual, expected, BINDING.segment, "pendula", np.float32)


def replay(packet, nenv):
    from neuron_sim.rigid.core.crb import kernel as crb
    from tests.support import kernel_contract_checks as _testing

    model, inputs, reference = packet
    order = np.arange(nenv) % len(inputs["cinert"])
    restored = {name: value[order] for name, value in inputs.items()}
    data = loader.make_data(model, nenv, np.float32).replace(**restored)
    with _testing.simulator_only():
        output = crb.build(model, G=1).simulate(data)
    return ({name: getattr(output, name) for name in BINDING.writes},
            {name: value[order] for name, value in reference.items()})


@pytest.mark.simulator
@pytest.mark.parametrize("nenv", [1, 7, 129])
def test_frozen_replay(packet, nenv):
    check(*replay(packet, nenv))


@pytest.fixture(scope="module")
def checked_batch(packet):
    actual, expected = replay(packet, 7)
    check(actual, expected)
    return actual, expected


@pytest.mark.simulator
def test_zero_offdiagonal(packet, checked_batch):
    model, _, _ = packet
    actual, expected = checked_batch
    rows = np.repeat(np.arange(model.nv), model.M_rownnz)
    lower = np.flatnonzero(rows > model.M_colind)
    slot = lower[np.argmax(np.abs(expected["M"][0, lower]))]
    assert expected["M"][0, slot] != 0
    wrong = actual["M"].copy()
    wrong[0, slot] = 0
    with pytest.raises(AssertionError, match=r"^M: "):
        check({**actual, "M": wrong}, expected)


@pytest.mark.simulator
def test_other_environment(checked_batch):
    actual, expected = checked_batch
    assert not np.array_equal(expected["M"][0], expected["M"][1])
    wrong = actual["M"].copy()
    wrong[0] = actual["M"][1]
    with pytest.raises(AssertionError, match=r"^M: "):
        check({**actual, "M": wrong}, expected)
