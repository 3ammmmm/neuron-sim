"""Implicitfast single-step assertions against C."""

from dataclasses import fields
from pathlib import Path

import mujoco
import numpy as np
import pytest

import neuron_sim
from neuron_sim.runtime import launcher, layout_contact, loader
from tests.support import compiled as compiled_support
from tests.support import fixtures as testing
from neuron_sim.rigid.integrators.integrate_implicit import static as contract
from neuron_sim.rigid.integrators.integrate_implicit import reference as numpy_ref
from neuron_sim.rigid.integrators.deriv import deriv_smooth_vel
from neuron_sim.rigid.integrators.integrate_implicit.static import BINDING
from neuron_sim.rigid.integrators.integrate_implicit import reference as integrate_implicit
from tests.rigid.integrators.test_deriv import affine_model, coupled_model

SEGMENT = 'integrate_implicit'
MODELS = ('pendula', 'humanoid', 'quadruped')
QUADRUPED_CONTACT_CAP = 7


@pytest.fixture
def implicit_models(monkeypatch):
    load = testing.model

    def implicit(name):
        mjm = load(name)
        mjm.opt.integrator = mujoco.mjtIntegrator.mjINT_IMPLICITFAST
        return mjm

    monkeypatch.setattr(testing, 'model', implicit)


@pytest.mark.simulator
def test_binding():
    from neuron_sim.rigid.integrators.integrate_implicit import kernel as integrate_implicit
    from tests.support import kernel_contract_checks as _testing

    assert integrate_implicit.BINDING is contract.BINDING is numpy_ref.BINDING
    assert _testing._stages(SEGMENT) == ('mj_forward',)


@pytest.mark.simulator
@pytest.mark.parametrize('name', MODELS)
def test_reference_and_padding(name, implicit_models):
    from tests.support import kernel_contract_checks as _testing

    _testing.check_against_reference(SEGMENT, name, 7, 4, 123)
    _testing.check_padding(SEGMENT, name)


def _compiler():
    return compiled_support.fresh()


@pytest.mark.simulator
@pytest.mark.compiled
@pytest.mark.parametrize('name', MODELS)
def test_compilation(name, implicit_models, tmp_path):
    from neuron_sim.rigid.integrators.integrate_implicit import kernel as integrate_implicit
    from tests.support import kernel_contract_checks as _testing

    assert _testing.check_compiles(SEGMENT, name) > 0
    for group in (1, 4):
        assert _testing.check_capacity(SEGMENT, name, group) > 0
    model, data = _testing.fixture(SEGMENT, name, 7, 123)
    kernel = integrate_implicit.build(model)
    expected = numpy_ref.run(model, data)
    want = {key: getattr(expected, key) for key in kernel.writes}
    neff, results = _compiler().compile_trn2(kernel.function, *next(kernel.batches(data)),
                                             artifacts_dir=str(tmp_path), simulate_compiled=True)
    assert Path(neff).stat().st_size > 0
    compiled = {key: result[:data.nenv, 0] for key, result in zip(kernel.output_names, results, strict=True)}
    simulated = kernel.simulate(data)
    for key in want.keys() - compiled.keys():
        assert want[key].size == 0
        compiled[key] = np.empty_like(want[key])
    for _label, kernel_fields in [('compiled', compiled), ('NKI', {key: getattr(simulated, key) for key in want})]:
        _testing.assert_kernel_fields(SEGMENT, name, kernel_fields, want)


def _state(mjm, spin=1.):
    mjm.opt.integrator = mujoco.mjtIntegrator.mjINT_IMPLICITFAST
    sources = testing.states(mjm, 7, 643)
    for source in sources:
        source.qvel[:] *= spin
    model = loader.put_model(mjm).cast(np.float32)
    return model, loader.put_data(mjm, testing.staged(mjm, sources, *contract.STAGES), model, np.float32)


def _check(model, data):
    from neuron_sim.rigid.integrators.integrate_implicit import kernel as integrate_implicit
    from tests.support import kernel_contract_checks as _testing

    expected = numpy_ref.run(model, data)
    with _testing.simulator_only():
        actual = integrate_implicit.build(model).simulate(data)
    keys = contract.BINDING.writes
    _testing.assert_kernel_fields(SEGMENT, '*', {key: getattr(actual, key) for key in keys},
                                  {key: getattr(expected, key) for key in keys})
    return actual



@pytest.mark.simulator
@pytest.mark.parametrize('disable_group', (False, True))
def test_act_limits_keep_nan_in_its_row(disable_group):
    """A NaN activation stays NaN through the actrange clamp of the implicit step and stays in its own environment."""
    from neuron_sim.rigid.integrators.integrate_implicit import kernel as integrate_implicit
    from tests.support import kernel_contract_checks as _testing

    mjm = testing.model('actuator/general_dyntype.xml')
    mjm.actuator_actlimited[:] = True
    mjm.actuator_actrange[:] = [-.13, .17]
    mjm.opt.disableactuator = int(disable_group)
    model, data = _state(mjm)
    act = data.act.copy()
    act[0] = np.nan
    data = data.replace(act=act, act_dot=np.linspace(-500, 500, act.size, dtype=np.float32).reshape(act.shape))
    with _testing.simulator_only():
        actual = integrate_implicit.build(model).simulate(data)
    expected = numpy_ref.run(model, data)
    assert np.isnan(expected.act[0]).all()
    assert np.isnan(actual.act[0]).all()
    assert np.isfinite(actual.act[1:]).all()
    keys = contract.BINDING.writes
    _testing.assert_kernel_fields(SEGMENT, '*', {key: getattr(actual, key)[1:] for key in keys},
                                  {key: getattr(expected, key)[1:] for key in keys})

@pytest.mark.simulator
@pytest.mark.parametrize('make', [coupled_model, affine_model, lambda: affine_model(True)])
def test_velocity_derivatives(make):
    model, data = _state(make())
    _check(model, data)


def _probe(matrix, rhs, group, artifacts=None):
    import nki
    import nki.isa as nisa
    import nki.language as nl

    from neuron_sim.runtime import conv as _conv
    from neuron_sim.rigid.integrators.integrate_implicit import kernel as integrate_implicit
    from tests.support import kernel_contract_checks as _testing

    cx = _conv.Context(group)
    augmented = cx.temp(42, 1)
    solution, valid = integrate_implicit.emit_lu6(cx, [augmented.rows(row * 7, 7) for row in range(6)])
    shapes, ops = tuple(cx.shapes), tuple(cx.ops)
    answer, flag = solution.slot, valid.slot

    @nki.jit
    def probe(inputs):
        slots = [nl.ndarray(shape, dtype=nl.float32, buffer=nl.sbuf) for shape in shapes]
        nisa.dma_copy(dst=slots[0], src=inputs.reshape(shapes[0]))
        _conv.execute_ops(slots, ops)
        values = nl.ndarray((128, group, 6), dtype=nl.float32, buffer=nl.shared_hbm)
        mask = nl.ndarray((128, group), dtype=nl.float32, buffer=nl.shared_hbm)
        nisa.dma_copy(dst=values, src=slots[answer].reshape(values.shape))
        nisa.dma_copy(dst=mask, src=slots[flag].reshape(mask.shape))
        return values, mask

    count = len(rhs)
    inputs = np.concatenate((matrix, rhs[:, :, None]), axis=2)
    inputs = inputs[np.arange(128 * group) % count].reshape(128, group, 42)
    if artifacts is None:
        with _testing.simulator_only():
            result, mask = nki.simulate(probe)(inputs)
    else:
        neff, (result, mask) = _compiler().compile_trn2(probe, inputs, artifacts_dir=str(artifacts),
                                                        simulate_compiled=True)
        assert Path(neff).stat().st_size > 0
    return result.reshape(-1, 6)[:count], mask.ravel()[:count]


def _compare(segment, field, actual, expected):
    from tests.support import kernel_contract_checks as _testing

    _testing.assert_kernel_fields(segment, '*', {field: actual}, {field: expected})


@pytest.mark.simulator
@pytest.mark.parametrize('compiled', [False, pytest.param(True, marks=pytest.mark.compiled)])
def test_pivots_and_small_pivot_threshold(compiled, tmp_path):
    rng = np.random.default_rng(517)
    matrix = np.stack([np.roll(np.eye(6), offset, axis=0) for offset in range(6)]).astype(np.float32)
    matrix[4:, :, -1] *= np.array([1e-15, 0.5e-15], np.float32)[:, None]
    rhs = (matrix @ rng.normal(size=(6, 6, 1)).astype(np.float32))[:, :, 0]
    solution, valid = _probe(matrix, rhs, 4, tmp_path if compiled else None)
    np.testing.assert_array_equal(valid, [1, 1, 1, 1, 1, 0])
    expected = numpy_ref._solve_free(matrix, rhs, np.zeros_like(rhs))
    _compare('solve_m', 'qacc_smooth', solution[:5], expected[:5])
    assert np.isfinite(solution).all()


@pytest.mark.simulator
def test_gyroscopic_original_system():
    model, data = _state(mujoco.MjModel.from_xml_string('''<mujoco><option timestep=".01"/>
        <worldbody><body><freejoint/><geom type="box" size=".1 .2 .3" pos=".12 -.03 .08"/>
        <body pos=".2 -.1 .3"><geom type="box" size=".1 .2 .3"/></body></body></worldbody></mujoco>'''), 30.)
    actual = _check(model, data)
    body, dofs, mass, rows, cols, addresses, drows, dcols = contract.implicit_tables(model)[3][0]
    matrix = np.zeros((data.nenv, 6, 6), np.float32)
    matrix[:, rows, cols] = matrix[:, cols, rows] = data.M[:, mass]
    matrix[:, drows, dcols] -= model.opt.timestep * deriv_smooth_vel(model, data)[:, addresses]
    matrix += model.opt.timestep * numpy_ref._free_bias(data, body, dofs)
    assert np.max(abs(matrix - matrix.transpose(0, 2, 1))) > 0.1
    rhs = data.qfrc_smooth + data.qfrc_constraint
    solution, valid = _probe(matrix, rhs, 1)
    np.testing.assert_array_equal(valid, np.ones(data.nenv))
    _compare('solve_m', 'qacc_smooth', solution, numpy_ref._solve_free(matrix, rhs, rhs))
    _compare(SEGMENT, 'qvel', actual.qvel, data.qvel + model.opt.timestep * solution)
    residual = (matrix @ solution[:, :, None])[:, :, 0] - rhs
    scale = (abs(matrix) @ abs(solution[:, :, None]))[:, :, 0] + abs(rhs)
    error = np.divide(abs(residual), scale, out=np.zeros_like(rhs), where=scale != 0)
    _compare('solve_m', 'solve_m_residual', error, np.zeros_like(error))


@pytest.mark.simulator
def test_mixed_fallback_advances_selected_acceleration():
    model, data = _state(mujoco.MjModel.from_xml_string('''<mujoco><option timestep=".125" gravity="0 0 0"/>
        <worldbody><body><freejoint/><geom size=".1" mass="2"/><site name="s"/></body></worldbody>
        <actuator><general site="s" biastype="affine" biasprm="0 0 16"/></actuator></mujoco>'''), 0.)
    data.actuator_moment[:] = 0
    data.actuator_moment[:, 0, 0] = np.where(np.arange(data.nenv) % 2, 1., .5)
    data.qfrc_smooth[:] = 1
    data.qfrc_constraint[:] = 0
    actual = _check(model, data)
    _, _, addresses, rows, cols, *_ = contract.implicit_tables(model)[3][0]
    matrix = np.zeros((data.nenv, 6, 6), dtype=np.float32)
    matrix[:, rows, cols] = matrix[:, cols, rows] = data.M[:, addresses]
    matrix[:, 0, 0] -= 2 * data.actuator_moment[:, 0, 0] ** 2
    local, valid = _probe(matrix, data.qfrc_smooth, 4)
    np.testing.assert_array_equal(valid, np.arange(data.nenv) % 2 == 0)
    selected = np.where(valid != 0, np.float32(.125 / 1.5), np.float32(.125 / 2))
    _compare(SEGMENT, 'qvel', actual.qvel[:, 0], selected)
    _compare(SEGMENT, 'qvel', actual.qvel[::2], local[::2] * .125)
    _compare(SEGMENT, 'qpos', actual.qpos[:, 0], data.qpos[:, 0] + .125 * selected)


def integration_model(name):
    if name != "quadruped":
        return testing.model(name)
    spec = mujoco.MjSpec.from_file(str(neuron_sim.asset("quadruped/quadruped.xml")))
    spec.add_numeric(name="max_contact_points", data=[QUADRUPED_CONTACT_CAP])
    return spec.compile()


def test_quadruped_per_prism_uncapped_snapshot_budget():
    mjm = integration_model("quadruped")
    layout = layout_contact.make_contact_layout(loader.put_model(mjm))
    assert [family.name for family in layout.families] == ["hfield_sphere"]
    assert layout.npair == 4
    assert mjm.opt.cone == mujoco.mjtCone.mjCONE_PYRAMIDAL
    candidates = 0
    contact_rows = 0
    for (terrain, _), dim in zip(layout.pair_geom, layout.pair_dim, strict=True):
        asset = mjm.geom_dataid[terrain]
        rows, cols = int(mjm.hfield_nrow[asset]), int(mjm.hfield_ncol[asset])
        assert (rows, cols) == (240, 280)
        width = 2 * (rows - 1) * (cols - 1)
        candidates += width
        contact_rows += width * 2 * (int(dim) - 1)
    limit_rows = 2 * np.count_nonzero(mjm.jnt_limited)
    assert (candidates, limit_rows) == (533448, 24)
    assert 129 * (limit_rows + contact_rows) * mjm.nv * np.dtype(np.float64).itemsize == 39637766016


def check_step(mjm, nenv, dtype, *, spin=False, full_step=False, check_capacity=False):
    mjm.opt.integrator = mujoco.mjtIntegrator.mjINT_IMPLICITFAST
    sources = testing.states(mjm, nenv, seed=911)
    if spin:
        for source in sources:
            source.qvel[:] *= 30
    prepared = testing.staged(mjm, sources, "mj_forward")
    model = loader.put_model(mjm).cast(dtype)
    data = loader.put_data(mjm, prepared, model, dtype=dtype)
    if check_capacity:
        assert data.contact_dim.shape == (nenv, QUADRUPED_CONTACT_CAP)
        assert data.efc_J.shape == (nenv, 24 + 4 * QUADRUPED_CONTACT_CAP, mjm.nv)
        np.testing.assert_array_equal(data.ncon, [source.ncon for source in prepared])
        np.testing.assert_array_equal(data.efc_active.sum(axis=1), [source.nefc for source in prepared])
    originals = {field.name: getattr(data, field.name).copy() for field in fields(data)
                 if field.name not in ("nenv", "dtype")}
    output = launcher.run_segment(model, data, "integrate_implicit", device="reference")
    reference = testing.staged(mjm, sources if full_step else prepared, "mj_step" if full_step else "mj_implicit")
    testing.assert_fields(
        {name: getattr(output, name) for name in BINDING.writes},
        {name: np.stack([getattr(source, name) for source in reference]) for name in BINDING.writes},
        "integrate_implicit", dtype=dtype,
    )
    assert output is not data
    assert integrate_implicit.BINDING is BINDING
    for name, original in originals.items():
        for env, (actual, expected) in enumerate(zip(getattr(data, name), original, strict=True)):
            np.testing.assert_array_equal(actual, expected, err_msg=f"{name}[{env}]", strict=True)
        if name not in BINDING.writes:
            assert getattr(output, name) is getattr(data, name)
    return model, data, output


@pytest.mark.parametrize("dtype", [np.float64, np.float32])
@pytest.mark.parametrize("nenv", [1, 7, 129])
@pytest.mark.parametrize("name", ["pendula", "humanoid", "quadruped", "actuator/general_dyntype.xml"])
def test_single_step(name, nenv, dtype):
    check_step(integration_model(name), nenv, dtype, check_capacity=name == "quadruped")


@pytest.mark.parametrize("dtype", [np.float64, np.float32])
@pytest.mark.parametrize("jacobian", [mujoco.mjtJacobian.mjJAC_DENSE, mujoco.mjtJacobian.mjJAC_SPARSE])
def test_coupled_tendon(dtype, jacobian):
    mjm = coupled_model()
    mjm.opt.jacobian = jacobian
    check_step(mjm, 7, dtype)


@pytest.mark.parametrize("dtype", [np.float64, np.float32])
@pytest.mark.parametrize("dynamic", [False, True])
def test_affine_velocity_terms(dtype, dynamic):
    check_step(affine_model(dynamic), 7, dtype)


@pytest.mark.parametrize("dtype", [np.float64, np.float32])
@pytest.mark.parametrize("fixed_child", [False, True])
def test_standalone_free_gyroscopic_block(dtype, fixed_child):
    child = '<body pos=".2 -.1 .3"><geom type="box" size=".1 .2 .3"/></body>' if fixed_child else ''
    mjm = mujoco.MjModel.from_xml_string(f'''
      <mujoco><option timestep=".01"/><worldbody>
        <body pos="0 0 2"><freejoint/>
          <geom type="box" size=".1 .2 .3" pos=".12 -.03 .08"/>{child}
        </body><body pos="3 0 0"><joint name="hinge"/><geom size=".1"/></body>
      </worldbody><actuator><velocity joint="hinge" kv="2"/></actuator></mujoco>''')
    mjm.dof_damping[:] = np.linspace(.1, 1, mjm.nv)
    model, data, output = check_step(mjm, 7, dtype, spin=True)
    assert len(integrate_implicit.implicit_tables(model)[3]) == 1
    assert np.any(output.qvel[:, 3:6] != data.qvel[:, 3:6] + model.opt.timestep * data.qacc[:, 3:6])


@pytest.mark.parametrize("dtype", [np.float64, np.float32])
def test_full_step_and_environment_permutation(dtype):
    model, data, output = check_step(testing.model("pendula"), 129, dtype, full_step=True)
    order = np.random.default_rng(317).permutation(data.nenv)
    shuffled = data.replace(**{field.name: getattr(data, field.name)[order]
                              for field in fields(data) if field.name not in ("nenv", "dtype")})
    actual = integrate_implicit.run(model, shuffled)
    for name in BINDING.writes:
        np.testing.assert_array_equal(getattr(actual, name), getattr(output, name)[order])


@pytest.mark.parametrize("dtype", [np.float64, np.float32])
@pytest.mark.parametrize("name", ["pendula", "humanoid", "quadruped", "empty", "free"])
def test_empty_batches_and_models(dtype, name):
    if name == "empty":
        mjm = mujoco.MjModel.from_xml_string("<mujoco/>")
    elif name == "free":
        mjm = mujoco.MjModel.from_xml_string(
            '<mujoco><worldbody><body><freejoint/><geom size=".1"/></body></worldbody></mujoco>'
        )
    else:
        mjm = integration_model(name)
    mjm.opt.integrator = mujoco.mjtIntegrator.mjINT_IMPLICITFAST
    model = loader.put_model(mjm).cast(dtype)
    for nenv in (0, 7) if name == "empty" else (0,):
        data = loader.make_data(model, nenv, dtype=dtype)
        output = integrate_implicit.run(model, data)
        for field in BINDING.writes:
            assert getattr(output, field).shape == getattr(data, field).shape
            assert getattr(output, field).dtype == dtype


def test_wrong_integrator():
    model = loader.put_model(testing.model("pendula"))
    with pytest.raises(NotImplementedError, match="IMPLICITFAST"):
        integrate_implicit.run(model, loader.make_data(model, 1))


@pytest.mark.parametrize("dtype", [np.float64, np.float32])
def test_singular_local_block_retains_sparse_answer(dtype):
    mjm = mujoco.MjModel.from_xml_string('''
      <mujoco><option integrator="implicitfast" timestep=".125" gravity="0 0 0"/>
        <worldbody><body><freejoint/><geom size=".1" mass="1"/><site name="site"/></body></worldbody>
        <actuator><general site="site" gear="1 0 0 0 0 0" gainprm="0"
          biastype="affine" biasprm="0 0 8"/></actuator>
      </mujoco>''')
    sources = testing.states(mjm, 7, seed=643)
    for source in sources:
        source.qpos[:] = mjm.qpos0
        source.qvel[:] = 0
        source.qfrc_applied[:] = 1
        source.xfrc_applied[:] = 0
    prepared = testing.staged(mjm, sources, "mj_forward")
    model = loader.put_model(mjm).cast(dtype)
    data = loader.put_data(mjm, prepared, model, dtype=dtype)
    output = integrate_implicit.run(model, data)
    reference = testing.staged(mjm, prepared, "mj_implicit")
    testing.assert_fields(
        {name: getattr(output, name) for name in BINDING.writes},
        {name: np.stack([getattr(source, name) for source in reference]) for name in BINDING.writes},
        "integrate_implicit", dtype=dtype,
    )
