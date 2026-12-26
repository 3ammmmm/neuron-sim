"""One-step integration checked against independently advanced MuJoCo states."""

from dataclasses import fields, replace
from pathlib import Path

import mujoco
import numpy as np
import pytest

from neuron_sim.runtime import launcher, loader
from tests.support import compiled as compiled_support
from tests.support import fixtures as testing
from neuron_sim.rigid.integrators.integrate_euler import static as contract
from neuron_sim.rigid.integrators.integrate_euler import reference as numpy_ref
from neuron_sim.rigid.integrators.integrate_euler.static import BINDING, integration_tables
from neuron_sim.rigid.integrators.integrate_euler import reference as integrate_euler
from neuron_sim.types import DisableBit, EnableBit

SEGMENT = 'integrate_euler'
MODELS = ('pendula', 'humanoid', 'actuator', 'quadruped')


@pytest.fixture
def stages(monkeypatch):
    from tests.support import kernel_contract_checks as _testing

    monkeypatch.setitem(_testing.STAGES, SEGMENT, ('mj_forward',))


@pytest.mark.simulator
@pytest.mark.usefixtures('stages')
def test_binding():
    from neuron_sim.rigid.integrators.integrate_euler import kernel as integrate_euler

    assert integrate_euler.BINDING is numpy_ref.BINDING is contract.BINDING


@pytest.mark.simulator
@pytest.mark.usefixtures('stages')
@pytest.mark.parametrize('name', MODELS)
def test_reference_and_padding(name):
    from tests.support import kernel_contract_checks as _testing

    _testing.check_against_reference(SEGMENT, name, 7, 4, 123)
    _testing.check_padding(SEGMENT, name)


@pytest.mark.simulator
@pytest.mark.compiled
@pytest.mark.usefixtures('stages')
@pytest.mark.parametrize('name', MODELS)
def test_compile_and_capacity(name):
    from tests.support import kernel_contract_checks as _testing

    assert _testing.check_compiles(SEGMENT, name) > 0
    for group in (1, 4):
        assert _testing.check_capacity(SEGMENT, name, group) > 0


@pytest.mark.simulator
@pytest.mark.compiled
@pytest.mark.usefixtures('stages')
@pytest.mark.parametrize('name', (*MODELS, 'actuator/arm26.xml', 'actuator/general_dyntype.xml',
                                  'actuator/tendon_force_clamp.xml'))
def test_compiled_program(name, tmp_path):
    from neuron_sim.rigid.integrators.integrate_euler import kernel as integrate_euler
    from tests.support import kernel_contract_checks as _testing

    compiler = compiled_support.fresh()
    model, data = _testing.fixture(SEGMENT, name, 7, 123)
    kernel = integrate_euler.build(model)
    expected = numpy_ref.run(model, data)
    want = {key: getattr(expected, key) for key in kernel.writes}
    neff, results = compiler.compile_trn2(kernel.function, *next(kernel.batches(data)),
                                          artifacts_dir=str(tmp_path), simulate_compiled=True)
    assert Path(neff).stat().st_size > 0
    got = {key: array[:data.nenv, 0] for key, array in zip(kernel.output_names, results, strict=True)}
    for key in kernel.writes:
        if key not in got:
            got[key] = np.empty((data.nenv, 0), np.float32)
    with _testing.simulator_only():
        simulated = kernel.simulate(data)
    for _label, kernel_fields in [('compiled', got), ('NKI', {key: getattr(simulated, key) for key in want})]:
        _testing.assert_kernel_fields(SEGMENT, name, kernel_fields, want)


def _state(mjm):
    model = loader.put_model(mjm).cast(np.float32)
    states = testing.staged(mjm, testing.states(mjm, 7, 512), 'mj_forward')
    return model, loader.put_data(mjm, states, model, np.float32)


@pytest.mark.simulator
@pytest.mark.usefixtures('stages')
def test_no_eulerdamp(monkeypatch):
    from neuron_sim.rigid.integrators.integrate_euler import kernel as integrate_euler
    from tests.support import kernel_contract_checks as _testing

    mjm = testing.model('pendula')
    mjm.opt.disableflags |= int(DisableBit.EULERDAMP)
    model, data = _state(mjm)

    def forbidden(*args):
        pytest.fail('emitted a damping operation with EULERDAMP disabled')

    for name in ('emit_factor', 'emit_solve'):
        monkeypatch.setattr(integrate_euler, name, forbidden)
    with _testing.simulator_only():
        kernel = integrate_euler.build(model)
        output = kernel.simulate(data)
    assert not {'M', 'qfrc_smooth', 'qfrc_constraint'}.intersection(kernel.input_names)
    np.testing.assert_array_equal(output.qvel, data.qvel + model.opt.timestep * data.qacc)
    np.testing.assert_array_equal(output.qacc_warmstart, data.qacc)


@pytest.mark.simulator
@pytest.mark.usefixtures('stages')
@pytest.mark.parametrize('disable_group', (False, True))
def test_act_limits(disable_group):
    from neuron_sim.rigid.integrators.integrate_euler import kernel as integrate_euler
    from tests.support import kernel_contract_checks as _testing

    mjm = testing.model('actuator/general_dyntype.xml')
    mjm.actuator_actlimited[:] = True
    mjm.actuator_actrange[:] = [-.13, .17]
    mjm.opt.disableactuator = int(disable_group)
    model, data = _state(mjm)
    data = data.replace(act_dot=np.linspace(-500, 500, data.act.size, dtype=np.float32).reshape(data.act.shape))
    actual = integrate_euler.build(model).simulate(data)
    _testing.assert_kernel_fields(SEGMENT, '*', {'act': actual.act}, {'act': numpy_ref.run(model, data).act})


@pytest.mark.simulator
@pytest.mark.usefixtures('stages')
@pytest.mark.parametrize('disable_group', (False, True))
def test_act_limits_keep_nan_in_its_row(disable_group):
    """A NaN activation stays NaN through the actrange clamp and stays in its own environment."""
    from neuron_sim.rigid.integrators.integrate_euler import kernel as integrate_euler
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
        actual = integrate_euler.build(model).simulate(data)
    expected = numpy_ref.run(model, data)
    assert np.isnan(expected.act[0]).all()
    assert np.isnan(actual.act[0]).all()
    assert np.isfinite(actual.act[1:]).all()
    _testing.assert_kernel_fields(SEGMENT, '*', {'act': actual.act[1:]}, {'act': expected.act[1:]})


@pytest.mark.simulator
@pytest.mark.usefixtures('stages')
def test_quaternion_twenty_steps():
    from neuron_sim.rigid.integrators.integrate_euler import kernel as integrate_euler
    from tests.support import kernel_contract_checks as _testing

    mjm = mujoco.MjModel.from_xml_string('''<mujoco><worldbody>
        <body><freejoint/><geom size=".1"/></body>
        <body pos="0 1 1"><joint type="ball"/><geom size=".1"/></body>
        </worldbody></mujoco>''')
    model, data = _state(mjm)
    expected = data
    kernel = integrate_euler.build(model)
    for _ in range(20):
        data = kernel.simulate(data)
        expected = numpy_ref.run(model, expected)
    _testing.assert_kernel_fields(SEGMENT, '*', {'qpos': data.qpos}, {'qpos': expected.qpos})
    for _, _, indices, _ in contract.integration_tables(model)[0]:
        norms = np.linalg.norm(data.qpos[:, indices], axis=-1)
        _testing.assert_kernel_fields(SEGMENT, '*', {'qpos': norms}, {'qpos': np.ones_like(norms)})


@pytest.mark.simulator
@pytest.mark.usefixtures('stages')
def test_fused_advance_with_old_velocity(monkeypatch):
    from neuron_sim.rigid.integrators.integrate_euler import kernel as integrate_euler
    from tests.support import kernel_contract_checks as _testing

    model, data = _state(testing.model('quadruped'))
    original = {key: getattr(data, key).copy() for key in contract.BINDING.reads}

    def emit_twice(cx, model, constants):
        cx.model = model
        for _ in range(2):
            integrate_euler.emit_advance(cx, cx.fields['qacc'], None, qvel=cx.fields['qvel'])

    monkeypatch.setattr(integrate_euler, 'emit', emit_twice)
    actual = integrate_euler.build(model).simulate(data)
    expected = data
    for _ in range(2):
        expected = numpy_ref.advance(model, expected, expected.qacc, expected.act_dot, qvel=expected.qvel)
    keys = contract.BINDING.writes
    _testing.assert_kernel_fields(SEGMENT, 'quadruped', {key: getattr(actual, key) for key in keys},
                                  {key: getattr(expected, key) for key in keys})
    for key, value in original.items():
        np.testing.assert_array_equal(getattr(data, key), value)



@pytest.mark.simulator
@pytest.mark.usefixtures('stages')
def test_fused_advance_act_limits_keep_nan_in_its_row(monkeypatch):
    """The fused advance (old velocity drives position) keeps a NaN activation NaN and in its own environment."""
    from neuron_sim.rigid.integrators.integrate_euler import kernel as integrate_euler
    from tests.support import kernel_contract_checks as _testing

    mjm = testing.model('actuator/general_dyntype.xml')
    mjm.actuator_actlimited[:] = True
    mjm.actuator_actrange[:] = [-.13, .17]
    model, data = _state(mjm)
    act = data.act.copy()
    act[0] = np.nan
    data = data.replace(act=act, act_dot=np.linspace(-500, 500, act.size, dtype=np.float32).reshape(act.shape))

    def fused(cx, model, constants):
        cx.model = model
        integrate_euler.emit_advance(cx, cx.fields['qacc'], cx.fields['act_dot'], qvel=cx.fields['qvel'])

    monkeypatch.setattr(integrate_euler, 'emit', fused)
    with _testing.simulator_only():
        actual = integrate_euler.build(model).simulate(data)
    expected = numpy_ref.advance(model, data, data.qacc, data.act_dot, qvel=data.qvel)
    assert np.isnan(expected.act[0]).all()
    assert np.isnan(actual.act[0]).all()
    assert np.isfinite(actual.act[1:]).all()
    keys = contract.BINDING.writes
    _testing.assert_kernel_fields(SEGMENT, '*', {key: getattr(actual, key)[1:] for key in keys},
                                  {key: getattr(expected, key)[1:] for key in keys})

def _check(mjm, nenv, dtype, *, forward=True, override=False):
    sources = testing.states(mjm, nenv, seed=231)
    if forward:
        sources = testing.staged(mjm, sources, "mj_forward")
    else:
        for source in sources:
            source.qvel[:] = 1
            source.qacc[:] = 1
    model = loader.put_model(mjm).cast(dtype)
    data = loader.put_data(mjm, sources, model, dtype=dtype)
    originals = {field.name: getattr(data, field.name).copy() for field in fields(data)
                 if field.name not in ("nenv", "dtype")}
    if override:
        position_velocity = -data.qvel.copy()
        output = integrate_euler.advance(model, data, data.qacc, data.act_dot, position_velocity)
    else:
        output = launcher.run_segment(model, data, "integrate_euler", device="reference")
    expected = testing.staged(mjm, sources, "mj_Euler")
    if override:
        for source, target, velocity in zip(sources, expected, position_velocity, strict=True):
            target.qpos[:] = source.qpos
            mujoco.mj_integratePos(mjm, target.qpos, velocity.astype(np.float64), mjm.opt.timestep)
    testing.assert_fields(
        {name: getattr(output, name) for name in integrate_euler.BINDING.writes},
        {name: np.stack([getattr(source, name) for source in expected])
         for name in integrate_euler.BINDING.writes},
        "integrate_euler", dtype=dtype,
    )
    assert output is not data
    for name, original in originals.items():
        np.testing.assert_array_equal(getattr(data, name), original, err_msg=name)
        if name not in integrate_euler.BINDING.writes:
            assert getattr(output, name) is getattr(data, name)
    np.testing.assert_array_equal(output.qacc_warmstart, data.qacc)
    return model, data, output


@pytest.mark.parametrize("dtype", [np.float64, np.float32])
@pytest.mark.parametrize("nenv", [1, 7])
@pytest.mark.parametrize("name", ["pendula", "humanoid", "actuator/general_dyntype.xml", "quadruped"])
def test_one_step(name, nenv, dtype):
    _check(testing.model(name), nenv, dtype)


@pytest.mark.parametrize("dtype", [np.float64, np.float32])
@pytest.mark.parametrize("jacobian", [mujoco.mjtJacobian.mjJAC_DENSE, mujoco.mjtJacobian.mjJAC_SPARSE])
def test_eulerdamp(dtype, jacobian):
    mjm = testing.model("pendula")
    mjm.opt.jacobian = jacobian
    assert np.any(mjm.dof_damping > 0)
    model, data, output = _check(mjm, 7, dtype)
    assert not np.array_equal(output.qvel, data.qvel + model.opt.timestep * data.qacc)


@pytest.mark.parametrize("dtype", [np.float64, np.float32])
@pytest.mark.parametrize("flag", [DisableBit.EULERDAMP, DisableBit.DAMPER])
def test_disable_eulerdamp(dtype, flag, monkeypatch):
    mjm = testing.model("pendula")
    mjm.opt.disableflags |= int(flag)

    def forbidden(*args):
        raise AssertionError("disabled damping must not factor or solve")

    monkeypatch.setattr(integrate_euler.factor_m, "factor", forbidden)
    monkeypatch.setattr(integrate_euler.solve_m, "solve", forbidden)
    model, data, output = _check(mjm, 7, dtype, forward=False)
    np.testing.assert_array_equal(output.qvel, data.qvel + dtype(model.opt.timestep))


@pytest.mark.parametrize("dtype", [np.float64, np.float32])
def test_zero_damping(dtype, monkeypatch):
    mjm = testing.model("pendula")
    mjm.dof_damping[:] = 0

    def forbidden(*args):
        raise AssertionError("zero damping must not factor")

    monkeypatch.setattr(integrate_euler.factor_m, "factor", forbidden)
    _check(mjm, 7, dtype)


@pytest.mark.parametrize("dtype", [np.float64, np.float32])
@pytest.mark.parametrize("disabled", ["none", "all", "group"])
def test_activation_ranges_and_exact_filter(dtype, disabled):
    mjm = testing.model("actuator/general_dyntype.xml")
    mjm.actuator_actlimited[1:] = True
    mjm.actuator_actrange[1:] = [-0.15, 0.2]
    mjm.actuator_dynprm[-1, 0] = 0
    mjm.actuator_group[1:] = 2
    if disabled == "all":
        mjm.opt.disableflags |= int(DisableBit.ACTUATION)
    elif disabled == "group":
        mjm.opt.disableactuator = 1 << 2
    _check(mjm, 7, dtype)


@pytest.mark.parametrize("dtype", [np.float64, np.float32])
@pytest.mark.parametrize("override", [False, True])
def test_quaternions_and_velocity_override(dtype, override):
    mjm = mujoco.MjModel.from_xml_string('''
      <mujoco><worldbody>
        <body><freejoint/><geom type="box" size=".1 .2 .3"/></body>
        <body pos="0 0 2"><joint type="ball"/><geom size=".2"/>
          <body pos="0 0 1"><joint type="hinge"/><geom size=".1"/></body>
        </body>
      </worldbody></mujoco>''')
    model, _, output = _check(mjm, 129, dtype, override=override)
    for _, _, quaternion, _ in integration_tables(model)[0]:
        norms = np.linalg.norm(output.qpos[:, quaternion], axis=-1)
        testing.assert_fields({"qpos": norms}, {"qpos": np.ones_like(norms)}, "integrate_euler", dtype=dtype)


@pytest.mark.parametrize("dtype", [np.float64, np.float32])
def test_step_forward_snapshot(dtype):
    mjm = testing.model("constraints")
    mjm.opt.integrator = mujoco.mjtIntegrator.mjINT_EULER
    sources = testing.states(mjm, 7, seed=541)
    prepared = testing.staged(mjm, sources, "mj_forward")
    model = loader.put_model(mjm).cast(dtype)
    data = loader.put_data(mjm, prepared, model, dtype=dtype)
    output = launcher.run_segment(model, data, "integrate_euler", device="reference")
    expected = testing.staged(mjm, sources, "mj_step")
    testing.assert_fields(
        {name: getattr(output, name) for name in integrate_euler.BINDING.writes},
        {name: np.stack([getattr(source, name) for source in expected])
         for name in integrate_euler.BINDING.writes}, "integrate_euler", dtype=dtype,
    )


@pytest.mark.parametrize("dtype", [np.float64, np.float32])
def test_environment_permutation_and_cache(dtype):
    model, data, output = _check(testing.model("pendula"), 129, dtype)
    assert integrate_euler.BINDING is BINDING
    tables = integration_tables(model)
    assert integration_tables(model) is tables
    for group in tables[0]:
        assert all(array.dtype == np.int32 and not array.flags.writeable for array in group)
    order = np.random.default_rng(937).permutation(data.nenv)
    shuffled = data.replace(**{field.name: getattr(data, field.name)[order]
                              for field in fields(data) if field.name not in ("nenv", "dtype")})
    actual = integrate_euler.run(model, shuffled)
    for name in integrate_euler.BINDING.writes:
        np.testing.assert_array_equal(getattr(actual, name), getattr(output, name)[order])


@pytest.mark.parametrize("dtype", [np.float64, np.float32])
def test_empty_model_and_batch(dtype):
    mjm = mujoco.MjModel.from_xml_string("<mujoco/>")
    model = loader.put_model(mjm).cast(dtype)
    for nenv in (0, 7):
        data = loader.make_data(model, nenv, dtype=dtype)
        output = integrate_euler.run(model, data)
        np.testing.assert_array_equal(output.time, data.time + dtype(model.opt.timestep))
        assert output.qpos.shape == (nenv, 0)


@pytest.mark.parametrize("dtype", [np.float64, np.float32])
@pytest.mark.parametrize("name", ["pendula", "humanoid", "actuator/general_dyntype.xml"])
def test_empty_batch(name, dtype):
    model = loader.put_model(testing.model(name)).cast(dtype)
    data = loader.make_data(model, 0, dtype=dtype)
    output = integrate_euler.run(model, data)
    for name in integrate_euler.BINDING.writes:
        assert getattr(output, name).shape == getattr(data, name).shape
        assert getattr(output, name).dtype == dtype


@pytest.mark.parametrize("feature", ["sleep", "polynomial", "dcmotor"])
def test_unsupported_features(feature):
    model = loader.put_model(testing.model("actuator/general_dyntype.xml"))
    if feature == "sleep":
        model = replace(model, opt=replace(model.opt, enableflags=EnableBit.SLEEP))
        match = "SLEEP"
    else:
        arrays = dict(model.arrays)
        name = "dof_dampingpoly" if feature == "polynomial" else "actuator_dyntype"
        arrays[name] = arrays[name].copy()
        arrays[name].flat[0] = 1 if feature == "polynomial" else 5
        if feature == "dcmotor":
            arrays[name].flat[1] = 5
        model = replace(model, arrays=arrays)
        match = "polynomial" if feature == "polynomial" else "DCMOTOR"
    with pytest.raises(NotImplementedError, match=match):
        integration_tables(model)
