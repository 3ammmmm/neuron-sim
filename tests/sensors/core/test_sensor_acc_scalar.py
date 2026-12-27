# Copyright 2023 DeepMind Technologies Limited
# Adapted from https://github.com/google-deepmind/mujoco; upstream terms apply to the original portions.
# Upstream files: mjx/mujoco/mjx/_src/sensor_test.py (MuJoCo 4.1.0).
# Changes: independent C references, batched family-only checks.
"""Force sensor handlers checked against independent MuJoCo C stages.

Then the kernel in the NKI simulator and as a trn2 compiled program against the reference.
"""

from dataclasses import fields, replace
from pathlib import Path

import mujoco
import numpy as np
import pytest

import neuron_sim
from neuron_sim.runtime import loader
from neuron_sim.sensors.core.sensor_acc_scalar import reference as sensor_acc_scalar
from neuron_sim.sensors.core.sensor_acc_scalar import reference as numpy_ref
from neuron_sim.sensors.core.sensor_acc_scalar.static import BINDING, indices
from neuron_sim.types import DisableBit, SensorType, make_data_class
from tests.support import compiled
from tests.support import fixtures as testing


XML = """
<mujoco>
  <compiler angle="radian"/>
  <worldbody>
    <body name="root" pos="0 0 1">
      <freejoint/>
      <geom size=".1"/>
      <body>
        <joint name="ball" type="ball"/>
        <geom size=".1"/>
        <body pos="0 0 .3">
          <joint name="hinge" range="-.7 .9" actuatorfrcrange="-2 2"/>
          <geom size=".1"/>
        </body>
      </body>
    </body>
    <body pos="1 0 0">
      <joint name="slide" type="slide" range="-.4 .6"/>
      <geom size=".1"/>
    </body>
  </worldbody>
  <tendon>
    <fixed name="first"><joint joint="hinge" coef="-2"/></fixed>
    <fixed name="second"><joint joint="slide" coef="3"/></fixed>
    <fixed name="empty"><joint joint="slide" coef="-4"/></fixed>
  </tendon>
  <actuator>
    <orientation name="orientation" joint="ball" input="quat"/>
    <motor name="motor" joint="hinge" gear="-2"/>
    <motor name="firstmotor" tendon="first" gear="3"/>
    <motor name="secondmotor" tendon="second" gear="-4"/>
    <motor name="sharedmotor" tendon="first" gear="-5"/>
  </actuator>
  <sensor>
    <jointpos joint="slide"/>
    <actuatorfrc actuator="motor" cutoff=".25"/>
    <jointactuatorfrc joint="hinge"/>
    <tendonactuatorfrc tendon="first"/>
    <actuatorfrc actuator="orientation" cutoff=".5"/>
    <tendonactuatorfrc tendon="empty"/>
    <jointvel joint="slide"/>
    <actuatorfrc actuator="firstmotor"/>
    <tendonactuatorfrc tendon="second" cutoff=".75"/>
    <jointactuatorfrc joint="slide" cutoff=".3"/>
    <tendonactuatorfrc tendon="first" cutoff=".4"/>
    <actuatorfrc actuator="sharedmotor"/>
  </sensor>
</mujoco>
"""


def prepare(mjm, sources, dtype):
    if np.any(mjm.actuator_trntype == mujoco.mjtTrn.mjTRN_SO3):
        with pytest.raises(NotImplementedError, match="SO3"):
            loader.put_model(mjm)
        model = loader._snapshot_model(mjm).cast(dtype)
    else:
        model = loader.put_model(mjm).cast(dtype)
    data = loader.put_data(mjm, sources, model, dtype=dtype)
    sentinel = np.arange(mjm.nsensordata, dtype=dtype)[None] + dtype(10)
    data = data.replace(sensordata=np.broadcast_to(sentinel, data.sensordata.shape).copy())
    expected = data.sensordata.copy()
    owned = np.zeros(mjm.nsensordata, dtype=bool)
    for sensor_id, kind in enumerate(mjm.sensor_type):
        if kind in BINDING.sensor_types:
            start = mjm.sensor_adr[sensor_id]
            owned[start:start + mjm.sensor_dim[sensor_id]] = True
    for env, source in enumerate(sources):
        mujoco.mj_sensorAcc(mjm, source)
        expected[env, owned] = source.sensordata[owned]
    return model, data, expected, owned


def check(model, data, expected, owned):
    before = {field.name: getattr(data, field.name).copy() for field in fields(data)
              if isinstance(getattr(data, field.name), np.ndarray)}
    result = sensor_acc_scalar.run(model, data)
    testing.assert_fields({"sensordata": result.sensordata}, {"sensordata": expected},
                          "sensor_acc_scalar", dtype=data.dtype)
    np.testing.assert_array_equal(result.sensordata[:, ~owned], before["sensordata"][:, ~owned])
    for name, original in before.items():
        np.testing.assert_array_equal(getattr(data, name), original, err_msg=name)
        if name != "sensordata":
            assert getattr(result, name) is getattr(data, name)
    return result


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("nenv", [0, 1, 7, 129])
def test_all_handlers_c(dtype, nenv):
    mjm = mujoco.MjModel.from_xml_string(XML)
    sources = testing.staged(mjm, testing.states(mjm, nenv, seed=906), "mj_forward")
    assert mjm.nout != mjm.nu
    assert set(mjm.sensor_type) >= set(BINDING.sensor_types)
    assert all(source.ncon == 0 for source in sources)
    model, data, expected, owned = prepare(mjm, sources, dtype)
    minimal_class = make_data_class(BINDING.reads)
    minimal = minimal_class(data.nenv, data.dtype, **{name: getattr(data, name) for name in BINDING.reads})
    check(model, minimal, expected, owned)


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("cone", [mujoco.mjtCone.mjCONE_PYRAMIDAL, mujoco.mjtCone.mjCONE_ELLIPTIC])
@pytest.mark.parametrize("filename", ["model.xml", "sensor.xml"])
def test_ported_sensor(dtype, cone, filename):
    path = neuron_sim.asset() / "sensor" / filename
    mjm = mujoco.MjModel.from_xml_path(str(path))
    mjm.opt.cone = cone
    sources = testing.states(mjm, 3, seed=314)
    for source in sources:
        mujoco.mj_step(mjm, source, 100)
        mujoco.mj_forward(mjm, source)
    check(*prepare(mjm, sources, dtype))


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_tendon_force_clamp_c(dtype):
    mjm = testing.model("actuator/tendon_force_clamp.xml")
    sources = testing.states(mjm, 7, seed=608)
    for env, source in enumerate(sources):
        source.ctrl[:] = (env - 3) * 20
        mujoco.mj_forward(mjm, source)
    assert np.count_nonzero(mjm.sensor_type == SensorType.TENDONACTFRC) == 4
    model, data, expected, owned = prepare(mjm, sources, dtype)
    assert np.all(owned)
    check(model, data, expected, owned)


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_zero_cutoff_and_joint_limits_c(dtype):
    mjm = mujoco.MjModel.from_xml_string(XML)
    sources = []
    for control in (0, -.25, .25, -3, 3):
        source = mujoco.MjData(mjm)
        source.qpos[mjm.jnt_qposadr[2]] = mjm.jnt_range[2, 0 if control < 0 else 1]
        mujoco.mj_forward(mjm, source)
        source.actuator_force[:] = control
        source.qfrc_actuator[:] = 2 * control
        sources.append(source)
    result = check(*prepare(mjm, sources, dtype))
    np.testing.assert_array_equal(result.sensordata[:, mjm.sensor_adr[1]],
                                  np.array([0, -.25, .25, -.25, .25], dtype=dtype))


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_disabled_and_no_family(dtype):
    mjm = mujoco.MjModel.from_xml_string(XML)
    sources = testing.staged(mjm, testing.states(mjm, 1), "mj_forward")
    model, data, _, _ = prepare(mjm, sources, dtype)
    disabled = replace(model, opt=replace(model.opt, disableflags=DisableBit.SENSOR))
    assert sensor_acc_scalar.run(disabled, data) is data
    for sensor_xml in ("", "<sensor><clock/></sensor>"):
        empty = mujoco.MjModel.from_xml_string(f"<mujoco>{sensor_xml}</mujoco>")
        empty_model = loader.put_model(empty).cast(dtype)
        empty_data = loader.make_data(empty_model, 7, dtype=dtype)
        assert sensor_acc_scalar.run(empty_model, empty_data) is empty_data


def test_static_indices_cached_readonly_and_unsupported():
    mjm = mujoco.MjModel.from_xml_string(XML)
    with pytest.raises(NotImplementedError, match="SO3"):
        loader.put_model(mjm)
    model = loader._snapshot_model(mjm)
    assert sensor_acc_scalar.BINDING is BINDING
    for kind in BINDING.sensor_types:
        first = indices(model, kind)
        assert indices(model, kind) is first
        for index in first:
            assert index.dtype == np.int32
            assert not index.flags.writeable
    with pytest.raises(NotImplementedError, match="sensor_acc_scalar sensor type"):
        indices(model, SensorType.JOINTLIMITFRC)


MODELS = ('sensor', 'actuator/tendon_force_clamp.xml')
Inputs = make_data_class(BINDING.reads)


def inputs(model, nenv, seed):
    random = np.random.default_rng(seed)
    return Inputs(nenv, np.float32, *(random.standard_normal((nenv, width), dtype=np.float32)
                                      for width in (model.nout, model.nv, model.nsensordata)))


def fixture(segment, name, nenv, seed):
    assert segment == BINDING.segment
    model = loader.put_model(testing.model(name))
    return model, inputs(model, nenv, seed)


@pytest.mark.simulator
def test_binding():
    from neuron_sim.sensors.core.sensor_acc_scalar import kernel

    assert kernel.BINDING is BINDING is numpy_ref.BINDING


@pytest.mark.simulator
@pytest.mark.parametrize('name', MODELS)
@pytest.mark.parametrize('nenv,group', [(1, 1), (7, 4), (129, 1)])
def test_against_reference(monkeypatch, name, nenv, group):
    from tests.support import kernel_contract_checks as _testing

    monkeypatch.setattr(_testing, 'fixture', fixture)
    _testing.check_against_reference(BINDING.segment, name, nenv, group, 42)


@pytest.mark.simulator
@pytest.mark.parametrize('name', MODELS)
def test_padding(monkeypatch, name):
    from tests.support import kernel_contract_checks as _testing

    monkeypatch.setattr(_testing, 'fixture', fixture)
    _testing.check_padding(BINDING.segment, name)


@pytest.mark.simulator
@pytest.mark.parametrize('name', MODELS)
@pytest.mark.parametrize('group', [1, 4])
def test_capacity(name, group):
    from tests.support import kernel_contract_checks as _testing

    assert _testing.check_capacity(BINDING.segment, name, group) > 0


@pytest.mark.compiled
@pytest.mark.parametrize('name', MODELS)
def test_compiles(name):
    from tests.support import kernel_contract_checks as _testing

    assert _testing.check_compiles(BINDING.segment, name) > 0


@pytest.mark.simulator
@pytest.mark.compiled
@pytest.mark.parametrize('name', MODELS)
@pytest.mark.parametrize('group', [1, 4])
def test_compiled_values(name, group, tmp_path):
    from neuron_sim.sensors.core.sensor_acc_scalar import kernel

    compiler = compiled.fresh()
    model, data = fixture(BINDING.segment, name, 7, 19)
    built = kernel.build(model, group)
    neff, output = compiler.compile_trn2(built.function, *next(built.batches(data)),
                                          simulate_compiled=True, artifacts_dir=str(tmp_path))
    assert Path(neff).stat().st_size > 0
    expected = numpy_ref.run(model, data).sensordata
    result = output.reshape(-1, model.nsensordata)[:data.nenv]
    np.testing.assert_array_equal(result, expected, strict=True)
    np.testing.assert_array_equal(built.simulate(data).sensordata, expected, strict=True)


@pytest.mark.simulator
@pytest.mark.parametrize('disabled', [False, True])
def test_tendon_sum_before_cutoff(disabled):
    from neuron_sim.sensors.core.sensor_acc_scalar import kernel
    from tests.support import kernel_contract_checks as _testing

    option = '<option><flag sensor="disable"/></option>' if disabled else ''
    xml = f'''<mujoco>{option}<worldbody><body><joint name="j"/><geom size=".1"/></body></worldbody>
    <tendon><fixed name="a"><joint joint="j" coef="1"/></fixed>
    <fixed name="b"><joint joint="j" coef="1"/></fixed></tendon>
    <actuator><motor tendon="a"/><motor tendon="a"/></actuator>
    <sensor><tendonactuatorfrc tendon="a" cutoff="2"/><jointpos joint="j"/>
    <tendonactuatorfrc tendon="b"/><tendonactuatorfrc tendon="a"/></sensor></mujoco>'''
    model = loader.put_model(mujoco.MjModel.from_xml_string(xml))
    data = inputs(model, 7, 92)
    data.actuator_force[:, 0] = np.arange(-3, 4) * 3
    data.actuator_force[:, 1] = -np.arange(-3, 4)
    original = data.sensordata.copy()
    expected = original.copy()
    if not disabled:
        total = 2 * np.arange(-3, 4)
        expected[:, 0] = np.clip(total, -2, 2)
        expected[:, 2] = 0
        expected[:, 3] = total
    built = kernel.build(model, 4)
    with _testing.simulator_only():
        result = built.simulate(data)
    np.testing.assert_array_equal(result.sensordata, expected, strict=True)
    np.testing.assert_array_equal(data.sensordata, original)
    if disabled:
        assert built.instructions['Vector'] == 0
        assert built.input_names == ('sensordata',)


@pytest.mark.simulator
@pytest.mark.compiled
def test_empty_family():
    from neuron_sim.runtime import conv as _conv
    from neuron_sim.sensors.core.sensor_acc_scalar import kernel
    from tests.support import kernel_contract_checks as _testing

    model = loader.put_model(mujoco.MjModel.from_xml_string('<mujoco/>'))
    data = inputs(model, 7, 19)
    built = kernel.build(model)
    context = _conv.Context(1)
    kernel.emit(context, model, {})
    assert not context.ops and not context.peak
    assert not built.input_names
    assert built.compile()['seconds'] > 0
    # No sensors (nsensordata = 0): sensordata is empty, so nothing launches (Kernel.idle).
    with _testing.simulator_only(launch=bool(model.nsensordata)):
        result = built.simulate(data)
    np.testing.assert_array_equal(result.sensordata, data.sensordata, strict=True)


@pytest.mark.simulator
def test_multi_output_addresses():
    from neuron_sim.sensors.core.sensor_acc_scalar import kernel
    from tests.support import kernel_contract_checks as _testing

    xml = '''<mujoco><worldbody><body><joint name="ball" type="ball"/><geom size=".1"/>
    <body><joint name="hinge"/><geom size=".1"/></body></body></worldbody>
    <actuator><orientation name="rot" joint="ball" input="quat"/><motor joint="hinge" name="motor"/></actuator>
    <sensor><actuatorfrc actuator="motor"/><jointpos joint="hinge"/>
    <actuatorfrc actuator="rot" cutoff="1"/></sensor></mujoco>'''
    model = loader._snapshot_model(mujoco.MjModel.from_xml_string(xml))
    data = inputs(model, 7, 391)
    expected = data.sensordata.copy()
    expected[:, 0] = data.actuator_force[:, 3]
    expected[:, 2:] = np.clip(data.actuator_force[:, :3], -1, 1)
    with _testing.simulator_only():
        result = kernel.build(model).simulate(data)
    np.testing.assert_array_equal(result.sensordata, expected, strict=True)
