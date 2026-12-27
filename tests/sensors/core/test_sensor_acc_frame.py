# Copyright 2023 DeepMind Technologies Limited
# Adapted from https://github.com/google-deepmind/mujoco; upstream terms apply to the original portions.
# Upstream files: mjx/mujoco/mjx/_src/sensor_test.py (MuJoCo 4.1.0).
# Changes: JAX -> NumPy, explicit environment axis, static loops.
"""Independent MuJoCo C checks for acceleration-stage frame sensors.

Then the kernel in the NKI simulator and as a trn2 compiled program against the reference.
"""

from dataclasses import fields, replace
from pathlib import Path

import mujoco
import numpy as np
import pytest

import neuron_sim
from neuron_sim.runtime import launcher, loader
from neuron_sim.sensors.core.sensor.static import table
from neuron_sim.sensors.core.sensor_acc_frame import reference as sensor_acc_frame
from neuron_sim.sensors.core.sensor_acc_frame import reference as numpy_ref
from neuron_sim.sensors.core.sensor_acc_frame import static as contract
from neuron_sim.sensors.core.sensor_acc_frame.static import BINDING, plan
from neuron_sim.types import DisableBit, EnableBit, ObjType, SensorType, make_data_class
from tests.support import compiled as compiled_support
from tests.support import fixtures as testing


def _model():
    objects = (("body", "a"), ("xbody", "a"), ("geom", "ga"),
               ("site", "sa"), ("camera", "ca"), ("body", "world"),
               ("site", "fixed"), ("body", "weld"), ("site", "sb"),
               ("site", "mocap_site"))
    sensors = ['<clock/>', '<jointpos joint="hinge"/>']
    for site in ("sa", "sb", "fixed", "mocap_site"):
        for tag in ("accelerometer", "force", "torque"):
            sensors.extend((f'<{tag} site="{site}"/>',
                            f'<{tag} site="{site}" cutoff="0.37"/>'))
    for tag in ("framelinacc", "frameangacc"):
        for objtype, objname in objects:
            sensors.extend((f'<{tag} objtype="{objtype}" objname="{objname}"/>',
                            f'<{tag} objtype="{objtype}" objname="{objname}" cutoff="0.53"/>'))
    return mujoco.MjModel.from_xml_string(f"""
      <mujoco><worldbody>
        <site name="fixed" pos="1 2 3" euler="20 30 40"/>
        <body name="a" pos="1 -2 2" euler="10 20 30"><freejoint/>
          <inertial pos="0.2 -0.1 0.3" euler="30 40 50"
            mass="2" diaginertia="0.3 0.4 0.5"/>
          <geom name="ga" size="0.2" pos="0.4 0.3 -0.2" euler="10 30 70"/>
          <site name="sa" pos="0.5 -0.2 0.3" euler="20 -30 60"/>
          <camera name="ca" pos="-0.1 0.3 0.4" euler="30 60 10"/>
          <body name="weld" pos="0.3 0.2 0.1"><geom size="0.1"/></body>
          <body pos="0.2 0.4 0.1">
            <joint name="hinge" axis="1 2 3" limited="true" range="-20 20"/>
            <geom size="0.1"/><site name="sb" pos="-0.2 0.3 0.1" euler="30 50 70"/>
          </body>
        </body>
        <body mocap="true" pos="0.4 -0.7 2" euler="20 70 50">
          <site name="mocap_site" pos="0.2 0.3 0.5"/>
        </body>
      </worldbody><sensor>{''.join(sensors)}</sensor></mujoco>
    """)


def _check(mjm, sources, dtype, inject=False):
    sources = testing.staged(mjm, sources, "mj_forward", "mj_rnePostConstraint")
    if inject:
        rng = np.random.default_rng(981)
        for source in sources:
            source.cacc[:] = rng.normal(size=source.cacc.shape)
            source.cfrc_int[:] = rng.normal(size=source.cfrc_int.shape)
            source.cvel[:] = rng.normal(size=source.cvel.shape)
            assert source.flg_rnepost
    sources = testing.staged(mjm, sources, "mj_sensorAcc")
    model = loader.put_model(mjm).cast(dtype)
    data = loader.put_data(mjm, sources, model, dtype=dtype)
    layout = table(model, BINDING.sensor_types, 3)
    data.sensordata[:] = -13
    snapshot = {}
    for field in fields(data):
        value = getattr(data, field.name)
        if isinstance(value, np.ndarray):
            snapshot[field.name] = value.copy()
            value.flags.writeable = False
    result = launcher.run_segment(model, data, "sensor_acc_frame", device="reference")
    expected = (np.stack([source.sensordata for source in sources]) if sources
                else np.empty((0, mjm.nsensordata)))
    testing.assert_fields({"sensordata": result.sensordata[:, layout.address]},
                          {"sensordata": expected[:, layout.address]},
                          "sensor_acc_frame", dtype=dtype)
    untouched = np.ones(mjm.nsensordata, dtype=bool)
    untouched[layout.address] = False
    np.testing.assert_array_equal(result.sensordata[:, untouched], data.sensordata[:, untouched])
    for name, value in snapshot.items():
        np.testing.assert_array_equal(getattr(data, name), value, err_msg=name)
        if name != "sensordata":
            assert getattr(result, name) is getattr(data, name)
    if len(layout.sensor_id):
        assert result is not data
        assert not np.shares_memory(result.sensordata, data.sensordata)
    return result


@pytest.mark.parametrize("dtype", [np.float64, np.float32])
@pytest.mark.parametrize("nenv", [0, 1, 7, 129])
def test_all_frames(dtype, nenv):
    mjm = _model()
    sources = testing.states(mjm, nenv, seed=314)
    rng = np.random.default_rng(817)
    for source in sources:
        mujoco.mj_integratePos(mjm, source.qpos, rng.normal(size=mjm.nv), 0.7)
    _check(mjm, sources, dtype)


@pytest.mark.parametrize("dtype", [np.float64, np.float32])
def test_precomputed_fields_and_dofless_correction(dtype):
    mjm = _model()
    _check(mjm, testing.states(mjm, 7, seed=92), dtype, inject=True)


@pytest.mark.parametrize("dtype", [np.float64, np.float32])
@pytest.mark.parametrize("filename", ["model.xml", "sensor.xml"])
@pytest.mark.parametrize("cone", [0, 1])
def test_mjx_sensor_port(dtype, filename, cone):
    root = neuron_sim.asset() / "sensor"
    mjm = mujoco.MjModel.from_xml_path(str(root / filename))
    mjm.opt.cone = cone
    sources = testing.states(mjm, 3, seed=314)
    for source in sources:
        source.qvel[:] *= 0.1
        source.xfrc_applied[:] *= 0.1
        mujoco.mj_step(mjm, source, 100)
    _check(mjm, sources, dtype)


@pytest.mark.parametrize("dtype", [np.float64, np.float32])
def test_frame_acc_cutoff(dtype):
    mjm = mujoco.MjModel.from_xml_string("""
      <mujoco><worldbody><body name="body0" pos="0 0 1">
        <joint type="hinge" axis="0 1 0" limited="true" range="-1 1"/>
        <geom size="0.1" pos="0.1 0 0"/><site name="site0" pos="0.2 0 0"/>
      </body></worldbody><sensor>
        <framelinacc objtype="site" objname="site0" cutoff="0.5"/>
        <framelinacc objtype="body" objname="body0" cutoff="2"/>
        <framelinacc objtype="site" objname="site0"/>
        <frameangacc objtype="site" objname="site0" cutoff="1"/>
        <frameangacc objtype="body" objname="body0"/>
      </sensor></mujoco>
    """)
    source = mujoco.MjData(mjm)
    source.qvel[:] = 3
    result = _check(mjm, [source], dtype)
    assert np.abs(result.sensordata[0, 6:9]).max() > 2
    assert np.abs(result.sensordata[0, :3]).max() == 0.5


@pytest.mark.parametrize("dtype", [np.float64, np.float32])
@pytest.mark.parametrize("limited", [False, True])
def test_zero_velocity_and_joint_limit(dtype, limited):
    mjm = _model()
    source = mujoco.MjData(mjm)
    if limited:
        source.qpos[-1] = mjm.jnt_range[-1, 1]
    _check(mjm, [source], dtype)


@pytest.mark.parametrize("dtype", [np.float64, np.float32])
@pytest.mark.parametrize("sensors", ["", "<clock/>"])
def test_reference_empty_family(dtype, sensors):
    mjm = mujoco.MjModel.from_xml_string(f"<mujoco><sensor>{sensors}</sensor></mujoco>")
    _check(mjm, testing.states(mjm, 7), dtype)


def test_disabled_and_sleep():
    model = loader.put_model(_model())
    data = loader.make_data(model, 7)
    sleeping = replace(model, opt=replace(model.opt, enableflags=EnableBit.SLEEP))
    with pytest.raises(NotImplementedError, match="SLEEP"):
        sensor_acc_frame.run(sleeping, data)
    disabled = replace(sleeping, opt=replace(sleeping.opt, disableflags=DisableBit.SENSOR))
    assert sensor_acc_frame.run(disabled, data) is data


@pytest.mark.parametrize("field", ["sensor_history", "sensor_delay", "sensor_interval"])
def test_history_options_rejected(field):
    model = loader.put_model(_model())
    arrays = dict(model.arrays)
    arrays[field] = arrays[field].copy()
    index = np.flatnonzero(model.sensor_type == SensorType.ACCELEROMETER)[0]
    arrays[field][index] = 1
    model = replace(model, arrays=arrays)
    with pytest.raises(NotImplementedError, match=field):
        sensor_acc_frame.run(model, loader.make_data(model, 1))


def test_unsupported_object_rejected():
    model = loader.put_model(_model())
    arrays = dict(model.arrays)
    arrays["sensor_objtype"] = arrays["sensor_objtype"].copy()
    index = np.flatnonzero(model.sensor_type == SensorType.FRAMELINACC)[0]
    arrays["sensor_objtype"][index] = ObjType.JOINT
    model = replace(model, arrays=arrays)
    with pytest.raises(NotImplementedError, match="object type"):
        sensor_acc_frame.run(model, loader.make_data(model, 1))


def test_binding_and_cached_readonly_plan():
    model = loader.put_model(_model())
    assert sensor_acc_frame.BINDING is BINDING
    assert BINDING.segment == "sensor_acc_frame"
    assert BINDING.writes == ("sensordata",)
    assert not BINDING.calls
    for kind in BINDING.sensor_types:
        layout = table(model, (kind,), 3)
        groups = plan(model, layout)
        assert plan(model, layout) is groups
        for group in groups:
            for array in group[:5]:
                assert not array.flags.writeable


SEGMENT = contract.BINDING.segment
MODELS = ('sensor', 'quadruped')


@pytest.fixture
def stages(monkeypatch):
    from tests.support import kernel_contract_checks as _testing

    monkeypatch.setitem(_testing.STAGES, SEGMENT, ('mj_forward', 'mj_rnePostConstraint'))


@pytest.mark.simulator
@pytest.mark.usefixtures('stages')
def test_binding():
    from neuron_sim.sensors.core.sensor_acc_frame import kernel as sensor_acc_frame

    assert sensor_acc_frame.BINDING is numpy_ref.BINDING is contract.BINDING


@pytest.mark.simulator
@pytest.mark.usefixtures('stages')
@pytest.mark.parametrize('name', MODELS)
@pytest.mark.parametrize('nenv,group', [(1, 1), (7, 4), (129, 1)])
def test_against_reference(name, nenv, group):
    from tests.support import kernel_contract_checks as _testing

    _testing.check_against_reference(SEGMENT, name, nenv, group, 41)


@pytest.mark.simulator
@pytest.mark.usefixtures('stages')
@pytest.mark.parametrize('name', MODELS)
def test_padding(name, monkeypatch):
    """Pad every bound field without materializing unrelated full-resolution images."""
    from tests.support import kernel_contract_checks as _testing

    fixture = _testing.fixture
    reads = contract.BINDING.reads
    bound_data = make_data_class(reads)

    def bound_fixture(*args):
        model, data = fixture(*args)
        return model, bound_data(data.nenv, data.dtype, *(getattr(data, key) for key in reads))

    monkeypatch.setattr(_testing, 'fixture', bound_fixture)
    _testing.check_padding(SEGMENT, name)


@pytest.mark.compiled
@pytest.mark.usefixtures('stages')
@pytest.mark.parametrize('name', MODELS)
def test_compiles(name):
    from tests.support import kernel_contract_checks as _testing

    assert _testing.check_compiles(SEGMENT, name) > 0


@pytest.mark.simulator
@pytest.mark.compiled
@pytest.mark.usefixtures('stages')
@pytest.mark.parametrize('name', MODELS)
@pytest.mark.parametrize('group', [1, 4])
def test_compiled_readings(name, group, tmp_path):
    from neuron_sim.sensors.core.sensor_acc_frame import kernel as sensor_acc_frame
    from tests.support import kernel_contract_checks as _testing

    _testing.check_capacity(SEGMENT, name, group)
    model, data = _testing.fixture(SEGMENT, name, 7, 23)
    data.sensordata[:] = np.arange(data.sensordata.size).reshape(data.sensordata.shape) + 1000
    initial = data.sensordata.copy()
    kernel = sensor_acc_frame.build(model, group)
    with _testing.simulator_only():
        simulated = kernel.simulate(data).sensordata
    compiler = compiled_support.fresh()
    neff, output = compiler.compile_trn2(kernel.function, *next(kernel.batches(data)),
                                         artifacts_dir=str(tmp_path), simulate_compiled=True)
    expected = numpy_ref.run(model, data).sensordata
    compiled = output.reshape(-1, model.nsensordata)[:data.nenv]
    untouched = np.ones(model.nsensordata, bool)
    untouched[table(model, contract.SENSOR_TYPES, 3).address] = False
    for values in (simulated, compiled):
        _testing.assert_kernel_fields(SEGMENT, name, {'sensordata': values}, {'sensordata': expected})
        np.testing.assert_array_equal(values[:, untouched], initial[:, untouched])
    np.testing.assert_array_equal(data.sensordata, initial)
    assert Path(neff).stat().st_size > 0


@pytest.mark.simulator
@pytest.mark.compiled
@pytest.mark.usefixtures('stages')
@pytest.mark.parametrize('xml', ['<mujoco/>', '<mujoco><sensor><clock/></sensor></mujoco>',
                                  '<mujoco><option><flag sensor="disable"/></option><worldbody><site name="s"/>'
                                  '</worldbody><sensor><accelerometer site="s"/></sensor></mujoco>'])
def test_kernel_empty_family(xml):
    from neuron_sim.runtime import conv as _conv
    from neuron_sim.sensors.core.sensor_acc_frame import kernel as sensor_acc_frame
    from tests.support import kernel_contract_checks as _testing

    model = loader.put_model(mujoco.MjModel.from_xml_string(xml))
    data = loader.make_data(model, 7, np.float32)
    data.sensordata.fill(123)
    kernel = sensor_acc_frame.build(model)
    cx = _conv.Context(1)
    sensor_acc_frame.emit(cx, model, {})
    assert not cx.ops and kernel.sbuf_peak == 0
    assert kernel.instructions['DMA'] == sum(kernel.instructions.values()) == 1
    # No sensors (nsensordata = 0): sensordata is empty, so nothing launches (Kernel.idle).
    with _testing.simulator_only(launch=bool(model.nsensordata)):
        result = kernel.simulate(data)
    assert result.sensordata.shape == data.sensordata.shape
    np.testing.assert_array_equal(result.sensordata, data.sensordata)
    assert Path(kernel.compile()['neff']).stat().st_size > 0


@pytest.mark.simulator
@pytest.mark.usefixtures('stages')
def test_shifted_site_wrench():
    from neuron_sim.sensors.core.sensor_acc_frame import kernel as sensor_acc_frame
    from tests.support import kernel_contract_checks as _testing

    xml = '''<mujoco><worldbody><site name="tip"/></worldbody><sensor>
             <force site="tip"/><clock/><torque site="tip"/></sensor></mujoco>'''
    model = loader.put_model(mujoco.MjModel.from_xml_string(xml))
    data = loader.make_data(model, 1, np.float32)
    data.cfrc_int[0, 0] = (5, 4, 10, 0, 3, 0)
    data.site_xpos[0, 0] = (2, 0, 0)
    data.site_xmat[0, 0] = np.array(((0, -1, 0), (1, 0, 0), (0, 0, 1))).reshape(data.site_xmat.shape[2:])
    data.sensordata.fill(-91)
    with _testing.simulator_only():
        result = sensor_acc_frame.build(model).simulate(data)
    np.testing.assert_array_equal(result.sensordata, [[3, 0, 0, -91, 4, -5, 4]])


@pytest.mark.simulator
@pytest.mark.usefixtures('stages')
def test_mixed_frame_order():
    from neuron_sim.sensors.core.sensor_acc_frame import kernel as sensor_acc_frame
    from tests.support import kernel_contract_checks as _testing

    objects = (('site', 'tip'), ('body', 'link'), ('geom', 'g'), ('camera', 'eye'),
               ('body', 'world'), ('xbody', 'link'), ('site', 'tip'))
    sensors = ''.join(f'<{kind} objtype="{objtype}" objname="{name}"/>' for objtype, name in objects
                      for kind in ('frameangacc', 'framelinacc'))
    xml = f'''<mujoco><worldbody><body name="link"><freejoint/><geom name="g" pos=".3 0 .2" size=".2"/>
              <camera name="eye" pos="0 -.2 .8" resolution="3 4"/><site name="tip" pos=".1 .4 .5"/>
              </body></worldbody><sensor>{sensors}</sensor></mujoco>'''
    mjm = mujoco.MjModel.from_xml_string(xml)
    model = loader.put_model(mjm)
    states = testing.staged(mjm, testing.states(mjm, 7, 66), 'mj_forward', 'mj_rnePostConstraint', 'mj_sensorAcc')
    data = loader.put_data(mjm, states, model, np.float32)
    expected = data.sensordata.copy()
    data.sensordata.fill(-123)
    with _testing.simulator_only():
        got = sensor_acc_frame.build(model).simulate(data).sensordata
    _testing.assert_kernel_fields(SEGMENT, '*', {'sensordata': got}, {'sensordata': expected})


@pytest.mark.simulator
@pytest.mark.usefixtures('stages')
def test_fused_cutoff():
    from neuron_sim.runtime import conv as _conv
    from neuron_sim.sensors.core.sensor_acc_frame import kernel as sensor_acc_frame
    from tests.support import kernel_contract_checks as _testing

    mjm = testing.model('sensor')
    mjm.sensor_cutoff[np.isin(mjm.sensor_type, contract.SENSOR_TYPES)] = .03125
    model = loader.put_model(mjm)
    states = testing.staged(mjm, testing.states(mjm, 7, 33), 'mj_forward', 'mj_rnePostConstraint')
    data = loader.put_data(mjm, states, model, np.float32)
    data.sensordata.fill(-123)
    kernel = sensor_acc_frame.build(model)
    cx = _conv.Context(1)
    for name, shape in zip(kernel.input_names, kernel.shapes, strict=True):
        cx.fields[name] = cx.temp(*shape[2:])
    resident = cx.live
    sensor_acc_frame.emit(cx, model, {})
    assert cx.live == resident and cx.instructions['DMA'] == 0
    with _testing.simulator_only():
        got = kernel.simulate(data).sensordata
    expected = numpy_ref.run(model, data).sensordata
    addr = table(model, contract.SENSOR_TYPES, 3).address
    assert np.any(abs(expected[:, addr]) == .03125)
    _testing.assert_kernel_fields(SEGMENT, 'sensor', {'sensordata': got}, {'sensordata': expected})
