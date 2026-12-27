"""Independent MuJoCo C checks for velocity-stage frame sensors.

Then the kernel in the NKI simulator and as a trn2 compiled program against the reference, and a replay of
velocity sensors at a common slide/hinge origin from a frozen packet.
"""

from dataclasses import fields, replace
from pathlib import Path

import mujoco
import numpy as np
import pytest

import neuron_sim
from neuron_sim.runtime import launcher, loader
from neuron_sim.sensors.core.sensor.static import table
from neuron_sim.sensors.core.sensor_vel_frame import reference as sensor_vel_frame
from neuron_sim.sensors.core.sensor_vel_frame import reference as numpy_ref
from neuron_sim.sensors.core.sensor_vel_frame.static import BINDING, plan
from neuron_sim.types import DisableBit, EnableBit, ObjType, SensorType
from tests.support import compiled
from tests.support import fixtures as testing


def _model():
    objects = (("body", "a"), ("xbody", "a"), ("geom", "ga"),
               ("site", "sa"), ("camera", "ca"), ("body", "world"),
               ("site", "fixed"), ("body", "weld"), ("site", "sb"),
               ("site", "sc"), ("site", "mocap_site"))
    sensors = ['<velocimeter site="sa"/>', '<gyro site="sa"/>',
               '<clock/>', '<velocimeter site="sb" cutoff="0.17"/>',
               '<gyro site="sb" cutoff="0.23"/>', '<jointvel joint="hinge"/>']
    for tag in ("framelinvel", "frameangvel"):
        for objtype, objname in objects:
            sensors.append(f'<{tag} objtype="{objtype}" objname="{objname}"/>')
            for reftype, refname in objects:
                sensors.append(f'<{tag} objtype="{objtype}" objname="{objname}" '
                               f'reftype="{reftype}" refname="{refname}"/>')
    return mujoco.MjModel.from_xml_string(f"""
      <mujoco><option gravity="0 0 0"/><worldbody>
        <site name="fixed" pos="1 2 3" euler="20 30 40"/>
        <body name="a" pos="1 -2 0.5" euler="10 20 30">
          <freejoint/><inertial pos="0.2 -0.1 0.3" euler="30 40 50"
            mass="2" diaginertia="0.3 0.4 0.5"/>
          <geom name="ga" size="0.2" pos="0.4 0.3 -0.2" euler="10 30 70"/>
          <site name="sa" pos="0.5 -0.2 0.3" euler="20 -30 60"/>
          <camera name="ca" pos="-0.1 0.3 0.4" euler="30 60 10"/>
          <body name="weld" pos="0.3 0.2 0.1"><geom size="0.1"/></body>
          <body pos="0.2 0.4 0.1"><joint name="hinge" axis="1 2 3"/>
            <geom size="0.1"/><site name="sb" pos="-0.2 0.3 0.1" euler="30 50 70"/>
          </body>
        </body>
        <body name="b" pos="-1 0.4 2" euler="70 20 40"><freejoint/>
          <geom size="0.15"/><site name="sc" pos="0.3 0.2 -0.1" euler="40 10 70"/>
        </body>
        <body mocap="true" pos="0.4 -0.7 2" euler="20 70 50">
          <site name="mocap_site" pos="0.2 0.3 0.5"/>
        </body>
      </worldbody><sensor>{''.join(sensors)}</sensor></mujoco>
    """)


def _check(mjm, sources, dtype, poison_static=False):
    sources = testing.staged(mjm, sources, "mj_forward")
    if poison_static:
        static = mjm.body_dofnum[mjm.body_weldid] == 0
        for source in sources:
            source.cvel[static] = np.arange(1, 7)
    sources = testing.staged(mjm, sources, "mj_sensorVel")
    model = loader.put_model(mjm).cast(dtype)
    data = loader.put_data(mjm, sources, model, dtype=dtype)
    layout = table(model, sensor_vel_frame.BINDING.sensor_types, 2)
    data.sensordata[:] = -13
    snapshot = {}
    for field in fields(data):
        value = getattr(data, field.name)
        if isinstance(value, np.ndarray):
            snapshot[field.name] = value.copy()
            value.flags.writeable = False
    result = launcher.run_segment(model, data, "sensor_vel_frame", device="reference")
    expected = (np.stack([source.sensordata for source in sources]) if sources
                else np.empty((0, mjm.nsensordata)))
    testing.assert_fields({"sensordata": result.sensordata[:, layout.address]},
                          {"sensordata": expected[:, layout.address]},
                          "sensor_vel_frame", dtype=dtype)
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
def test_all_frames_and_rotating_references(dtype, nenv):
    mjm = _model()
    sources = testing.states(mjm, nenv, seed=314)
    rng = np.random.default_rng(817)
    for source in sources:
        mujoco.mj_integratePos(mjm, source.qpos, rng.normal(size=mjm.nv), 0.7)
    _check(mjm, sources, dtype)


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
def test_zero_and_static_body_velocity(dtype):
    mjm = _model()
    source = mujoco.MjData(mjm)
    _check(mjm, [source], dtype, poison_static=True)


@pytest.mark.parametrize("dtype", [np.float64, np.float32])
@pytest.mark.parametrize("sensors", ["", '<clock/>'])
def test_reference_empty_family(dtype, sensors):
    mjm = mujoco.MjModel.from_xml_string(f"<mujoco><sensor>{sensors}</sensor></mujoco>")
    _check(mjm, testing.states(mjm, 7), dtype)


def test_disabled_and_sleep():
    model = loader.put_model(_model())
    data = loader.make_data(model, 7)
    sleeping = replace(model, opt=replace(model.opt, enableflags=EnableBit.SLEEP))
    with pytest.raises(NotImplementedError, match="SLEEP"):
        sensor_vel_frame.run(sleeping, data)
    disabled = replace(sleeping, opt=replace(sleeping.opt, disableflags=DisableBit.SENSOR))
    assert sensor_vel_frame.run(disabled, data) is data


@pytest.mark.parametrize("field", ["sensor_history", "sensor_delay", "sensor_interval"])
def test_history_options_rejected(field):
    model = loader.put_model(_model())
    arrays = dict(model.arrays)
    arrays[field] = arrays[field].copy()
    arrays[field].flat[0] = 1
    model = replace(model, arrays=arrays)
    with pytest.raises(NotImplementedError, match=field):
        sensor_vel_frame.run(model, loader.make_data(model, 1))


def test_unsupported_object_rejected():
    model = loader.put_model(_model())
    arrays = dict(model.arrays)
    arrays["sensor_objtype"] = arrays["sensor_objtype"].copy()
    index = np.flatnonzero(model.sensor_type == SensorType.FRAMELINVEL)[0]
    arrays["sensor_objtype"][index] = ObjType.JOINT
    model = replace(model, arrays=arrays)
    with pytest.raises(NotImplementedError, match="object type"):
        sensor_vel_frame.run(model, loader.make_data(model, 1))


def test_binding_and_cached_readonly_plan():
    model = loader.put_model(_model())
    assert sensor_vel_frame.BINDING.segment == "sensor_vel_frame"
    assert sensor_vel_frame.BINDING.writes == ("sensordata",)
    for kind in sensor_vel_frame.BINDING.sensor_types:
        layout = table(model, (kind,), 2)
        groups, indices, refs = plan(model, layout)
        assert plan(model, layout) is plan(model, layout)
        assert not indices.flags.writeable
        for group in (*groups, *refs):
            for array in group[:5]:
                assert not array.flags.writeable


SEGMENT = BINDING.segment
MODELS = ('sensor', 'quadruped')
STAGES = ('mj_fwdPosition', 'mj_comVel')


@pytest.fixture
def velocity_stage(monkeypatch):
    from tests.support import kernel_contract_checks as _testing

    monkeypatch.setitem(_testing.STAGES, SEGMENT, STAGES)


@pytest.mark.simulator
@pytest.mark.usefixtures('velocity_stage')
def test_binding():
    from neuron_sim.sensors.core.sensor_vel_frame import kernel as kernel_module

    assert kernel_module.BINDING is BINDING is numpy_ref.BINDING


@pytest.mark.simulator
@pytest.mark.usefixtures('velocity_stage')
@pytest.mark.parametrize('name', MODELS)
@pytest.mark.parametrize(('size', 'group'), [(1, 1), (7, 4), (129, 1)])
def test_against_reference(name, size, group):
    from tests.support import kernel_contract_checks as _testing

    _testing.check_against_reference(SEGMENT, name, size, group, 807)


@pytest.mark.simulator
@pytest.mark.usefixtures('velocity_stage')
@pytest.mark.parametrize('name', MODELS)
def test_padding(name, monkeypatch):
    from tests.support import kernel_contract_checks as _testing

    load = testing.model

    def small_raster(name):
        model = load(name)
        model.cam_resolution[:] = [8, 8]
        return model

    monkeypatch.setattr(testing, 'model', small_raster)
    _testing.check_padding(SEGMENT, name)


@pytest.mark.simulator
@pytest.mark.usefixtures('velocity_stage')
@pytest.mark.parametrize('name', MODELS)
@pytest.mark.parametrize('group', [1, 4])
def test_capacity(name, group):
    from tests.support import kernel_contract_checks as _testing

    _testing.check_capacity(SEGMENT, name, group)


@pytest.mark.compiled
@pytest.mark.usefixtures('velocity_stage')
@pytest.mark.parametrize('name', MODELS)
def test_compiles(name):
    from tests.support import kernel_contract_checks as _testing

    _testing.check_compiles(SEGMENT, name)


@pytest.mark.simulator
@pytest.mark.compiled
@pytest.mark.usefixtures('velocity_stage')
@pytest.mark.parametrize('name', MODELS)
def test_compiled_output(name, tmp_path):
    from neuron_sim.sensors.core.sensor_vel_frame import kernel as kernel_module
    from tests.support import kernel_contract_checks as _testing

    compiler = compiled.fresh()
    model, data = _testing.fixture(SEGMENT, name, 7, 117)
    kernel = kernel_module.build(model)
    expected = numpy_ref.run(model, data).sensordata
    neff, output = compiler.compile_trn2(kernel.function, *next(kernel.batches(data)),
                                         artifacts_dir=str(tmp_path), simulate_compiled=True)
    assert Path(neff).stat().st_size > 0
    actual = output[:data.nenv, 0, :, 0]
    _testing.assert_kernel_fields(SEGMENT, name, {'sensordata': actual}, {'sensordata': expected})
    kernel.simulate(data)


@pytest.mark.simulator
@pytest.mark.usefixtures('velocity_stage')
def test_rotating_reference():
    from neuron_sim.sensors.core.sensor_vel_frame import kernel as kernel_module
    from tests.support import kernel_contract_checks as _testing

    mjm = mujoco.MjModel.from_xml_string('''<mujoco><worldbody>
      <body name="ref"><freejoint/><geom size=".2"/><site name="axes" pos="1 .5 .1" euler="23 -8 57"/></body>
      <body pos="2 1 -1"><freejoint/><geom size=".3" name="tip" pos="-.2 .4 1"/></body></worldbody>
      <sensor><framelinvel objtype="geom" objname="tip" reftype="site" refname="axes"/>
      <clock/><frameangvel objtype="geom" objname="tip" reftype="site" refname="axes" cutoff=".2"/>
      <framelinvel objtype="geom" objname="tip"/></sensor></mujoco>''')
    model = loader.put_model(mjm)
    data = loader.put_data(mjm, testing.staged(mjm, testing.states(mjm, 7, 22), *STAGES), model, np.float32)
    data.sensordata.fill(42)
    expected = numpy_ref.run(model, data).sensordata
    with _testing.simulator_only():
        actual = kernel_module.build(model).simulate(data).sensordata
    _testing.assert_kernel_fields(SEGMENT, '*', {'sensordata': actual}, {'sensordata': expected})
    np.testing.assert_array_equal(actual[:, 3], 42)
    np.testing.assert_array_equal(data.sensordata, 42)


@pytest.mark.simulator
@pytest.mark.usefixtures('velocity_stage')
@pytest.mark.parametrize('sensors', ['', '<clock/>'])
def test_kernel_empty_family(sensors):
    from neuron_sim.runtime import conv as _conv
    from neuron_sim.sensors.core.sensor_vel_frame import kernel as kernel_module
    from tests.support import kernel_contract_checks as _testing

    mjm = mujoco.MjModel.from_xml_string(f'<mujoco><sensor>{sensors}</sensor></mujoco>')
    model = loader.put_model(mjm)
    cx = _conv.Context(1)
    kernel_module.emit(cx, model)
    assert not cx.ops and cx.peak == 0
    data = loader.make_data(model, 1, np.float32)
    data.sensordata.fill(19)
    # No sensors (nsensordata = 0): sensordata is empty, so nothing launches (Kernel.idle).
    with _testing.simulator_only(launch=bool(model.nsensordata)):
        actual = kernel_module.build(model).simulate(data)
    assert actual.sensordata.shape == data.sensordata.shape
    np.testing.assert_array_equal(actual.sensordata, data.sensordata)


XML = """<mujoco><worldbody><body>
  <joint type="slide" axis="1 0 0"/><joint type="hinge" axis="0 0 1"/>
  <geom size=".1" pos=".25 0 0"/><site name="origin" euler="0 0 90"/>
</body></worldbody><sensor>
  <velocimeter name="linear" site="origin"/><clock/>
  <gyro name="angular" site="origin"/>
  <framelinvel name="world_linear" objtype="site" objname="origin"/>
  <frameangvel name="world_angular" objtype="site" objname="origin"/>
</sensor></mujoco>"""


def check(actual, expected):
    testing.assert_fields(actual, expected, BINDING.segment, "slide_hinge", np.float32)


def slots(mjm, name):
    sensor = mjm.sensor(name).id
    start = mjm.sensor_adr[sensor]
    return slice(start, start + mjm.sensor_dim[sensor])


@pytest.fixture(scope="module")
def packet(tmp_path_factory):
    mjm = mujoco.MjModel.from_xml_string(XML)
    model = loader.put_model(mjm).cast(np.float32)
    states = []
    for slide, hinge in [(0, 0), (2, 0), (0, -3)]:
        state = mujoco.MjData(mjm)
        state.qvel[:] = (slide, hinge)
        mujoco.mj_fwdPosition(mjm, state)
        mujoco.mj_comVel(mjm, state)
        state.sensordata[:] = 10 + len(states)
        states.append(state)
    data = loader.put_data(mjm, states, model, np.float32)
    output = numpy_ref.run(model, data)
    expected = {name: getattr(output, name) for name in BINDING.writes}
    for state in states:
        mujoco.mj_sensorVel(mjm, state)
    check(expected, {name: np.stack([getattr(state, name) for state in states]) for name in BINDING.writes})
    for prefix in ("", "world_"):
        for name, moving, still in [("linear", 1, 2), ("angular", 2, 1)]:
            readings = output.sensordata[:, slots(mjm, prefix + name)]
            np.testing.assert_array_equal(readings[0], 0)
            np.testing.assert_array_equal(readings[still], readings[0])
            assert not np.array_equal(readings[moving], readings[0])

    path = tmp_path_factory.mktemp("velocity") / "slide_hinge.npz"
    mjb = np.empty(mujoco.mj_sizeModel(mjm), np.uint8)
    mujoco.mj_saveModel(mjm, buffer=mjb)
    np.savez(path, mjb=mjb, **{name: getattr(data, name) for name in BINDING.reads},
             **{f"expected_{name}": value for name, value in expected.items()})
    return path


def restore(path, nenv):
    with np.load(path, allow_pickle=False) as archive:
        mjm = mujoco.MjModel.from_binary_path("model.mjb", assets={"model.mjb": archive["mjb"].tobytes()})
        model = loader.put_model(mjm).cast(np.float32)
        order = np.arange(nenv) % 3
        inputs = {name: archive[name][order] for name in BINDING.reads}
        expected = {name: archive[f"expected_{name}"][order] for name in BINDING.writes}
    assert all(value.dtype == np.float32 for value in (*inputs.values(), *expected.values()))
    return mjm, model, loader.make_data(model, nenv, np.float32).replace(**inputs), expected


@pytest.mark.simulator
@pytest.mark.parametrize("nenv", [1, 7, 129])
def test_nki_replay(packet, nenv):
    from neuron_sim.sensors.core.sensor_vel_frame import kernel as sensor_vel_frame
    from tests.support import kernel_contract_checks as _testing

    _, model, data, expected = restore(packet, nenv)
    with _testing.simulator_only():
        output = sensor_vel_frame.build(model).simulate(data)
    check({name: getattr(output, name) for name in BINDING.writes}, expected)


@pytest.mark.compiled
def test_compiled_replay(packet, tmp_path):
    from neuron_sim.sensors.core.sensor_vel_frame import kernel as sensor_vel_frame

    _, model, data, expected = restore(packet, 129)
    kernel = sensor_vel_frame.build(model)
    compiler = compiled.fresh()
    chunks = []
    for batch, args in enumerate(kernel.batches(data)):
        neff, tile = compiler.compile_trn2(kernel.function, *args, artifacts_dir=str(tmp_path / f"batch{batch}"),
                                           simulate_compiled=True)
        assert Path(neff).stat().st_size > 0
        chunks.append(tile[:, 0, :, 0])
    check({"sensordata": np.concatenate(chunks)[:data.nenv]}, expected)


@pytest.mark.parametrize("prefix", ["", "world_"])
def test_reject_swapped_slots(packet, prefix):
    mjm, _, _, expected = restore(packet, 3)
    wrong = expected["sensordata"].copy()
    linear, angular = (slots(mjm, prefix + kind) for kind in ("linear", "angular"))
    wrong[:, linear], wrong[:, angular] = wrong[:, angular].copy(), wrong[:, linear].copy()
    with pytest.raises(AssertionError, match="^sensordata: "):
        check({"sensordata": wrong}, expected)
