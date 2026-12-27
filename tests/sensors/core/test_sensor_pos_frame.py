"""Position-frame sensors against independently evaluated MuJoCo C results.

Then the kernel in the NKI simulator and as a trn2 compiled program against the reference, and a replay of
frozen position and direction readings without rerunning kinematics.
"""

from dataclasses import fields, replace
from pathlib import Path
from time import perf_counter

import mujoco
import numpy as np
import pytest

import neuron_sim
from neuron_sim.runtime import launcher, loader
from neuron_sim.sensors.core.sensor_pos_frame import reference as sensor_pos_frame
from neuron_sim.sensors.core.sensor_pos_frame import reference as numpy_ref
from neuron_sim.sensors.core.sensor_pos_frame import static as contract
from neuron_sim.sensors.core.sensor_pos_frame.static import SENSOR_TYPES, groups
from neuron_sim.types import SensorType
from tests.support import compiled as compiled_support
from tests.support import fixtures as testing


OBJECTS = (("body", "body"), ("xbody", "body"), ("geom", "geom"),
           ("site", "site"), ("camera", "camera"))
FRAME_TYPES = ("framepos", "framexaxis", "frameyaxis", "framezaxis", "framequat")


def frame_xml():
    sensors = ['<jointpos joint="joint"/>', '<magnetometer site="site" cutoff=".17"/>']
    for kind in FRAME_TYPES:
        for objtype, objname in OBJECTS:
            for reference in ("", *(f'reftype="{ref}" refname="{name}"' for ref, name in (
                ("body", "reference"), ("xbody", "reference"), ("geom", "refgeom"),
                ("site", "refsite"), ("camera", "refcamera"), ("xbody", "world"),
            ))):
                sensors.append(f'<{kind} objtype="{objtype}" objname="{objname}" {reference}/>')
    sensors.extend(['<framepos objtype="site" objname="site" cutoff=".1"/>',
                    '<jointvel joint="joint"/>'])
    return """
    <mujoco>
      <compiler angle="radian"/>
      <option magnetic=".3 -.7 .2"/>
      <worldbody>
        <body name="body" pos=".2 -.3 1" euler=".2 .3 -.4">
          <joint name="joint" type="hinge" axis="1 2 3" range="-.7 .8"/>
          <inertial pos=".1 .2 -.1" euler=".4 -.3 .2" mass="1" diaginertia=".1 .2 .25"/>
          <geom name="geom" type="box" size=".1 .2 .3" pos=".2 -.1 .3" euler=".3 -.2 .6"/>
          <site name="site" pos="-.2 .4 .1" euler="-.3 .4 .2"/>
          <camera name="camera" mode="targetbody" target="reference" pos=".1 .3 .5"/>
        </body>
        <body name="reference" pos="2 3 4" euler="-.4 .5 .7">
          <freejoint/>
          <inertial pos="-.1 .3 .2" euler="-.3 .2 .1" mass="1" diaginertia=".1 .2 .25"/>
          <geom name="refgeom" size=".1" pos=".3 -.1 .2" euler="-.1 .2 .3"/>
          <site name="refsite" pos=".1 -.2 .3" euler=".4 .2 -.3"/>
          <camera name="refcamera" pos=".1 .2 .3" euler="-.2 .3 .4"/>
        </body>
      </worldbody>
      <sensor>""" + "".join(sensors) + "</sensor></mujoco>"


def reference_check(mjm, sources, dtype):
    model = loader.put_model(mjm).cast(dtype)
    data = loader.put_data(mjm, sources, model, dtype=dtype)
    rng = np.random.default_rng(39)
    sentinel = rng.normal(size=data.sensordata.shape).astype(dtype)
    data = data.replace(sensordata=sentinel.copy())
    snapshots = {name: getattr(data, name).copy() for name in sensor_pos_frame.BINDING.reads}
    result = launcher.run_segment(model, data, "sensor_pos_frame", device="reference")
    active = np.zeros(mjm.nsensordata, dtype=bool)
    for sensor_id in np.flatnonzero(np.isin(mjm.sensor_type, SENSOR_TYPES)):
        address, dim = mjm.sensor_adr[sensor_id], mjm.sensor_dim[sensor_id]
        active[address:address + dim] = True
    reference = np.stack([source.sensordata for source in sources]) if sources else np.empty(
        (0, mjm.nsensordata)
    )
    testing.assert_fields({"sensordata": result.sensordata[:, active]},
                          {"sensordata": reference[:, active]}, "sensor_pos_frame", dtype=dtype)
    np.testing.assert_array_equal(result.sensordata[:, ~active], sentinel[:, ~active])
    for name, before in snapshots.items():
        np.testing.assert_array_equal(getattr(data, name), before)
    for field in fields(data):
        if field.name not in ("sensordata", "nenv", "dtype"):
            assert getattr(result, field.name) is getattr(data, field.name)
    assert result.sensordata.dtype == dtype
    return model, data, result


@pytest.mark.parametrize("dtype", [np.float64, np.float32])
@pytest.mark.parametrize("nenv", [1, 7, 129])
def test_all_objects_and_references(dtype, nenv):
    mjm = mujoco.MjModel.from_xml_string(frame_xml())
    sources = testing.states(mjm, nenv, seed=14)
    for index, source in enumerate(sources):
        source.qpos[0] = (-.7, 0, .8)[index % 3]
        mujoco.mj_forward(mjm, source)
    reference_check(mjm, sources, dtype)


@pytest.mark.parametrize("dtype", [np.float64, np.float32])
@pytest.mark.parametrize("cone", [mujoco.mjtCone.mjCONE_PYRAMIDAL, mujoco.mjtCone.mjCONE_ELLIPTIC])
@pytest.mark.parametrize("filename", ["model.xml", "sensor.xml"])
def test_mjx_sensor_cases(dtype, cone, filename):
    path = neuron_sim.asset() / "sensor" / filename
    mjm = mujoco.MjModel.from_xml_path(str(path))
    mjm.opt.cone = cone
    rng = np.random.default_rng(314)
    sources = []
    for _ in range(2):
        source = mujoco.MjData(mjm)
        source.qvel[:] = .1 * rng.random(mjm.nv)
        source.xfrc_applied[:] = .1 * rng.random(source.xfrc_applied.shape)
        source.ctrl[:] = np.clip(.1 * rng.random(mjm.nu), *mjm.actuator_ctrlrange.T)
        mujoco.mj_step(mjm, source, 100)
        mujoco.mj_forward(mjm, source)
        sources.append(source)
    reference_check(mjm, sources, dtype)


@pytest.mark.parametrize("dtype", [np.float64, np.float32])
def test_camera_calibration_and_tiny_depth(dtype):
    mjm = mujoco.MjModel.from_xml_string("""
    <mujoco>
      <worldbody>
        <camera name="fovy" resolution="641 479" fovy="51"/>
        <camera name="calibrated" resolution="641 479" sensorsize=".036 .024"
                focal=".0151 .0173" principal=".003 -.004"/>
        <body mocap="true" name="target"><site name="target"/></body>
      </worldbody>
      <sensor><camprojection site="target" camera="fovy"/>
              <camprojection site="target" camera="calibrated"/></sensor>
    </mujoco>""")
    sources = []
    for depth in (0, 1e-20, -1e-20, 1e-15, -1e-15, 2, -2):
        source = mujoco.MjData(mjm)
        source.mocap_pos[0] = (0 if depth == 0 else .23, -.11, depth)
        mujoco.mj_forward(mjm, source)
        sources.append(source)
    model, _, _ = reference_check(mjm, sources, dtype)
    group = groups(model)[0]
    assert group is groups(model)[0]
    assert group.focal.dtype == dtype
    assert not group.focal.flags.writeable
    assert not group.center.flags.writeable


@pytest.mark.parametrize("dtype", [np.float64, np.float32])
def test_disabled_empty_and_zero_environments(dtype):
    mjm = mujoco.MjModel.from_xml_string(frame_xml())
    model = loader.put_model(mjm).cast(dtype)
    data = loader.make_data(model, 7, dtype=dtype)
    data.sensordata[:] = -17
    disabled = replace(model, opt=replace(model.opt, disableflags=mujoco.mjtDisableBit.mjDSBL_SENSOR))
    result = sensor_pos_frame.run(disabled, data)
    assert result is data
    np.testing.assert_array_equal(result.sensordata, np.full_like(data.sensordata, -17))
    reference_check(mjm, [], dtype)
    empty = mujoco.MjModel.from_xml_string('<mujoco><worldbody><site name="s"/></worldbody></mujoco>')
    sources = testing.staged(empty, testing.states(empty, 1), "mj_forward")
    reference_check(empty, sources, dtype)
    other = mujoco.MjModel.from_xml_string(
        '<mujoco><worldbody/><sensor><clock/></sensor></mujoco>'
    )
    other_model = loader.put_model(other).cast(dtype)
    other_data = loader.make_data(other_model, 1, dtype=dtype)
    other_data.sensordata[:] = 29
    assert sensor_pos_frame.run(other_model, other_data) is other_data


def test_cache_binding_and_unsupported_frame():
    mjm = mujoco.MjModel.from_xml_string(frame_xml())
    model = loader.put_model(mjm)
    cached = groups(model)
    assert cached is groups(model)
    assert groups(model.cast(np.float32)) is not cached
    assert sensor_pos_frame.BINDING.segment == "sensor_pos_frame"
    assert sensor_pos_frame.BINDING.writes == ("sensordata",)
    assert sensor_pos_frame.BINDING.sensor_types == SENSOR_TYPES
    for group in cached:
        assert not group.layout.address.flags.writeable
        for indices, _ in group.references:
            assert not indices.flags.writeable
    arrays = dict(model.arrays)
    arrays["sensor_objtype"] = model.sensor_objtype.copy()
    arrays["sensor_objtype"][mjm.sensor_type == SensorType.FRAMEPOS] = mujoco.mjtObj.mjOBJ_JOINT
    unsupported = replace(model, arrays=arrays)
    data = loader.make_data(unsupported, 1)
    with pytest.raises(NotImplementedError, match="frame object type"):
        sensor_pos_frame.run(unsupported, data)


SEGMENT = 'sensor_pos_frame'
MODELS = ('sensor', 'quadruped')


@pytest.fixture
def snapshots(monkeypatch):
    from tests.support import kernel_contract_checks as _testing

    monkeypatch.setitem(_testing.STAGES, SEGMENT, ('mj_fwdPosition',))
    fixture = _testing.fixture

    def inputs(segment, model, size, seed):
        converted, data = fixture(segment, model, size, seed)
        sentinel = np.random.default_rng(seed).normal(size=data.sensordata.shape).astype('f')
        return converted, data.replace(sensordata=sentinel)

    monkeypatch.setattr(_testing, 'fixture', inputs)


@pytest.mark.simulator
@pytest.mark.usefixtures('snapshots')
def test_binding():
    from neuron_sim.sensors.core.sensor_pos_frame import kernel

    assert contract.BINDING is kernel.BINDING is numpy_ref.BINDING


@pytest.mark.simulator
@pytest.mark.usefixtures('snapshots')
@pytest.mark.parametrize('model', MODELS)
@pytest.mark.parametrize('size,group', [(1, 1), (7, 4), (129, 1)])
def test_against_reference(model, size, group):
    from tests.support import kernel_contract_checks as _testing

    _testing.check_against_reference(SEGMENT, model, size, group, 37)


@pytest.mark.simulator
@pytest.mark.usefixtures('snapshots')
@pytest.mark.parametrize('model', MODELS)
def test_padding(model, monkeypatch):
    from tests.support import kernel_contract_checks as _testing

    fixture = _testing.fixture

    def without_unbound_images(*args):
        converted, data = fixture(*args)
        unused = {name: array[:, :0] for name, array in vars(data).items() if name.startswith('raster_')}
        assert unused.keys().isdisjoint(contract.BINDING.reads)
        return converted, data.replace(**unused)

    monkeypatch.setattr(_testing, 'fixture', without_unbound_images)
    _testing.check_padding(SEGMENT, model)


@pytest.mark.compiled
@pytest.mark.usefixtures('snapshots')
@pytest.mark.parametrize('model', MODELS)
def test_compiles(model):
    from tests.support import kernel_contract_checks as _testing

    assert _testing.check_compiles(SEGMENT, model) > 0


def compiled_batch(program, data, tmp_path):
    compiler = compiled_support.fresh()
    started = perf_counter()
    neff, output = compiler.compile_trn2(program.function, *next(program.batches(data)),
                                         artifacts_dir=str(tmp_path), simulate_compiled=True)
    elapsed = perf_counter() - started
    assert Path(neff).stat().st_size > 0
    return (output.reshape(-1, data.sensordata.shape[1])[:data.nenv], round(elapsed, 2),
            Path(neff).stat().st_size)


@pytest.mark.simulator
@pytest.mark.compiled
@pytest.mark.usefixtures('snapshots')
@pytest.mark.parametrize('model', MODELS)
@pytest.mark.parametrize('group', (1, 4))
def test_compiled_values(model, group, tmp_path):
    from neuron_sim.sensors.core.sensor_pos_frame import kernel
    from tests.support import kernel_contract_checks as _testing

    _testing.check_capacity(SEGMENT, model, group)
    converted, data = _testing.fixture(SEGMENT, model, 7, 37)
    program = kernel.build(converted, group)
    compiled, elapsed, neff_size = compiled_batch(program, data, tmp_path)
    expected = numpy_ref.run(converted.cast(np.float32), data).sensordata
    simulated = program.simulate(data).sensordata
    for actual in (compiled, simulated):
        _testing.assert_kernel_fields(SEGMENT, model, {'sensordata': actual}, {'sensordata': expected})


@pytest.mark.simulator
@pytest.mark.compiled
@pytest.mark.usefixtures('snapshots')
def test_reference_projection_and_preservation(tmp_path):
    from neuron_sim.sensors.core.sensor_pos_frame import kernel
    from tests.support import kernel_contract_checks as _testing

    mjm = mujoco.MjModel.from_xml_string('''<mujoco><worldbody>
      <camera name="camera" resolution="16 12"/><body mocap="true" name="target">
      <site name="site" euler="24 33 -54"/></body>
      <geom name="ref" pos="1 -2 .4" euler="-14 20 77" size=".2"/></worldbody><sensor>
      <clock/><framequat objtype="site" objname="site" reftype="geom" refname="ref"/>
      <framepos objtype="site" objname="site" reftype="geom" refname="ref" cutoff=".2"/>
      <frameyaxis objtype="site" objname="site" reftype="geom" refname="ref"/>
      <camprojection site="site" camera="camera"/></sensor></mujoco>''')
    states = []
    for depth in (0., -1e-20, 1e-20, -1.5, .9):
        state = mujoco.MjData(mjm)
        state.mocap_pos[0] = (.23, -.31, depth)
        mujoco.mj_forward(mjm, state)
        states.append(state)
    model = loader.put_model(mjm).cast(np.float32)
    data = loader.put_data(mjm, states, model, np.float32)
    expected = data.sensordata.copy()
    data.sensordata.fill(-37.)
    expected[:, 0] = -37.
    with _testing.simulator_only():
        result = kernel.build(model).simulate(data)
    compiled, _, _ = compiled_batch(kernel.build(model), data, tmp_path)
    for actual in (result.sensordata, compiled):
        _testing.assert_kernel_fields(SEGMENT, '*', {'sensordata': actual}, {'sensordata': expected})
        np.testing.assert_array_equal(actual[:, 0], -37.)
    np.testing.assert_array_equal(data.sensordata, -37.)


@pytest.mark.simulator
@pytest.mark.usefixtures('snapshots')
@pytest.mark.parametrize('xml', ['<mujoco/>', '<mujoco><sensor><clock/></sensor></mujoco>',
                                 '<mujoco><option><flag sensor="disable"/></option><worldbody><site name="s"/>'
                                 '</worldbody><sensor><magnetometer site="s"/></sensor></mujoco>'])
def test_empty_emit(xml):
    from neuron_sim.sensors.core.sensor_pos_frame import kernel
    from tests.support import kernel_contract_checks as _testing

    model = loader.put_model(mujoco.MjModel.from_xml_string(xml))
    data = loader.make_data(model, 7, dtype=np.float32)
    data.sensordata.fill(8.)
    program = kernel.build(model)
    assert not any(program.instructions.values())
    # No sensors (nsensordata = 0): sensordata is empty, so nothing launches (Kernel.idle).
    with _testing.simulator_only(launch=bool(model.nsensordata)):
        actual = program.simulate(data)
    assert actual.sensordata.shape == data.sensordata.shape
    np.testing.assert_array_equal(actual.sensordata, data.sensordata)


BINDING = numpy_ref.BINDING


def freeze(path):
    mjm = mujoco.MjModel.from_xml_string('''<mujoco><worldbody>
      <body name="target" mocap="true"><site name="origin"/></body></worldbody>
      <sensor><framepos name="position" objtype="site" objname="origin"/><clock/>
      <framexaxis name="direction" objtype="site" objname="origin"/></sensor></mujoco>''')
    base_pos, base_quat = (1, -2, 3), (1, 0, 0, 0)
    poses = [(base_pos, base_quat), ((-2, 3, 1), base_quat), (base_pos, (.5, .5, .5, .5))]
    rows = []
    for pos, quat in poses:
        row = mujoco.MjData(mjm)
        row.mocap_pos[0], row.mocap_quat[0] = pos, quat
        mujoco.mj_kinematics(mjm, row)
        row.sensordata[:] = np.arange(mjm.nsensordata) + 10
        rows.append(row)
    model = loader.put_model(mjm).cast(np.float32)
    data = loader.put_data(mjm, rows, model, np.float32)
    reference = numpy_ref.run(model, data)
    binary = np.empty(mujoco.mj_sizeModel(mjm), dtype=np.uint8)
    mujoco.mj_saveModel(mjm, buffer=binary)
    np.savez(path, model_mjb=binary, **{f'in_{name}': getattr(data, name) for name in BINDING.reads},
             **{f'out_{name}': getattr(reference, name) for name in BINDING.writes})


@pytest.fixture(scope='module')
def packet(tmp_path_factory):
    path = tmp_path_factory.mktemp('sensor_pos_frame') / 'poses.npz'
    freeze(path)
    with np.load(path, allow_pickle=False) as archive:
        mjm = mujoco.MjModel.from_binary_path('poses.mjb', {'poses.mjb': archive['model_mjb'].tobytes()})
        inputs = {name: archive[f'in_{name}'] for name in BINDING.reads}
        expected = {name: archive[f'out_{name}'] for name in BINDING.writes}
    assert all(array.dtype == np.float32 and len(array) == 3 for array in (*inputs.values(), *expected.values()))
    slots = {}
    for name in ('position', 'direction'):
        index = mjm.sensor(name).id
        start = mjm.sensor_adr[index]
        slots[name] = slice(start, start + mjm.sensor_dim[index])
    return loader.put_model(mjm).cast(np.float32), inputs, expected, slots


def test_reference_separates_poses(packet):
    _, _, expected, slots = packet
    pos = expected['sensordata'][:, slots['position']]
    direction = expected['sensordata'][:, slots['direction']]
    np.testing.assert_array_equal(pos[0], pos[2])
    np.testing.assert_array_equal(direction[0], direction[1])
    assert not np.array_equal(pos[0], pos[1])
    assert not np.array_equal(direction[0], direction[2])


def replay_inputs(packet, nenv):
    from neuron_sim.sensors.core.sensor_pos_frame import kernel as sensor_pos_frame

    model, inputs, expected, _ = packet
    order = np.arange(nenv) % 3
    data = loader.make_data(model, nenv, np.float32).replace(**{name: value[order] for name, value in inputs.items()})
    return sensor_pos_frame.build(model, G=1), data, {name: value[order] for name, value in expected.items()}


def replay_check(actual, expected):
    testing.assert_fields({'sensordata': actual}, expected, BINDING.segment, dtype=np.float32)


@pytest.mark.simulator
@pytest.mark.parametrize('nenv', [1, 7, 129])
def test_nki_replay(packet, nenv):
    from tests.support import kernel_contract_checks as _testing

    program, data, expected = replay_inputs(packet, nenv)
    with _testing.simulator_only():
        actual = program.simulate(data)
    replay_check(actual.sensordata, expected)


@pytest.fixture(scope='module')
def compiled(packet, tmp_path_factory):
    program, data, expected = replay_inputs(packet, 3)
    compiler = compiled_support.fresh()
    batch, = program.batches(data)
    neff, output = compiler.compile_trn2(program.function, *batch, simulate_compiled=True,
                                         artifacts_dir=str(tmp_path_factory.mktemp('compiled')))
    assert Path(neff).stat().st_size > 0
    return output[:, 0, :, 0][:data.nenv], expected


@pytest.mark.compiled
def test_compiled_replay(compiled):
    replay_check(*compiled)


@pytest.mark.compiled
def test_reject_stale_direction(packet, compiled):
    actual, expected = compiled
    replay_check(actual, expected)
    direction = packet[3]['direction']
    wrong = actual.copy()
    wrong[2, direction] = actual[0, direction]
    with pytest.raises(AssertionError, match=r'^sensordata:'):
        replay_check(wrong, expected)
