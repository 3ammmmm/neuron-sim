"""Position scalar sensors against independent MuJoCo 4.1.0 C evaluations.

Then the kernel in the NKI simulator and as a trn2 compiled program against the reference, and a replay of
two independent joint positions around an untouched velocity slot.
"""

from dataclasses import fields, replace
from pathlib import Path

import mujoco
import numpy as np
import pytest

from neuron_sim.runtime import loader
from neuron_sim.sensors.core.sensor.static import table
from neuron_sim.sensors.core.sensor_pos_scalar import reference as sensor_pos_scalar
from neuron_sim.sensors.core.sensor_pos_scalar import reference as numpy_ref
from neuron_sim.sensors.core.sensor_pos_scalar import static
from neuron_sim.sensors.core.sensor_pos_scalar.static import indices
from neuron_sim.types import DisableBit, SensorType
from tests.support import compiled as compiled_support
from tests.support import fixtures as testing


reference_XML = """
<mujoco>
  <compiler angle="radian"/>
  <worldbody>
    <body name="hinge" pos=".2 -.3 1">
      <joint name="hinge" range="-1 1"/>
      <geom size=".1"/>
      <body name="slide" pos=".2 .1 .3">
        <joint name="slide" type="slide" axis="1 0 0" range="-.5 .5"/>
        <geom size=".1"/>
      </body>
    </body>
    <body name="ball" pos="2 0 1">
      <joint name="ball" type="ball"/>
      <geom size=".1"/>
    </body>
  </worldbody>
  <tendon><fixed name="tendon"><joint joint="hinge" coef="2"/><joint joint="slide" coef="-3"/></fixed></tendon>
  <actuator>
    <motor name="first" joint="hinge" gear="2"/>
    <orientation name="orientation" joint="ball" input="quat"/>
    <motor name="last" joint="slide" gear="3"/>
  </actuator>
  <sensor>
    <jointvel joint="hinge"/>
    <jointpos joint="slide"/>
    <ballquat joint="ball"/>
    <actuatorpos actuator="last"/>
    <clock cutoff=".4"/>
    <subtreecom body="hinge" cutoff=".5"/>
    <jointpos joint="hinge" cutoff=".25"/>
    <framepos objtype="body" objname="slide"/>
    <actuatorpos actuator="orientation"/>
    <tendonpos tendon="tendon" cutoff=".3"/>
    <ballquat joint="ball"/>
    <subtreecom body="world"/>
    <jointpos joint="hinge"/>
    <clock/>
    <actuatorpos actuator="first"/>
    <tendonpos tendon="tendon"/>
  </sensor>
</mujoco>
"""


def check_c(mjm, sources, dtype):
    if np.any(mjm.actuator_trntype == mujoco.mjtTrn.mjTRN_SO3):
        with pytest.raises(NotImplementedError, match="SO3"):
            loader.put_model(mjm)
        model = loader._snapshot_model(mjm).cast(dtype)
    else:
        model = loader.put_model(mjm).cast(dtype)
    data = loader.put_data(mjm, sources, model, dtype=dtype)
    sentinel = np.full_like(data.sensordata, -17)
    data = data.replace(sensordata=sentinel)
    before = {name: getattr(data, name).copy() for name in sensor_pos_scalar.BINDING.reads}
    owned = np.zeros(mjm.nsensordata, dtype=bool)
    for sensor_id, kind in enumerate(mjm.sensor_type):
        if int(kind) in sensor_pos_scalar.BINDING.sensor_types:
            start = mjm.sensor_adr[sensor_id]
            owned[start:start + mjm.sensor_dim[sensor_id]] = True
    expected = np.stack([source.sensordata.copy() for source in sources]) if sources else np.empty(sentinel.shape)
    result = sensor_pos_scalar.run(model, data)
    testing.assert_fields({"sensordata": result.sensordata[:, owned]},
                          {"sensordata": expected[:, owned]}, "sensor_pos_scalar", dtype=dtype)
    np.testing.assert_array_equal(result.sensordata[:, ~owned], sentinel[:, ~owned])
    assert result.sensordata.dtype == dtype
    for name, original in before.items():
        np.testing.assert_array_equal(getattr(data, name), original)
    for field in fields(data):
        if field.name != "sensordata":
            assert getattr(result, field.name) is getattr(data, field.name)
    return model, data, result


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("nenv", [1, 7])
@pytest.mark.parametrize("cone", [mujoco.mjtCone.mjCONE_PYRAMIDAL, mujoco.mjtCone.mjCONE_ELLIPTIC])
@pytest.mark.parametrize("name,index", [("sensor", 0), ("sensor", 1), ("quadruped", 0)])
def test_sensor_c(dtype, nenv, cone, name, index):
    mjm = testing.model(name, index)
    mjm.opt.cone = cone
    sources = testing.states(mjm, nenv, seed=314)
    for source in sources:
        mujoco.mj_step(mjm, source, 100)
        mujoco.mj_forward(mjm, source)
    check_c(mjm, sources, dtype)


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("nenv", [0, 1, 7, 129])
def test_boundaries_cutoff_and_multioutput_c(dtype, nenv):
    mjm = mujoco.MjModel.from_xml_string(reference_XML)
    assert mjm.nu != mjm.nout
    assert mjm.sensor_dim[8] == 3
    sources = testing.states(mjm, nenv, seed=79)
    ball = mjm.jnt_qposadr[mjm.joint("ball").id]
    quats = [[0, 0, 0, 0], [1e-18, -2e-18, 3e-18, 4e-18],
             [2, -3, 4, -5], [-1, 0, 0, 0], [1, 0, 0, 0]]
    positions = [-1, -.25, 0, .25, 1]
    for index, source in enumerate(sources):
        source.qpos[0] = positions[index % len(positions)]
        source.qpos[1] = [-.5, 0, .5][index % 3]
        source.time = [-1, 0, .4, 2][index % 4]
        mujoco.mj_forward(mjm, source)
        source.qpos[ball:ball + 4] = quats[index % len(quats)]
        mujoco.mj_sensorPos(mjm, source)
    model, _, _ = check_c(mjm, sources, dtype)
    layout = table(model, (SensorType.ACTUATORPOS,), 1)
    cached = indices(model, layout)
    assert cached is indices(model, layout)
    assert not cached.flags.writeable
    np.testing.assert_array_equal(cached, [4, 1, 2, 3, 0])


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_disabled_and_empty(dtype):
    mjm = mujoco.MjModel.from_xml_string(reference_XML)
    with pytest.raises(NotImplementedError, match="SO3"):
        loader.put_model(mjm)
    model = loader._snapshot_model(mjm).cast(dtype)
    data = loader.make_data(model, 7, dtype=dtype)
    data.sensordata[:] = 19
    disabled = replace(model, opt=replace(model.opt, disableflags=int(DisableBit.SENSOR)))
    assert sensor_pos_scalar.run(disabled, data) is data
    np.testing.assert_array_equal(data.sensordata, np.full_like(data.sensordata, 19))
    for xml in ("<mujoco/>", reference_XML[:reference_XML.index("  <sensor>")]
                + "<sensor><jointvel joint='hinge'/></sensor></mujoco>"):
        source = mujoco.MjModel.from_xml_string(xml)
        if np.any(source.actuator_trntype == mujoco.mjtTrn.mjTRN_SO3):
            with pytest.raises(NotImplementedError, match="SO3"):
                loader.put_model(source)
            empty = loader._snapshot_model(source).cast(dtype)
        else:
            empty = loader.put_model(source).cast(dtype)
        empty_data = loader.make_data(empty, 0, dtype=dtype)
        assert sensor_pos_scalar.run(empty, empty_data) is empty_data


def test_reference_binding():
    binding = sensor_pos_scalar.BINDING
    assert binding.segment == "sensor_pos_scalar"
    assert binding.reads == ("qpos", "ten_length", "actuator_length", "time", "subtree_com", "sensordata")
    assert binding.writes == ("sensordata",)
    assert set(binding.sensor_types) == {SensorType.JOINTPOS, SensorType.TENDONPOS, SensorType.ACTUATORPOS,
                                        SensorType.BALLQUAT, SensorType.CLOCK, SensorType.SUBTREECOM}


SEGMENT = 'sensor_pos_scalar'
MODELS = ('sensor', 'quadruped')


@pytest.fixture
def stages(monkeypatch):
    from tests.support import kernel_contract_checks as _testing

    monkeypatch.setitem(_testing.STAGES, SEGMENT, ('mj_fwdPosition',))


@pytest.mark.simulator
@pytest.mark.usefixtures('stages')
def test_kernel_binding():
    from neuron_sim.sensors.core.sensor_pos_scalar import kernel

    assert kernel.BINDING is numpy_ref.BINDING is static.BINDING


@pytest.mark.simulator
@pytest.mark.usefixtures('stages')
def test_interleaved_multioutput():
    from neuron_sim.sensors.core.sensor_pos_scalar import kernel
    from tests.support import kernel_contract_checks as _testing

    mjm = mujoco.MjModel.from_xml_string('''<mujoco><worldbody><body><joint type="ball" name="ball"/>
        <geom size=".1"/></body><body><joint name="hinge"/><geom size=".1"/></body></worldbody>
        <actuator><orientation name="rot" joint="ball" input="quat"/><motor name="motor" joint="hinge"/></actuator>
        <sensor><actuatorpos actuator="motor"/><jointvel joint="hinge"/><clock cutoff="1"/>
        <actuatorpos actuator="rot"/><clock/></sensor></mujoco>''')
    model = loader._snapshot_model(mjm)
    data = loader.make_data(model, 7, np.float32)
    data.actuator_length[:] = np.arange(28).reshape(7, 4)
    data.time[:] = np.arange(-3, 4)
    data.sensordata.view(np.uint32)[:] = 0x7fc0003f
    with _testing.simulator_only():
        actual = kernel.build(model, 4).simulate(data).sensordata
    expected = np.column_stack((data.actuator_length[:, 3], data.sensordata[:, 1], np.clip(data.time, -1, 1),
                                data.actuator_length[:, :3], data.time))
    np.testing.assert_array_equal(actual.view(np.uint32), expected.view(np.uint32))
    assert np.all(data.sensordata.view(np.uint32) == 0x7fc0003f)


@pytest.mark.simulator
@pytest.mark.usefixtures('stages')
@pytest.mark.parametrize('name', MODELS)
@pytest.mark.parametrize(('size', 'group'), [(1, 1), (7, 4), (129, 1)])
def test_against_reference(name, size, group):
    from tests.support import kernel_contract_checks as _testing

    _testing.check_against_reference(SEGMENT, name, size, group, 724)


@pytest.mark.simulator
@pytest.mark.usefixtures('stages')
@pytest.mark.parametrize('name', MODELS)
def test_padding(name, monkeypatch):
    from tests.support import kernel_contract_checks as _testing

    original = testing.model(name)
    original.cam_resolution[:] = 8, 8
    monkeypatch.setattr(testing, 'model', lambda name: original)
    _testing.check_padding(SEGMENT, name)


@pytest.mark.simulator
@pytest.mark.usefixtures('stages')
@pytest.mark.parametrize('name', (*MODELS, 'sensor/model.xml', 'humanoid'))
@pytest.mark.parametrize('group', [1, 4])
def test_capacity(name, group):
    from tests.support import kernel_contract_checks as _testing

    _testing.check_capacity(SEGMENT, name, group)


@pytest.mark.simulator
@pytest.mark.usefixtures('stages')
@pytest.mark.parametrize('name', ('sensor', 'humanoid'))
def test_empty(name):
    from neuron_sim.sensors.core.sensor_pos_scalar import kernel
    from tests.support import kernel_contract_checks as _testing

    model, data = _testing.fixture(SEGMENT, name, 7, 3)
    if name == 'sensor':
        model = replace(model, opt=replace(model.opt, disableflags=int(DisableBit.SENSOR)))
        data.sensordata[:] = 71
    program = kernel.build(model)
    assert not any(program.instructions.values()) and not program.sbuf_peak
    # No sensors (nsensordata = 0): sensordata is empty, so nothing launches (Kernel.idle).
    with _testing.simulator_only(launch=bool(model.nsensordata)):
        result = program.simulate(data)
    assert result.sensordata.shape == data.sensordata.shape
    np.testing.assert_array_equal(result.sensordata, data.sensordata)


@pytest.mark.compiled
@pytest.mark.usefixtures('stages')
@pytest.mark.parametrize('name', (*MODELS, 'humanoid'))
def test_compile(name):
    from tests.support import kernel_contract_checks as _testing

    _testing.check_compiles(SEGMENT, name)


@pytest.mark.simulator
@pytest.mark.compiled
@pytest.mark.usefixtures('stages')
@pytest.mark.parametrize('name', MODELS)
def test_compiled_outputs(name, tmp_path):
    from neuron_sim.sensors.core.sensor_pos_scalar import kernel
    from tests.support import kernel_contract_checks as _testing

    compiler = compiled_support.fresh()
    model, data = _testing.fixture(SEGMENT, name, 7, 63)
    rng = np.random.default_rng(783)
    for field in kernel.BINDING.reads:
        array = getattr(data, field)
        array[:] = rng.normal(size=array.shape)
    for joint in model.sensor_objid[model.sensor_type == SensorType.BALLQUAT]:
        start = model.jnt_qposadr[joint]
        data.qpos[:2, start:start + 4] = [[0.] * 4, [0., 2e-17, 0., 0.]]
    expected = numpy_ref.run(model.cast(np.float32), data).sensordata
    program = kernel.build(model)
    neff, compiled = compiler.compile_trn2(program.function, *next(program.batches(data)),
                                           artifacts_dir=str(tmp_path), simulate_compiled=True)
    assert neff
    for _label, actual in [('compiled', compiled[:data.nenv, 0]), ('sim', program.simulate(data).sensordata)]:
        _testing.assert_kernel_fields(SEGMENT, name, {'sensordata': actual}, {'sensordata': expected})


BINDING = numpy_ref.BINDING
MODEL = 'joint_pair'
replay_XML = """<mujoco><worldbody><body>
  <joint name="hinge"/><joint name="slide" type="slide"/>
  <geom type="sphere" size="0.1"/>
</body></worldbody><sensor>
  <jointpos joint="slide"/><jointvel joint="hinge"/><jointpos joint="hinge"/>
</sensor></mujoco>"""


def compare(actual, expected):
    testing.assert_fields(actual, expected, BINDING.segment, MODEL, np.float32)


@pytest.fixture(scope='module')
def archive(tmp_path_factory):
    mjm = mujoco.MjModel.from_xml_string(replay_XML)
    model = loader.put_model(mjm).cast(np.float32)
    data = loader.make_data(model, 129, np.float32)
    rows = np.arange(data.nenv)
    base = rows // 3
    data.qpos[:, 0] = -1 - base / 64 - (rows % 3 == 1) / 4
    data.qpos[:, 1] = 2 + base / 64 + (rows % 3 == 2) / 2
    data.sensordata[:] = 100 + 3 * base[:, None] + np.arange(3)
    reference = numpy_ref.run(model, data)
    expected = {name: getattr(reference, name) for name in BINDING.writes}
    compare(expected, {'sensordata': np.column_stack((data.qpos[:, 1], 101 + 3 * base, data.qpos[:, 0]))})
    binary = np.empty(mujoco.mj_sizeModel(mjm), np.uint8)
    mujoco.mj_saveModel(mjm, buffer=binary)
    path = tmp_path_factory.mktemp(MODEL) / 'joint_pair.npz'
    fields = {'mjb': binary, **{f'in_{name}': getattr(data, name) for name in BINDING.reads},
              **{f'out_{name}': value for name, value in expected.items()}}
    np.savez(path, **fields)
    with np.load(path, allow_pickle=False) as packet:
        assert set(packet) == set(fields)
        for name, value in fields.items():
            np.testing.assert_array_equal(packet[name], value, strict=True)
    return path


def compiled_readings(program, data, folder):
    compiler = compiled_support.fresh()
    batches = []
    for index, batch in enumerate(program.batches(data)):
        neff, output = compiler.compile_trn2(program.function, *batch, simulate_compiled=True,
                                              artifacts_dir=str(folder / str(index)))
        assert Path(neff).stat().st_size > 0
        batches.append(output[:, 0])
    return np.concatenate(batches)[:data.nenv]


def replay(path, nenv, backend, folder):
    from neuron_sim.sensors.core.sensor_pos_scalar import kernel as sensor_pos_scalar
    from tests.support import kernel_contract_checks as _testing

    with np.load(path, allow_pickle=False) as packet:
        mjm = mujoco.MjModel.from_binary_path('pair.mjb', {'pair.mjb': packet['mjb'].tobytes()})
        model = loader.put_model(mjm).cast(np.float32)
        inputs = {name: packet[f'in_{name}'][:nenv] for name in BINDING.reads}
        expected = {name: packet[f'out_{name}'][:nenv] for name in BINDING.writes}
    data = loader.make_data(model, nenv, np.float32).replace(**inputs)
    program = sensor_pos_scalar.build(model, G=1)
    if backend == 'compiled':
        actual = {'sensordata': compiled_readings(program, data, folder)}
    else:
        with _testing.simulator_only():
            result = program.simulate(data)
        actual = {name: getattr(result, name) for name in BINDING.writes}
    compare(actual, expected)
    readings = actual['sensordata']
    np.testing.assert_array_equal(readings[:, 1], inputs['sensordata'][:, 1])
    if nenv >= 3:
        assert readings[1, 2] != readings[0, 2] and readings[1, 0] == readings[0, 0]
        assert readings[2, 0] != readings[0, 0] and readings[2, 2] == readings[0, 2]
    return readings, expected


@pytest.mark.parametrize('backend', [pytest.param('nki', marks=pytest.mark.simulator),
                                     pytest.param('compiled', marks=pytest.mark.compiled)])
@pytest.mark.parametrize('nenv', [1, 7, 129])
def test_frozen_readings(archive, backend, nenv, tmp_path):
    replay(archive, nenv, backend, tmp_path)


@pytest.mark.simulator
@pytest.mark.parametrize('fault', ['swap_joints', 'clear_velocity'])
def test_reject_bad_writeback(archive, fault, tmp_path):
    readings, expected = replay(archive, 7, 'nki', tmp_path)
    wrong = readings.copy()
    if fault == 'swap_joints':
        wrong[:, [0, 2]] = readings[:, [2, 0]]
    else:
        wrong[:, 1] = 0
    with pytest.raises(AssertionError, match='sensordata:'):
        compare({'sensordata': wrong}, expected)
