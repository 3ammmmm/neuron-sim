# Copyright 2023 DeepMind Technologies Limited
# Adapted from https://github.com/google-deepmind/mujoco; upstream terms apply to the original portions.
# Upstream files: mjx/mujoco/mjx/_src/sensor_test.py (MuJoCo 4.1.0).
# Changes: independent C references, batched family-only checks.
"""Velocity sensor handlers against MuJoCo C, including multi-output actuators.

Then the kernel in the NKI simulator and as a trn2 compiled program against the reference, and a replay of
frozen joint velocity readings on both sides of a G=1 batch boundary.
"""

from dataclasses import fields, replace
from pathlib import Path

import mujoco
import numpy as np
import pytest

import neuron_sim
from neuron_sim.runtime import loader
from neuron_sim.sensors.core.sensor_vel_scalar import reference as sensor_vel_scalar
from neuron_sim.sensors.core.sensor_vel_scalar import reference as numpy_ref
from neuron_sim.sensors.core.sensor_vel_scalar.static import BINDING, gather
from neuron_sim.types import DisableBit, SensorType, make_data_class
from tests.support import compiled as compiled_support
from tests.support import fixtures as testing


XML = """
<mujoco>
  <compiler angle="radian"/>
  <worldbody>
    <body name="root" pos=".2 -.3 1">
      <freejoint/>
      <geom size=".1" mass="2"/>
      <body name="ballbody" pos=".1 .2 .3" quat="1 .3 -.2 .4">
        <joint name="ball" type="ball"/>
        <geom size=".1" mass="1"/>
        <body name="hingebody" pos=".2 -.1 .3">
          <joint name="hinge" axis="1 2 3" range="-.7 .9"/>
          <geom size=".1"/>
          <site name="site" pos=".1 .2 .3"/>
        </body>
      </body>
    </body>
    <body name="slidebody" pos="1 0 0">
      <joint name="slide" type="slide" axis="0 1 0" range="-.4 .6"/>
      <geom size=".1"/>
    </body>
  </worldbody>
  <tendon>
    <fixed name="first"><joint joint="hinge" coef="-2"/><joint joint="slide" coef="3"/></fixed>
    <fixed name="second"><joint joint="slide" coef="-4"/></fixed>
  </tendon>
  <actuator>
    <orientation name="orientation" joint="ball" input="quat"/>
    <motor name="motor" joint="hinge" gear="-2"/>
    <motor name="tendonmotor" tendon="first" gear="3"/>
  </actuator>
  <sensor>
    <jointpos joint="slide"/>
    <jointvel joint="slide" cutoff=".25"/>
    <ballangvel joint="ball" cutoff=".35"/>
    <subtreelinvel body="root"/>
    <gyro site="site"/>
    <actuatorvel actuator="motor"/>
    <tendonvel tendon="second"/>
    <subtreeangmom body="world"/>
    <jointvel joint="hinge"/>
    <actuatorvel actuator="orientation" cutoff=".4"/>
    <subtreeangmom body="ballbody" cutoff=".15"/>
    <tendonvel tendon="first" cutoff=".3"/>
    <subtreelinvel body="slidebody" cutoff=".2"/>
    <actuatorvel actuator="tendonmotor" cutoff=".5"/>
    <ballangvel joint="ball"/>
    <jointvel joint="slide"/>
    <framepos objtype="site" objname="site"/>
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
    sensordata = np.broadcast_to(sentinel, data.sensordata.shape).copy()
    data = data.replace(sensordata=sensordata)
    expected = sensordata.copy()
    owned = np.zeros(mjm.nsensordata, dtype=bool)
    for sensor_id, kind in enumerate(mjm.sensor_type):
        if kind in BINDING.sensor_types:
            start = mjm.sensor_adr[sensor_id]
            owned[start:start + mjm.sensor_dim[sensor_id]] = True
    for env, source in enumerate(sources):
        mujoco.mj_sensorVel(mjm, source)
        expected[env, owned] = source.sensordata[owned]
    return model, data, expected, owned


def reference_check(model, data, expected, owned):
    before = {field.name: getattr(data, field.name).copy() for field in fields(data)
              if isinstance(getattr(data, field.name), np.ndarray)}
    result = sensor_vel_scalar.run(model, data)
    testing.assert_fields({"sensordata": result.sensordata}, {"sensordata": expected},
                          "sensor_vel_scalar", dtype=data.dtype)
    assert result.sensordata.dtype == data.dtype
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
    sources = testing.staged(mjm, testing.states(mjm, nenv, seed=904), "mj_forward", "mj_subtreeVel")
    model, data, expected, owned = prepare(mjm, sources, dtype)
    assert set(mjm.sensor_type) >= set(BINDING.sensor_types)
    assert mjm.nu != mjm.nout
    reference_check(model, data, expected, owned)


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
        mujoco.mj_subtreeVel(mjm, source)
    reference_check(*prepare(mjm, sources, dtype))


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_cutoff_zero_and_endpoints_c(dtype):
    mjm = mujoco.MjModel.from_xml_string(XML)
    sources = []
    for velocity in (0, -.25, .25, -3, 3):
        source = mujoco.MjData(mjm)
        source.qvel[:] = velocity
        source.qpos[mjm.jnt_qposadr[-1]] = mjm.jnt_range[-1, 0 if velocity < 0 else 1]
        mujoco.mj_forward(mjm, source)
        mujoco.mj_subtreeVel(mjm, source)
        sources.append(source)
    model, data, expected, owned = prepare(mjm, sources, dtype)
    result = reference_check(model, data, expected, owned)
    np.testing.assert_array_equal(result.sensordata[:, mjm.sensor_adr[1]],
                                  np.array([0, -.25, .25, -.25, .25], dtype=dtype))


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_only_declared_inputs_and_precomputed_subtrees(dtype):
    mjm = mujoco.MjModel.from_xml_string(XML)
    sources = testing.staged(mjm, testing.states(mjm, 7, seed=57), "mj_forward", "mj_subtreeVel")
    model, data, expected, owned = prepare(mjm, sources, dtype)
    data_class = make_data_class(BINDING.reads)
    minimal = data_class(data.nenv, data.dtype, **{name: getattr(data, name) for name in BINDING.reads})
    reference_check(model, minimal, expected, owned)


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_disabled_and_no_family(dtype):
    mjm = mujoco.MjModel.from_xml_string(XML)
    sources = testing.staged(mjm, testing.states(mjm, 1), "mj_forward", "mj_subtreeVel")
    model, data, _, _ = prepare(mjm, sources, dtype)
    disabled = replace(model, opt=replace(model.opt, disableflags=DisableBit.SENSOR))
    assert sensor_vel_scalar.run(disabled, data) is data
    for sensor_xml in ("", '<sensor><clock/></sensor>'):
        empty = mujoco.MjModel.from_xml_string(f"<mujoco>{sensor_xml}</mujoco>")
        empty_model = loader.put_model(empty).cast(dtype)
        empty_data = loader.make_data(empty_model, 7, dtype=dtype)
        assert sensor_vel_scalar.run(empty_model, empty_data) is empty_data


def test_static_gathers_cached_readonly_and_unsupported():
    mjm = mujoco.MjModel.from_xml_string(XML)
    with pytest.raises(NotImplementedError, match="SO3"):
        loader.put_model(mjm)
    model = loader._snapshot_model(mjm)
    assert sensor_vel_scalar.BINDING is BINDING
    for kind in BINDING.sensor_types:
        first = gather(model, kind)
        assert gather(model, kind) is first
        for index in first[1]:
            assert index.dtype == np.int32
            assert not index.flags.writeable
    with pytest.raises(NotImplementedError, match="sensor_vel_scalar sensor type"):
        gather(model, SensorType.JOINTLIMITVEL)


SEGMENT = BINDING.segment
MODELS = ('sensor', 'quadruped')


@pytest.fixture
def staged(monkeypatch):
    from tests.support import kernel_contract_checks as _testing

    monkeypatch.setitem(_testing.STAGES, SEGMENT, ('mj_fwdPosition', 'mj_fwdVelocity', 'mj_subtreeVel'))
    upstream = _testing.fixture
    data_type = make_data_class(BINDING.reads)

    def snapshot(segment, model, nenv, seed):
        converted, data = upstream(segment, model, nenv, seed)
        fields = {field: getattr(data, field) for field in BINDING.reads}
        fields['sensordata'] = np.random.default_rng(seed).normal(size=data.sensordata.shape).astype('f')
        return converted, data_type(nenv, data.dtype, **fields)

    monkeypatch.setattr(_testing, 'fixture', snapshot)
    return snapshot


@pytest.mark.simulator
@pytest.mark.parametrize('name', MODELS)
@pytest.mark.parametrize(('nenv', 'group'), [(1, 1), (7, 2), (129, 1)])
def test_against_reference(staged, name, nenv, group):
    from neuron_sim.sensors.core.sensor_vel_scalar import kernel as sensor_vel_scalar
    from tests.support import kernel_contract_checks as _testing

    assert sensor_vel_scalar.BINDING is BINDING is numpy_ref.BINDING
    _testing.check_against_reference(SEGMENT, name, nenv, group, 321)


@pytest.mark.simulator
@pytest.mark.parametrize('name', MODELS)
def test_padding(staged, name):
    from tests.support import kernel_contract_checks as _testing

    _testing.check_padding(SEGMENT, name)


@pytest.mark.simulator
@pytest.mark.parametrize('name', MODELS)
@pytest.mark.parametrize('group', [1, 4])
def test_capacity(name, group):
    from tests.support import kernel_contract_checks as _testing

    assert _testing.check_capacity(SEGMENT, name, group) > 0


@pytest.mark.compiled
@pytest.mark.parametrize('name', MODELS)
def test_compile(name):
    from tests.support import kernel_contract_checks as _testing

    assert _testing.check_compiles(SEGMENT, name) > 0


@pytest.mark.simulator
@pytest.mark.compiled
@pytest.mark.parametrize('name', MODELS)
@pytest.mark.parametrize('group', [1, 4])
def test_compiled_values(staged, name, group, tmp_path):
    from neuron_sim.sensors.core.sensor_vel_scalar import kernel as sensor_vel_scalar
    from tests.support import kernel_contract_checks as _testing

    model, data = staged(SEGMENT, name, min(128 * group, 129), 7)
    kernel = sensor_vel_scalar.build(model, group)
    expected = numpy_ref.run(model, data).sensordata
    with _testing.simulator_only():
        actual = kernel.simulate(data).sensordata
    np.testing.assert_array_equal(actual, expected)
    compiler = compiled_support.fresh()
    neff, result = compiler.compile_trn2(kernel.function, *next(kernel.batches(data)),
                                         artifacts_dir=str(tmp_path), simulate_compiled=True)
    assert Path(neff).stat().st_size > 0
    np.testing.assert_array_equal(result.reshape(-1, model.nsensordata)[:data.nenv], expected)


@pytest.mark.simulator
@pytest.mark.parametrize('content', ['', '<sensor><clock/></sensor>',
                                     '<option><flag sensor="disable"/></option><worldbody><body><joint name="j"/>'
                                     '<geom size=".1"/></body></worldbody><sensor><jointvel joint="j"/></sensor>'])
def test_no_work(content):
    from neuron_sim.sensors.core.sensor_vel_scalar import kernel as sensor_vel_scalar
    from tests.support import kernel_contract_checks as _testing

    model = loader.put_model(mujoco.MjModel.from_xml_string(f'<mujoco>{content}</mujoco>'))
    data = loader.make_data(model, 7, np.float32)
    data = data.replace(sensordata=np.full_like(data.sensordata, 17))
    kernel = sensor_vel_scalar.build(model)
    assert not any(kernel.instructions.values()) and kernel.sbuf_peak == 0
    # No sensors (nsensordata = 0): sensordata is empty, so nothing launches (Kernel.idle).
    with _testing.simulator_only(launch=bool(model.nsensordata)):
        result = kernel.simulate(data)
    assert result.sensordata.shape == data.sensordata.shape
    np.testing.assert_array_equal(result.sensordata, data.sensordata)


@pytest.mark.simulator
def test_multi_output_actuator_addresses():
    from neuron_sim.sensors.core.sensor_vel_scalar import kernel as sensor_vel_scalar
    from tests.support import kernel_contract_checks as _testing

    mjm = mujoco.MjModel.from_xml_string('''<mujoco><worldbody><body><joint type="ball" name="ball"/>
        <geom size=".1"/><body><joint name="hinge"/><geom size=".1"/></body></body></worldbody>
        <actuator><orientation joint="ball" input="quat" name="orientation"/>
        <motor joint="hinge" name="motor"/></actuator><sensor><actuatorvel actuator="motor"/>
        <clock/><actuatorvel actuator="orientation" cutoff="2"/></sensor></mujoco>''')
    model = loader._snapshot_model(mjm).cast(np.float32)
    data = loader.make_data(model, 1, np.float32)
    data = data.replace(actuator_velocity=np.array([[-3., 1., 3., -7.]], dtype='f'),
                        sensordata=np.full_like(data.sensordata, 41))
    with _testing.simulator_only():
        result = sensor_vel_scalar.build(model).simulate(data)
    np.testing.assert_array_equal(result.sensordata, [[-7., 41., -2., 1., 2.]])
    np.testing.assert_array_equal(data.sensordata, np.full_like(data.sensordata, 41))


def replay_check(actual, expected):
    testing.assert_fields(actual, expected, BINDING.segment, "hinge", np.float32)


@pytest.fixture(scope="module")
def packet(tmp_path_factory):
    mjm = mujoco.MjModel.from_xml_string("""
        <mujoco><worldbody><body><joint name="hinge"/><geom size=".1"/></body></worldbody>
        <sensor><jointpos joint="hinge"/><jointvel joint="hinge" name="speed"/></sensor></mujoco>
    """)
    states = []
    for velocity in (0., 1.5, -1.5):
        state = mujoco.MjData(mjm)
        state.qpos[:] = 0.25
        state.qvel[:] = velocity
        mujoco.mj_forward(mjm, state)
        state.sensordata[mjm.sensor("speed").adr] = 17.
        states.append(state)
    model = loader.put_model(mjm)
    data = loader.put_data(mjm, states, model, np.float32)
    for state in states:
        mujoco.mj_sensorVel(mjm, state)
    expected = {name: np.stack([getattr(state, name) for state in states]) for name in BINDING.writes}
    reference = numpy_ref.run(model, data)
    zero, positive, negative = reference.sensordata[:, mjm.sensor("speed").adr.item()]
    assert zero == 0 and positive > 0 and negative < 0
    replay_check({name: getattr(reference, name) for name in BINDING.writes}, expected)

    binary = np.empty(mujoco.mj_sizeModel(mjm), np.uint8)
    mujoco.mj_saveModel(mjm, buffer=binary)
    path = tmp_path_factory.mktemp("jointvel") / "packet.npz"
    np.savez(path, mjb=binary, **{name: getattr(data, name) for name in BINDING.reads},
             **{f"expected_{name}": value for name, value in expected.items()})
    return path


def restore(path, nenv):
    with np.load(path, allow_pickle=False) as archive:
        mjm = mujoco.MjModel.from_binary_path("hinge.mjb", assets={"hinge.mjb": archive["mjb"].tobytes()})
        model = loader.put_model(mjm)
        order = np.arange(nenv) % 3
        inputs = {name: archive[name][order] for name in BINDING.reads}
        data = loader.make_data(model, nenv, np.float32).replace(**inputs)
        expected = {name: archive[f"expected_{name}"][order] for name in BINDING.writes}
    return model, data, expected, mjm.sensor("speed").adr.item()


def simulate(kernel, data):
    from tests.support import kernel_contract_checks as _testing

    with _testing.simulator_only():
        output = kernel.simulate(data)
    return {name: getattr(output, name) for name in BINDING.writes}


def compiled(kernel, data, folder):
    compiler = compiled_support.fresh()
    chunks = []
    for index, args in enumerate(kernel.batches(data)):
        neff, tile = compiler.compile_trn2(kernel.function, *args, artifacts_dir=str(folder / f"batch{index}"),
                                           simulate_compiled=True)
        assert Path(neff).stat().st_size > 0
        assert tile.shape == (128, 1, data.sensordata.shape[1], 1)
        chunks.append(tile[:, 0, :, 0])
    return {"sensordata": np.concatenate(chunks)[:data.nenv]}


@pytest.fixture(scope="module", params=[pytest.param("nki", marks=pytest.mark.simulator),
                                        pytest.param("compiled", marks=pytest.mark.compiled)])
def boundary(request, packet, tmp_path_factory):
    from neuron_sim.sensors.core.sensor_vel_scalar import kernel as sensor_vel_scalar

    model, data, expected, slot = restore(packet, 129)
    assert expected["sensordata"][127, slot] > 0 > expected["sensordata"][128, slot]
    kernel = sensor_vel_scalar.build(model, G=1)
    if request.param == "compiled":
        actual = compiled(kernel, data, tmp_path_factory.mktemp("compiled"))
    else:
        actual = simulate(kernel, data)
    return actual, expected, slot


def test_boundary_replay(boundary):
    actual, expected, _ = boundary
    replay_check(actual, expected)


@pytest.mark.parametrize("fault", ["absolute", "swap"])
def test_reject_corruption(boundary, fault):
    actual, expected, slot = boundary
    replay_check(actual, expected)
    wrong = actual["sensordata"].copy()
    if fault == "absolute":
        wrong[:, slot] = np.abs(wrong[:, slot])
    else:
        wrong[[127, 128]] = wrong[[128, 127]]
    with pytest.raises(AssertionError, match="^sensordata: "):
        replay_check({**actual, "sensordata": wrong}, expected)


@pytest.mark.simulator
@pytest.mark.parametrize("nenv", [1, 7])
def test_small_replay(packet, nenv):
    from neuron_sim.sensors.core.sensor_vel_scalar import kernel as sensor_vel_scalar

    model, data, expected, _ = restore(packet, nenv)
    replay_check(simulate(sensor_vel_scalar.build(model, G=1), data), expected)
