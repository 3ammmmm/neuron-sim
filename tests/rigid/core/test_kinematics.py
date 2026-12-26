"""C-reference coverage of batched forward kinematics, then the kernel against the reference.

The last part freezes a self-contained pendula pose packet before running the G=1 kernel.
"""

from dataclasses import fields, replace

import mujoco
import numpy as np
import pytest

from neuron_sim.rigid.core.kinematics import reference as numpy_ref
from neuron_sim.rigid.core.kinematics.reference import run
from neuron_sim.rigid.core.kinematics.static import BINDING, tables
from neuron_sim.runtime import launcher, loader
from neuron_sim.types import EnableBit
from tests.support import compiled as compiled_support
from tests.support import fixtures as testing

JOINTS = """<mujoco><compiler angle="radian"/>
<worldbody>
  <geom type="plane" size="2 2 .1"/><site pos=".2 .1 .3"/>
  <body pos=".1 .2 .3" quat=".9 .1 .2 .3">
    <freejoint/><geom size=".1" pos=".2 .1 0"/>
    <inertial pos=".1 -.2 .3" quat=".8 .2 .3 .1" mass="1" diaginertia=".02 .03 .04"/>
    <body pos=".2 .3 .4" quat=".9 -.1 .2 .1">
      <joint type="ball" pos=".12 -.11 .1"/><geom size=".12"/>
      <body pos=".1 -.2 .1">
        <joint type="slide" axis="1 2 3" ref=".2" range="-.3 .6"/>
        <geom size=".1"/><site pos=".1 .2 .3" quat=".8 .1 .2 -.2"/>
        <body pos="-.2 .1 .2">
          <joint type="hinge" axis="2 -1 3" pos=".1 .12 -.1" ref="-.3" range="-1 1"/>
          <geom size=".11" pos=".1 .2 .1" quat=".9 .1 .1 .2"/>
          <site/><site pos=".2 .1 .3"/>
        </body>
      </body>
    </body>
  </body>
</worldbody></mujoco>"""

STACKED = """<mujoco><compiler angle="radian"/><worldbody>
<body pos=".3 .2 .1" quat=".9 .2 -.1 .3">
  <joint type="hinge" axis="1 2 3" pos=".2 -.1 .1" ref=".2"/>
  <joint type="slide" axis="-2 1 3" ref="-.1"/>
  <geom size=".1"/><site pos=".1 .2 -.3"/>
  <body pos=".4 .2 -.1"><joint type="hinge" pos=".2 .1 .3"/>
    <joint type="hinge" axis="1 2 -1" pos="-.1 .2 .1"/>
    <geom size=".1"/><site pos=".2 .1 .4"/>
  </body>
</body></worldbody></mujoco>"""

MOCAP = """<mujoco><worldbody>
<body mocap="true" pos=".2 .3 .1"><geom size=".1"/><site pos=".1 .2 .3"/>
  <body pos=".3 .2 .1" quat=".9 .1 .2 -.1"><geom size=".1"/><site pos=".2 -.1 .3"/></body>
</body>
<body mocap="true" pos="-.2 .1 .3"><geom size=".1"/></body>
</worldbody></mujoco>"""

SAMEFRAMES = """<mujoco><worldbody><body pos=".2 -.3 .4" quat=".9 .1 -.2 .3">
  <freejoint/>
  <inertial pos=".1 .2 .3" quat=".8 .2 -.1 .3" mass="1" diaginertia=".02 .03 .04"/>
  <geom size=".1"/><site/>
  <geom size=".1" pos=".2 -.1 .4"/><site pos=".2 -.1 .4"/>
  <geom size=".1" pos=".1 .2 .3" quat=".8 .2 -.1 .3"/>
  <site pos=".1 .2 .3" quat=".8 .2 -.1 .3"/>
  <geom size=".1" pos="-.2 .1 .4" quat=".8 .2 -.1 .3"/>
  <site pos="-.2 .1 .4" quat=".8 .2 -.1 .3"/>
  <geom size=".1" pos=".2 .3 -.1" quat=".7 -.2 .3 .1"/>
  <site pos=".2 .3 -.1" quat=".7 -.2 .3 .1"/>
</body></worldbody></mujoco>"""


def check(mjm, sources, dtype, name="*"):
    model = loader.put_model(mjm).cast(dtype)
    data = loader.put_data(mjm, sources, model, dtype=dtype)
    before = {field.name: getattr(data, field.name).copy() for field in fields(data)
              if isinstance(getattr(data, field.name), np.ndarray)}
    expected = testing.staged(mjm, sources, "mj_kinematics")
    result = run(model, data)
    want = {}
    for field in BINDING.writes:
        shape = getattr(result, field).shape
        want[field] = np.stack([getattr(source, field) for source in expected]).reshape(shape)
    testing.assert_fields({field: getattr(result, field) for field in want}, want,
                          "kinematics", name, dtype)
    assert result is not data
    for field, original in before.items():
        np.testing.assert_array_equal(getattr(data, field), original, err_msg=field)
        if field not in BINDING.writes:
            assert getattr(result, field) is getattr(data, field)
    assert tables(model) is tables(model)
    return result


@pytest.mark.parametrize("dtype", [np.float64, np.float32])
@pytest.mark.parametrize("nenv", [1, 4, 129])
@pytest.mark.parametrize("xml", ["<mujoco/>", JOINTS, STACKED, MOCAP])
def test_inline_c_reference(xml, nenv, dtype):
    mjm = mujoco.MjModel.from_xml_string(xml)
    sources = testing.states(mjm, nenv, seed=871)
    rng = np.random.default_rng(289)
    for index, source in enumerate(sources):
        if index == 0:
            source.qpos[:] = mjm.qpos0
        else:
            mujoco.mj_integratePos(mjm, source.qpos, rng.normal(size=mjm.nv), .7)
        source.mocap_pos[:] = rng.normal(size=source.mocap_pos.shape)
        source.mocap_quat[:] = rng.normal(size=source.mocap_quat.shape) * 3
    check(mjm, sources, dtype)


@pytest.mark.parametrize("dtype", [np.float64, np.float32])
@pytest.mark.parametrize("name", ["pendula", "humanoid", "quadruped"])
def test_smooth_fields(name, dtype):
    mjm = testing.model(name)
    rng = np.random.default_rng(159)
    sources = [mujoco.MjData(mjm) for _ in range(4)]
    for source in sources:
        source.qvel[:] = rng.random(mjm.nv)
        mujoco.mj_step(mjm, source, 10)
        source.mocap_pos[:] = rng.random(source.mocap_pos.shape)
        source.mocap_quat[:] = rng.random(source.mocap_quat.shape)
    check(mjm, sources, dtype, name)


@pytest.mark.parametrize("dtype", [np.float64, np.float32])
def test_all_sameframes_c_reference(dtype):
    mjm = mujoco.MjModel.from_xml_string(SAMEFRAMES)
    assert set(mjm.geom_sameframe) == set(range(5))
    assert set(mjm.site_sameframe) == set(range(5))
    check(mjm, testing.states(mjm, 4, seed=229), dtype)


@pytest.mark.parametrize("dtype", [np.float64, np.float32])
@pytest.mark.parametrize("scale", [0., 1e-20, 3.7])
def test_mocap_quaternion_normalization(dtype, scale):
    mjm = mujoco.MjModel.from_xml_string(MOCAP)
    sources = testing.states(mjm, 4, seed=237)
    rng = np.random.default_rng(239)
    for source in sources:
        source.mocap_pos[:] = rng.normal(size=source.mocap_pos.shape)
        source.mocap_quat[:] = rng.normal(size=source.mocap_quat.shape) * scale
    check(mjm, sources, dtype)


@pytest.mark.parametrize("dtype", [np.float64, np.float32])
@pytest.mark.parametrize("scale", [0., 1e-20, 3.7])
def test_quaternion_normalization_without_qpos_writeback(scale, dtype):
    mjm = mujoco.MjModel.from_xml_string(JOINTS)
    sources = testing.states(mjm, 4, seed=96)
    for source in sources:
        source.qpos[3:7] *= scale
        source.qpos[7:11] *= scale
    check(mjm, sources, dtype)


@pytest.mark.parametrize("dtype", [np.float64, np.float32])
def test_joint_limit_endpoints(dtype):
    mjm = mujoco.MjModel.from_xml_string(JOINTS)
    sources = testing.states(mjm, 4, seed=91)
    for index, source in enumerate(sources):
        for joint in range(mjm.njnt):
            if mjm.jnt_limited[joint] and mjm.jnt_type[joint] in (2, 3):
                source.qpos[mjm.jnt_qposadr[joint]] = mjm.jnt_range[joint, index % 2]
    check(mjm, sources, dtype)


def test_sleep_explicitly_rejected():
    mjm = mujoco.MjModel.from_xml_string(JOINTS)
    model = loader.put_model(mjm)
    model = replace(model, opt=replace(model.opt, enableflags=EnableBit.SLEEP))
    with pytest.raises(NotImplementedError, match="sleep"):
        run(model, loader.make_data(model, 1))


def test_flex_explicitly_rejected():
    mjm = mujoco.MjModel.from_xml_string("<mujoco/>")
    model = loader.put_model(mjm)
    model = replace(model, sizes={**model.sizes, "nflex": 1})
    with pytest.raises(NotImplementedError, match="flex"):
        run(model, loader.make_data(model, 1))


MODELS = ('pendula', 'humanoid', 'quadruped')


@pytest.mark.simulator
def test_contract():
    from neuron_sim.rigid.core.kinematics import kernel as kinematics
    from tests.support import kernel_contract_checks as _testing

    assert kinematics.BINDING is numpy_ref.BINDING is BINDING
    assert _testing.STAGES['kinematics'] == ()


@pytest.mark.simulator
@pytest.mark.parametrize('model', MODELS)
def test_fields(model):
    from tests.support import kernel_contract_checks as _testing

    _testing.check_against_reference('kinematics', model, 129, 4, 340)


@pytest.mark.simulator
@pytest.mark.parametrize('model', MODELS)
def test_padding(model):
    from tests.support import kernel_contract_checks as _testing

    _testing.check_padding('kinematics', model)


@pytest.mark.simulator
@pytest.mark.parametrize('model', MODELS)
@pytest.mark.parametrize('group', (1, 4))
def test_capacity(model, group):
    from tests.support import kernel_contract_checks as _testing

    assert _testing.check_capacity('kinematics', model, group) > 0


@pytest.mark.compiled
@pytest.mark.parametrize('model', MODELS)
def test_compile(model):
    from tests.support import kernel_contract_checks as _testing

    assert _testing.check_compiles('kinematics', model) > 0


@pytest.mark.compiled
@pytest.mark.parametrize('name', MODELS)
def test_compiled_fields(name, tmp_path):
    from neuron_sim.rigid.core.kinematics import kernel as kinematics
    from tests.support import kernel_contract_checks as _testing

    compiler = compiled_support.fresh()
    model, data = _testing.fixture('kinematics', name, 7, 57)
    kernel = kinematics.build(model)
    reference = launcher.run_segment(model, data, 'kinematics', device='reference')
    neff, outputs = compiler.compile_trn2(kernel.function, *next(kernel.batches(data)),
                                          artifacts_dir=str(tmp_path), simulate_compiled=True)
    assert neff
    want = {field: getattr(reference, field) for field in BINDING.writes}
    got = {field: np.empty_like(value) for field, value in want.items() if not value.size}
    got.update({field: value[:data.nenv, 0].reshape(want[field].shape)
                for field, value in zip(kernel.output_names, outputs, strict=True)})
    _testing.assert_kernel_fields('kinematics', name, got, want)


@pytest.mark.simulator
def test_moving_mocap_and_joint_chain():
    from tests.support import kernel_contract_checks as _testing

    mjm = mujoco.MjModel.from_xml_string('''<mujoco><worldbody>
      <body mocap="true" name="hand"><body pos="0 .4 0"><site pos=".2 .1 0"/></body></body>
      <body><freejoint/><geom size=".1"/><body><joint type="slide"/><joint type="ball"/>
      <geom size=".1"/><body><joint pos=".1 .2 .3"/><geom size=".1"/></body></body></body>
      </worldbody></mujoco>''')
    sources = testing.states(mjm, 7, 301)
    for index, source in enumerate(sources):
        source.mocap_pos[0] = (.1 * index, 1., -.3)
        source.mocap_quat[0] = (index, -index, .25 * index, 0.)
    model = loader.put_model(mjm)
    data = loader.put_data(mjm, sources, model, np.float32)
    expected = launcher.run_segment(model, data, 'kinematics', device='reference')
    with _testing.simulator_only():
        actual = launcher.run_segment(model, data, 'kinematics', device='sim')
    _testing.assert_kernel_fields('kinematics', '*', {name: getattr(actual, name) for name in BINDING.writes},
                                  {name: getattr(expected, name) for name in BINDING.writes})
    np.testing.assert_array_equal(actual.xpos[:, mjm.body('hand').id], data.mocap_pos[:, 0])


@pytest.fixture(scope="module")
def packet(tmp_path_factory):
    mjm = testing.model("pendula")
    model = loader.put_model(mjm).cast(np.float32)
    sources = testing.states(mjm, 129, seed=25)
    for index, source in enumerate(sources):
        sign = 1 if index % 2 == 0 else -1
        source.mocap_pos[0] = (sign, 0.25, -0.5)
        source.mocap_quat[0] = (1, 0, 2 * sign, 0)
    data = loader.put_data(mjm, sources, model, np.float32)
    reference = numpy_ref.run(model, data)
    binary = np.empty(mujoco.mj_sizeModel(mjm), np.uint8)
    mujoco.mj_saveModel(mjm, buffer=binary)
    fields = {"model_mjb": binary, **{name: getattr(data, name) for name in BINDING.reads},
              **{name: getattr(reference, name) for name in BINDING.writes}}
    path = tmp_path_factory.mktemp("kinematics") / "pendula.npz"
    np.savez(path, **fields)
    with np.load(path, allow_pickle=False) as archive:
        restored = dict(archive)
    assert restored.keys() == fields.keys()
    for name, array in fields.items():
        loaded = restored[name]
        assert (loaded.shape, loaded.dtype) == (array.shape, array.dtype), name
        assert loaded.tobytes() == array.tobytes(), name
    return restored


def replay(packet, nenv):
    from neuron_sim.rigid.core.kinematics import kernel as kinematics
    from tests.support import kernel_contract_checks as _testing

    model_file = "pendula.mjb"
    mjm = mujoco.MjModel.from_binary_path(model_file, {model_file: packet["model_mjb"].tobytes()})
    model = loader.put_model(mjm).cast(np.float32)
    data = loader.make_data(model, nenv, np.float32).replace(**{name: packet[name][:nenv] for name in BINDING.reads})
    with _testing.simulator_only():
        result = kinematics.build(model, G=1).simulate(data)
    return {name: getattr(result, name) for name in BINDING.writes}


def kernel_check(actual, packet, nenv):
    expected = {name: packet[name][:nenv] for name in BINDING.writes}
    testing.assert_fields(actual, expected, BINDING.segment, "pendula", np.float32)


@pytest.mark.simulator
@pytest.mark.parametrize("nenv", [1, 7, 129])
def test_frozen_poses(packet, nenv):
    kernel_check(replay(packet, nenv), packet, nenv)


@pytest.mark.simulator
def test_reject_previous_batch_pose(packet):
    actual = replay(packet, 129)
    kernel_check(actual, packet, 129)
    wrong = {name: array.copy() for name, array in actual.items()}
    for array in wrong.values():
        array[128] = array[127]
    with pytest.raises(AssertionError, match="xpos:"):
        kernel_check(wrong, packet, 129)
