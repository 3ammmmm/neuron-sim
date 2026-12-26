# Copyright 2023 DeepMind Technologies Limited
# Adapted from https://github.com/google-deepmind/mujoco; upstream terms apply to the original portions.
# Upstream files: mjx/mujoco/mjx/_src/smooth_test.py (MuJoCo 4.1.0).
# Changes: JAX -> NumPy, explicit environment axis, static loops.
"""Independent C references for transmission types, frames and batch sizes, then the kernel against the reference.

The last part replays C lengths [environment, actuator] and moments [environment, actuator, DoF].
"""

from dataclasses import replace
from pathlib import Path

import mujoco
import numpy as np
import pytest

from neuron_sim.runtime import loader
from tests.support import fixtures as testing
from neuron_sim.actuation.core.transmission.static import BINDING, tables
from neuron_sim.actuation.core.transmission import static as contract
from neuron_sim.actuation.core.transmission import reference as transmission
from neuron_sim.actuation.core.transmission import reference as numpy_ref
from neuron_sim.types import TrnType
from tests.support import compiled as compiled_support

SITE_XML = """
<mujoco>
  <compiler autolimits="true"/>
  <worldbody>
    <body quat="1 1 0 0">
      <joint type="free"/>
      <geom type="box" size=".05 .05 .05" mass="1"/>
      <site name="site1" quat="1 0 1 0"/>
      <body quat="1 0 0 1">
        <joint type="hinge"/>
        <geom size="0.1" mass="1"/>
        <site name="site2" pos="0.1 0.2 0.3" quat="0 1 1 0"/>
      </body>
    </body>
    <body pos="1 0 0">
      <joint name="slide" type="hinge"/>
      <geom type="box" size=".05 .05 .05" mass="1"/>
    </body>
  </worldbody>
  <actuator>
    <position site="site1" kv="0.1" gear="1 2 3 0 0 0"/>
    <position site="site1" kv="0.2" gear="0 0 0 1 2 3"/>
    <position site="site2" kv="0.3" gear="0 3 0 0 0 1"/>
    <position joint="slide" kv="0.05"/>
    <position site="site2" refsite="site1" gear="1 2 3 0.5 0.4 0.6"/>
  </actuator>
</mujoco>
"""

FRAME_XML = """
<mujoco>
  <worldbody>
    <site name="world" pos=".4 -.3 .2" quat="1 2 3 4"/>
    <body pos=".2 .3 .4" quat="1 .3 -.2 .4">
      <freejoint name="free"/>
      <geom size=".1"/>
      <site name="base" pos=".1 .2 .3" quat="1 0 1 1"/>
      <body pos=".1 .2 -.1" quat="1 .1 .2 .3">
        <joint name="ball" type="ball"/>
        <geom size=".1"/>
        <site name="ballsite" pos="-.1 .2 .4" quat="1 2 0 1"/>
        <body pos=".1 -.2 .3">
          <geom size=".1"/><site name="welded" quat="1 1 2 0"/>
        </body>
      </body>
      <body pos="-.2 .1 .3">
        <joint name="hinge" axis="1 2 3" range="-50 50"/>
        <geom size=".1"/><site name="sibling" pos=".3 .2 -.1"/>
      </body>
    </body>
    <body pos="1 .3 .2">
      <joint name="slide" type="slide" axis="1 2 0" range="-.3 .7"/>
      <geom size=".1"/><site name="other" quat="1 1 0 2"/>
    </body>
  </worldbody>
  <tendon><fixed name="fixed"><joint joint="hinge" coef="2"/>
    <joint joint="slide" coef="-3"/></fixed></tendon>
  <actuator>
    <general joint="free" gear="1 -2 3 .4 -.7 .9"/>
    <general jointinparent="free" gear="-2 1 4 -.3 .8 .2"/>
    <general joint="ball" gear="1.3 -2.1 .7"/>
    <general jointinparent="ball" gear="-.8 .5 1.4"/>
    <general joint="hinge" gear="-2"/>
    <general jointinparent="slide" gear="3"/>
    <general tendon="fixed" gear="-1.7"/>
    <general site="welded" gear="1 2 -3 -.4 .5 .7"/>
    <general site="welded" refsite="sibling" gear="1 2 -3 -.4 .5 .7"/>
    <general site="welded" refsite="ballsite" gear="1 2 -3 -.4 .5 .7"/>
    <general site="welded" refsite="world" gear="1 2 -3 -.4 .5 .7"/>
    <general site="world" refsite="welded" gear="-1 2 3 .4 -.5 .7"/>
    <general site="welded" refsite="other" gear="1 -2 3 .4 .5 -.7"/>
    <general site="welded" refsite="welded" gear="1 2 3 4 5 6"/>
    <general site="base" refsite="world" gear="0 0 0 0 0 0"/>
  </actuator>
</mujoco>
"""


def _check(mjm, sources, dtype, name="*"):
    model = loader.put_model(mjm)
    data = loader.put_data(mjm, sources, model, dtype)
    for field in transmission.BINDING.writes:
        getattr(data, field).fill(np.nan)
    snapshot = {field: getattr(data, field).copy()
                for field in transmission.BINDING.reads + transmission.BINDING.writes}
    result = transmission.run(model, data)
    assert result is not data
    expected_length, expected_moment = [], []
    for source in sources:
        mujoco.mj_transmission(mjm, source)
        dense = np.zeros((mjm.nu, mjm.nv))
        mujoco.mju_sparse2dense(dense, source.actuator_moment, source.moment_rownnz,
                               source.moment_rowadr, source.moment_colind)
        expected_length.append(source.actuator_length.copy())
        expected_moment.append(dense)
    testing.assert_fields(
        {field: getattr(result, field) for field in transmission.BINDING.writes},
        {"actuator_length": np.stack(expected_length), "actuator_moment": np.stack(expected_moment)},
        "transmission", name, dtype,
    )
    for field, before in snapshot.items():
        np.testing.assert_array_equal(getattr(data, field), before)
    return model, result


@pytest.mark.parametrize("dtype", [np.float64, np.float32])
@pytest.mark.parametrize("nenv", [1, 5])
@pytest.mark.parametrize("name", ["pendula", "humanoid", "actuator", "arm"])
def test_smooth(dtype, nenv, name):
    mjm = testing.model(name)
    sources = testing.states(mjm, nenv, 781)
    sources = testing.staged(mjm, sources, "mj_forward")
    _check(mjm, sources, dtype, name)


@pytest.mark.parametrize("dtype", [np.float64, np.float32])
@pytest.mark.parametrize("nenv", [1, 7])
@pytest.mark.parametrize("xml", [SITE_XML, FRAME_XML], ids=["mjx_site", "frames"])
def test_site_transmission(dtype, nenv, xml):
    mjm = mujoco.MjModel.from_xml_string(xml)
    sources = testing.states(mjm, nenv, 927)
    rng = np.random.default_rng(271)
    for index, source in enumerate(sources):
        if index == 0:
            mujoco.mj_resetData(mjm, source)
        else:
            mujoco.mj_integratePos(mjm, source.qpos, rng.normal(size=mjm.nv), 1.8)
        source.qvel[:] = 0
        mujoco.mj_forward(mjm, source)
    _check(mjm, sources, dtype)


@pytest.mark.parametrize("dtype", [np.float64, np.float32])
@pytest.mark.parametrize("scale", [0.0, 1.0, -2.3])
def test_joint_quaternion_normalization_and_limits(dtype, scale):
    mjm = mujoco.MjModel.from_xml_string(FRAME_XML)
    sources = testing.states(mjm, 3, 641)
    rng = np.random.default_rng(356)
    for index, source in enumerate(sources):
        mujoco.mj_integratePos(mjm, source.qpos, rng.normal(size=mjm.nv), 2.4)
        for joint in np.flatnonzero(mjm.jnt_limited):
            if mjm.jnt_type[joint] in (mujoco.mjtJoint.mjJNT_HINGE, mujoco.mjtJoint.mjJNT_SLIDE):
                source.qpos[mjm.jnt_qposadr[joint]] = mjm.jnt_range[joint, index % 2]
        mujoco.mj_forward(mjm, source)
        for joint in np.flatnonzero(mjm.jnt_type <= int(mujoco.mjtJoint.mjJNT_BALL)):
            address = mjm.jnt_qposadr[joint] + (3 if mjm.jnt_type[joint] == 0 else 0)
            source.qpos[address:address + 4] *= scale
    _check(mjm, sources, dtype)


@pytest.mark.parametrize("dtype", [np.float64, np.float32])
def test_static_tables_and_common_ancestors(dtype):
    mjm = mujoco.MjModel.from_xml_string(FRAME_XML)
    model = loader.put_model(mjm).cast(dtype)
    result = tables(model)
    assert tables(model) is result
    groups, mask = result
    assert not mask.flags.writeable
    np.testing.assert_array_equal(mask[8, :6], False)
    np.testing.assert_array_equal(mask[8, 6:], True)
    np.testing.assert_array_equal(mask[9, :9], False)
    np.testing.assert_array_equal(mask[10], True)
    np.testing.assert_array_equal(mask[11], True)
    for group in groups:
        for values in group[3:]:
            if values is not None:
                assert not values.flags.writeable


@pytest.mark.parametrize("unsupported", [TrnType.SLIDERCRANK, TrnType.BODY, TrnType.SO3, TrnType.UNDEFINED])
def test_unsupported_transmission(unsupported):
    mjm = testing.model("pendula")
    model = loader.put_model(mjm)
    arrays = dict(model.arrays)
    types = model.actuator_trntype.copy()
    types[0] = unsupported
    arrays["actuator_trntype"] = types
    model = replace(model, arrays=arrays)
    data = loader.make_data(model, 3)
    with pytest.raises(NotImplementedError, match="unsupported actuator_trntype"):
        transmission.run(model, data)


@pytest.mark.parametrize("dtype", [np.float64, np.float32])
@pytest.mark.parametrize("nenv", [0, 3])
def test_no_actuators(dtype, nenv):
    mjm = mujoco.MjModel.from_xml_string('<mujoco><worldbody><geom size=".1"/></worldbody></mujoco>')
    model = loader.put_model(mjm).cast(dtype)
    data = loader.make_data(model, nenv, dtype)
    result = transmission.run(model, data)
    assert result.actuator_length.shape == (nenv, 0)
    assert result.actuator_moment.shape == (nenv, 0, 0)
    assert result.actuator_length.dtype == dtype
    assert result.actuator_moment.dtype == dtype


@pytest.mark.parametrize("dtype", [np.float64, np.float32])
def test_empty_environment_batch(dtype):
    mjm = mujoco.MjModel.from_xml_string(FRAME_XML)
    model = loader.put_model(mjm)
    data = loader.make_data(model, 0, dtype)
    result = transmission.run(model, data)
    assert result.actuator_length.shape == (0, mjm.nu)
    assert result.actuator_moment.shape == (0, mjm.nu, mjm.nv)
    assert result.actuator_length.dtype == dtype
    assert result.actuator_moment.dtype == dtype


MODELS = ('pendula', 'humanoid', 'actuator', 'arm')
SEGMENT = 'transmission'
INLINE = '''<mujoco><worldbody><body><freejoint name="root"/><geom size=".1"/>
<site name="ref" pos=".2 -.1 .3" quat="1 0 1 0"/><body pos="0 0 .3"><joint type="ball" name="ball"/>
<geom size=".1"/><site name="tip" pos=".1 .2 .3" quat="1 2 3 4"/></body></body></worldbody><actuator>
<general site="tip" gear="1 2 -1 3 -2 1"/><general site="tip" refsite="ref" gear="2 1 3 .5 -.2 .1"/>
<general joint="ball" gear="1 2 -3"/><general jointinparent="ball" gear="-2 1 3"/>
<general joint="root" gear="4 -1 2 3 -2 1"/><general jointinparent="root" gear="1 2 3 -1 .2 -.3"/>
</actuator></mujoco>'''


@pytest.fixture
def position_stage(monkeypatch):
    from tests.support import kernel_contract_checks as _testing

    monkeypatch.setitem(_testing.STAGES, SEGMENT, ('mj_fwdPosition',))


@pytest.mark.simulator
@pytest.mark.usefixtures('position_stage')
def test_binding():
    from neuron_sim.actuation.core.transmission import kernel as transmission

    assert transmission.BINDING is contract.BINDING is numpy_ref.BINDING


@pytest.mark.simulator
@pytest.mark.usefixtures('position_stage')
@pytest.mark.parametrize('name', MODELS)
@pytest.mark.parametrize('nenv,group', [(1, 1), (7, 4), (129, 1)])
def test_simulator(name, nenv, group):
    from tests.support import kernel_contract_checks as _testing

    _testing.check_against_reference(SEGMENT, name, nenv, group, 421)


@pytest.mark.simulator
@pytest.mark.usefixtures('position_stage')
@pytest.mark.parametrize('name', MODELS)
def test_padding(name):
    from tests.support import kernel_contract_checks as _testing

    _testing.check_padding(SEGMENT, name)


@pytest.mark.simulator
@pytest.mark.usefixtures('position_stage')
def test_dynamic_tendon_row():
    from neuron_sim.actuation.core.transmission import kernel as transmission
    from tests.support import kernel_contract_checks as _testing

    model, data = _testing.fixture(SEGMENT, 'actuator', 7, 17)
    rng = np.random.default_rng(738)
    data.ten_J[:] = rng.standard_normal(data.ten_J.shape)
    data.ten_length[:] = rng.standard_normal(data.ten_length.shape)
    expected = numpy_ref.run(model, data)
    with _testing.simulator_only():
        result = transmission.build(model, 4).simulate(data)
    keys = contract.BINDING.writes
    _testing.assert_kernel_fields(SEGMENT, 'actuator', {key: getattr(result, key) for key in keys},
                                  {key: getattr(expected, key) for key in keys})


@pytest.mark.compiled
@pytest.mark.usefixtures('position_stage')
@pytest.mark.parametrize('name', MODELS)
def test_build(name):
    from tests.support import kernel_contract_checks as _testing

    for group in (1, 4):
        assert _testing.check_capacity(SEGMENT, name, group) > 0
    assert _testing.check_compiles(SEGMENT, name) > 0


@pytest.mark.simulator
@pytest.mark.compiled
@pytest.mark.usefixtures('position_stage')
@pytest.mark.parametrize('name', (*MODELS, 'inline'))
def test_compiled_values(name, tmp_path):
    from neuron_sim.actuation.core.transmission import kernel as transmission
    from tests.support import kernel_contract_checks as _testing

    if name == 'inline':
        mjm = mujoco.MjModel.from_xml_string(INLINE)
        model = loader.put_model(mjm)
        states = testing.staged(mjm, testing.states(mjm, 7, 251), 'mj_fwdPosition')
        data = loader.put_data(mjm, states, model, np.float32)
        data.qpos[0, 7:11] = 0
        data.qpos[1:, 7:11] *= -2
    else:
        model, data = _testing.fixture(SEGMENT, name, 7, 251)
    kernel = transmission.build(model)
    expected = numpy_ref.run(model, data)
    want = {key: getattr(expected, key) for key in kernel.writes}
    with _testing.simulator_only():
        simulated = kernel.simulate(data)
    compiler = compiled_support.fresh()
    neff, outputs = compiler.compile_trn2(kernel.function, *next(kernel.batches(data)),
                                         artifacts_dir=str(tmp_path), simulate_compiled=True)
    assert Path(neff).stat().st_size
    compiled = {key: array.reshape((-1, *want[key].shape[1:]))[:7]
                for key, array in zip(kernel.writes, outputs, strict=True)}
    for _level, actual in [('L1', {key: getattr(simulated, key) for key in want}), ('L2', compiled)]:
        _testing.assert_kernel_fields(SEGMENT, name, actual, want)


XML = """<mujoco><worldbody>
  <site name="origin"/><body><joint name="pivot" axis="0 0 1"/>
    <geom size=".1"/><site name="tip" pos=".8 .2 0"/></body>
  <body><joint name="slide" type="slide"/><geom size=".1"/></body>
</worldbody><tendon><fixed name="cable"><joint joint="slide" coef="2"/></fixed></tendon>
<actuator><general site="tip" refsite="origin" gear="0 1 0 0 0 0"/>
  <general tendon="cable" gear="-1.5"/></actuator></mujoco>"""


@pytest.fixture(scope="module")
def packet(tmp_path_factory):
    mjm = mujoco.MjModel.from_xml_string(XML)
    sources = testing.states(mjm, 129, seed=32)
    for index, source in enumerate(sources):
        source.qpos[0] = (0., .65, -.9)[index % 3]
    staged = testing.staged(mjm, sources, "mj_kinematics", "mj_comPos", "mj_tendon")
    inputs = loader.put_data(mjm, staged, loader.put_model(mjm), np.float32)
    reference = testing.staged(mjm, staged, "mj_transmission")
    moments = np.zeros((len(reference), mjm.nu, mjm.nv))
    for dense, row in zip(moments, reference, strict=True):
        mujoco.mju_sparse2dense(dense, row.actuator_moment, row.moment_rownnz, row.moment_rowadr, row.moment_colind)
    path = tmp_path_factory.mktemp("transmission") / "poses.npz"
    np.savez(path, xml=XML, **{name: getattr(inputs, name) for name in BINDING.reads},
             actuator_length=np.stack([row.actuator_length for row in reference]), actuator_moment=moments)
    return path


def compiled(kernel, data, folder):
    compiler = compiled_support.fresh()
    chunks = {name: [] for name in BINDING.writes}
    for index, args in enumerate(kernel.batches(data)):
        neff, tiles = compiler.compile_trn2(kernel.function, *args, artifacts_dir=str(folder / str(index)),
                                            simulate_compiled=True)
        assert Path(neff).stat().st_size > 0
        for name, tile in zip(kernel.output_names, tiles, strict=True):
            assert tile.shape == (128, 1, *getattr(data, name).shape[1:]), name
            chunks[name].append(tile[:, 0])
    return {name: np.concatenate(parts)[:data.nenv] for name, parts in chunks.items()}


@pytest.fixture(scope="module", params=["L1", pytest.param("L2", marks=pytest.mark.compiled)])
def level(request):
    return request.param


def check(actual, reference):
    testing.assert_fields(actual, reference, BINDING.segment, "*", np.float32)


def replay(path, level, nenv, folder):
    from neuron_sim.actuation.core.transmission import kernel as transmission
    from tests.support import kernel_contract_checks as _testing

    with np.load(path, allow_pickle=False) as archive:
        assert set(archive.files) == {"xml", *BINDING.reads, *BINDING.writes}
        model = loader.put_model(mujoco.MjModel.from_xml_string(archive["xml"].item())).cast(np.float32)
        inputs = {name: archive[name][:nenv] for name in BINDING.reads}
        data = loader.make_data(model, nenv, np.float32).replace(**inputs)
        reference = {name: archive[name][:nenv] for name in BINDING.writes}
    kernel = transmission.build(model, G=1)
    if level == "L1":
        with _testing.simulator_only():
            output = kernel.simulate(data)
        actual = {name: getattr(output, name) for name in BINDING.writes}
    else:
        actual = compiled(kernel, data, folder)
    check(actual, reference)
    baseline = numpy_ref.run(model, data)
    _testing.assert_kernel_fields(BINDING.segment, "*", actual, {name: getattr(baseline, name) for name in actual})
    return actual, reference


@pytest.mark.simulator
@pytest.mark.parametrize("nenv", [1, 7])
def test_replay(packet, level, nenv, tmp_path):
    replay(packet, level, nenv, tmp_path)


@pytest.mark.simulator
def test_cross_batch_pose_and_nonzero_moment(packet, level, tmp_path):
    actual, reference = replay(packet, level, 129, tmp_path)
    for name in BINDING.writes:
        wrong = actual[name].copy()
        wrong[[127, 128], 0] = wrong[[128, 127], 0]
        with pytest.raises(AssertionError, match=f"^{name}: "):
            check({**actual, name: wrong}, reference)
    wrong = actual["actuator_moment"].copy()
    assert reference["actuator_moment"][128, 0, 0] != 0
    wrong[128, 0, 0] = 0
    with pytest.raises(AssertionError, match="^actuator_moment: "):
        check({**actual, "actuator_moment": wrong}, reference)
