"""Tendon bias checked against independent MuJoCo velocity/inverse stages, then the kernel against the reference.

The last part replays the tendon-armature increment from a self-contained segment packet.
"""

from dataclasses import fields, replace
from pathlib import Path

import mujoco
import numpy as np
import pytest

import neuron_sim
from neuron_sim.runtime import launcher, loader
from tests.support import fixtures as testing
from neuron_sim.rigid.tendons.tendon_bias.static import tables
from neuron_sim.rigid.tendons.tendon_bias import reference as tendon_bias
from neuron_sim.types import EnableBit
from neuron_sim.rigid.tendons.tendon_bias import static
from neuron_sim.rigid.tendons.tendon_bias import reference as numpy_ref
from neuron_sim.rigid.tendons.tendon_bias.static import BINDING, STAGES
from tests.support import compiled as compiled_support

_SPATIAL = """
<mujoco>
  <option gravity="0 0 0"/>
  <worldbody>
    <site name="anchor" pos="0 0 0"/>
    <site name="anchor2" pos="1 0 1"/>
    <body name="root">
      <freejoint/><geom size=".1"/>
      <site name="root_site" pos=".2 .1 0"/>
      <body pos=".3 0 0">
        <joint name="hinge" range="-30 30"/><geom size=".1"/>
        <site name="child" pos=".2 .1 .1"/>
        <site name="child2" pos=".1 .2 .1"/>
      </body>
      <body pos="0 .3 0">
        <joint type="ball"/><geom size=".1"/>
        <site name="branch" pos=".1 .1 .2"/>
      </body>
    </body>
  </worldbody>
  <tendon>
    <spatial armature="2">
      <site site="anchor"/><site site="root_site"/><site site="child"/>
      <site site="child2"/>
      <pulley divisor="2.5"/>
      <site site="child"/><site site="branch"/>
      <pulley divisor=".4"/>
      <site site="anchor2"/><site site="branch"/>
    </spatial>
    <spatial armature="3"><site site="child"/><site site="branch"/></spatial>
    <spatial><site site="anchor"/><site site="branch"/></spatial>
    <fixed armature="7"><joint joint="hinge" coef="2"/></fixed>
  </tendon>
</mujoco>
"""


def _check(mjm, nenv, dtype, mode="random", inverse=False):
    sources = testing.states(mjm, nenv, seed=274)
    expected, rne_forces = [], []
    rng = np.random.default_rng(619)
    for source in sources:
        mujoco.mj_integratePos(mjm, source.qpos, rng.normal(size=mjm.nv), .2)
        if mode == "keyframe":
            mujoco.mj_resetDataKeyframe(mjm, source, 0)
        elif mode == "zero":
            source.qvel[:] = 0
        elif mode == "coincident":
            mujoco.mj_resetData(mjm, source)
            source.qvel[:] = rng.normal(size=mjm.nv)
        elif mode == "limit":
            joint = mujoco.mj_name2id(mjm, mujoco.mjtObj.mjOBJ_JOINT, "hinge")
            source.qpos[mjm.jnt_qposadr[joint]] = mjm.jnt_range[joint, 1]
        mujoco.mj_fwdPosition(mjm, source)
        mujoco.mj_comVel(mjm, source)
        force = np.empty(mjm.nv)
        mujoco.mj_rne(mjm, source, 0, force)
        rne_forces.append(force)
        mujoco.mj_fwdVelocity(mjm, source)
        if inverse:
            source.qacc[:] = rng.normal(size=mjm.nv)
            mujoco.mj_inverse(mjm, source)
            mass = np.empty((mjm.nv, mjm.nv))
            mujoco.mj_fullM(mjm, source, mass)
            expected.append(source.qfrc_inverse - mass @ source.qacc
                            + source.qfrc_passive + source.qfrc_constraint)
        else:
            expected.append(source.qfrc_bias.copy())
    model = loader.put_model(mjm).cast(dtype)
    data = loader.put_data(mjm, sources, model, dtype=dtype)
    if nenv:
        data = data.replace(qfrc_bias=np.asarray(rne_forces, dtype=dtype))
    snapshot = {field.name: getattr(data, field.name).copy() for field in fields(data)
                if field.name not in ("nenv", "dtype")}
    output = launcher.run_segment(model, data, "tendon_bias", device="reference")
    for name, original in snapshot.items():
        np.testing.assert_array_equal(getattr(data, name), original, err_msg=name)
        if name != "qfrc_bias":
            assert getattr(output, name) is getattr(data, name)
    reference = np.asarray(expected).reshape(nenv, mjm.nv)
    testing.assert_fields({"qfrc_bias": output.qfrc_bias}, {"qfrc_bias": reference},
                          "tendon_bias", dtype=dtype)
    assert output.qfrc_bias.dtype == dtype
    return model, data, output


@pytest.mark.parametrize("dtype", [np.float64, np.float32])
@pytest.mark.parametrize("jacobian", [mujoco.mjtJacobian.mjJAC_DENSE, mujoco.mjtJacobian.mjJAC_SPARSE])
@pytest.mark.parametrize("mode", ["keyframe", "random", "zero"])
def test_tendon_armature(dtype, jacobian, mode):
    mjm = testing.model("tendon/armature.xml")
    mjm.opt.jacobian = jacobian
    _check(mjm, 3, dtype, mode)


@pytest.mark.parametrize("dtype", [np.float64, np.float32])
def test_inverse_tendon_armature(dtype):
    _check(testing.model("tendon/armature.xml"), 5, dtype, inverse=True)


@pytest.mark.parametrize("dtype", [np.float64, np.float32])
@pytest.mark.parametrize("nenv", [0, 1, 129])
@pytest.mark.parametrize("sparse", [False, True])
def test_pulley_branched_free_ball_and_fixed(dtype, nenv, sparse):
    mjm = mujoco.MjModel.from_xml_string(_SPATIAL)
    mjm.opt.jacobian = int(sparse)
    model, data, _ = _check(mjm, nenv, dtype, "limit")
    cached = tables(model)
    assert tables(model) is cached
    assert all(not array.flags.writeable for array in cached)
    derivative = tendon_bias.tendon_dot(model, data)
    np.testing.assert_array_equal(derivative[:, 2:], 0)


@pytest.mark.parametrize("dtype", [np.float64, np.float32])
def test_coincident_sites(dtype):
    mjm = mujoco.MjModel.from_xml_string(_SPATIAL.replace('pos=".2 .1 0"', 'pos="0 0 0"'))
    _check(mjm, 3, dtype, "coincident")


@pytest.mark.parametrize("dtype", [np.float64, np.float32])
@pytest.mark.parametrize("kind", ["no_tendons", "no_armature", "fixed"])
def test_no_spatial_armature(dtype, kind):
    mjm = testing.model("pendula") if kind == "no_tendons" else mujoco.MjModel.from_xml_string(_SPATIAL)
    if kind != "no_tendons":
        mjm.tendon_armature[:] = 0
        if kind == "fixed":
            mjm.tendon_armature[-1] = 7
    _, data, output = _check(mjm, 3, dtype)
    np.testing.assert_array_equal(output.qfrc_bias, data.qfrc_bias)
    if kind != "fixed":
        assert output is data


def test_geom_wrapping_rejected_only_with_armature():
    mjm = mujoco.MjModel.from_xml_string("""
    <mujoco><worldbody><geom name="sphere" size=".2"/>
      <site name="a" pos="-1 0 0"/><body pos="1 0 0"><joint type="slide"/>
      <geom size=".1"/><site name="b"/></body></worldbody>
      <tendon><spatial><site site="a"/><geom geom="sphere"/><site site="b"/></spatial></tendon>
    </mujoco>""")
    model = loader.put_model(mjm)
    data = loader.make_data(model, 1)
    assert tendon_bias.run(model, data) is data
    mjm.tendon_armature[:] = 1
    model = loader.put_model(mjm)
    with pytest.raises(NotImplementedError, match="geom wrapping"):
        tendon_bias.run(model, data)


def test_sleep_rejected():
    model = loader.put_model(testing.model("tendon/armature.xml"))
    model = replace(model, opt=replace(model.opt, enableflags=EnableBit.SLEEP))
    with pytest.raises(NotImplementedError, match="SLEEP"):
        tendon_bias.run(model, loader.make_data(model, 1))


def test_actuator_tendon_armature_rejected():
    mjm = mujoco.MjModel.from_xml_string(_SPATIAL.replace(
        '<spatial armature="3">', '<spatial name="driven" armature="3">'
    ).replace('</mujoco>', '<actuator><motor tendon="driven" armature="2"/></actuator></mujoco>'))
    with pytest.raises(NotImplementedError, match="actuator_armature"):
        loader.put_model(mjm)
    mjm.actuator_armature[:] = 0
    model = loader.put_model(mjm)
    model = replace(model, arrays={**model.arrays, "actuator_armature": np.full_like(model.actuator_armature, 2)})
    with pytest.raises(NotImplementedError, match="actuator armature"):
        tendon_bias.run(model, loader.make_data(model, 1))


def test_reference_binding():
    assert tendon_bias.BINDING.segment == "tendon_bias"
    assert tendon_bias.BINDING.reads == (
        "qfrc_bias", "qvel", "ten_J", "cvel", "cdof", "cdof_dot", "site_xpos", "subtree_com"
    )
    assert tendon_bias.BINDING.writes == ("qfrc_bias",)


SEGMENT = 'tendon_bias'
ACTIVE = 'tendon/armature.xml'
INACTIVE = tuple(f'tendon/{name}.xml' for name in (
    'fixed', 'fixed_site', 'fixed_site_wrap', 'no_tendon', 'pulley_fixed_site_wrap', 'pulley_site',
    'pulley_site_wrap', 'pulley_wrap', 'site', 'site_wrap', 'tendon', 'wrap_sidesite'))


@pytest.mark.simulator
def test_kernel_binding():
    from neuron_sim.rigid.tendons.tendon_bias import kernel as tendon_bias

    assert tendon_bias.BINDING is numpy_ref.BINDING is static.BINDING


@pytest.mark.simulator
@pytest.mark.parametrize('nenv,group', [(1, 1), (7, 4), (129, 1)])
def test_against_reference(nenv, group):
    from tests.support import kernel_contract_checks as _testing

    _testing.check_against_reference(SEGMENT, ACTIVE, nenv, group, 73)


@pytest.mark.simulator
def test_padding():
    from tests.support import kernel_contract_checks as _testing

    _testing.check_padding(SEGMENT, ACTIVE)


@pytest.mark.simulator
@pytest.mark.parametrize('group', [1, 4])
def test_capacity(group):
    from tests.support import kernel_contract_checks as _testing

    assert _testing.check_capacity(SEGMENT, ACTIVE, group) > 0


@pytest.mark.simulator
@pytest.mark.parametrize('name', INACTIVE)
def test_empty(name):
    from tests.support import kernel_contract_checks as _testing
    from neuron_sim.rigid.tendons.tendon_bias import kernel as tendon_bias

    model, data = _testing.fixture(SEGMENT, name, 7, 71)
    data.qfrc_bias[:] = np.random.default_rng(19).normal(size=data.qfrc_bias.shape)
    for group in (1, 4):
        kernel = tendon_bias.build(model, group)
        assert (kernel.reads, kernel.writes) == (static.BINDING.reads, static.BINDING.writes)
        assert not any(kernel.instructions.values()) and kernel.sbuf_peak == 0
        with _testing.simulator_only():
            result = kernel.simulate(data)
        np.testing.assert_array_equal(result.qfrc_bias, data.qfrc_bias)


@pytest.mark.compiled
@pytest.mark.parametrize('name', [ACTIVE, 'tendon/no_tendon.xml'])
def test_compiles(name):
    from tests.support import kernel_contract_checks as _testing

    assert _testing.check_compiles(SEGMENT, name) > 0


@pytest.mark.simulator
def test_no_dofs():
    from tests.support import kernel_contract_checks as _testing
    from neuron_sim.rigid.tendons.tendon_bias import kernel as tendon_bias

    model = loader.put_model(mujoco.MjModel.from_xml_string('<mujoco/>'))
    data = loader.make_data(model, 1, dtype=np.float32)
    kernel = tendon_bias.build(model)
    assert not any(kernel.instructions.values())
    with _testing.simulator_only(launch=False):  # nv = 0: qfrc_bias is empty, no work
        result = kernel.simulate(data)
    np.testing.assert_array_equal(result.qfrc_bias, data.qfrc_bias)


@pytest.mark.compiled
def test_compiled_program(tmp_path):
    from tests.support import kernel_contract_checks as _testing
    from neuron_sim.rigid.tendons.tendon_bias import kernel as tendon_bias

    mjm = testing.model(ACTIVE)
    states = testing.staged(mjm, testing.states(mjm, 7, 71), *static.STAGES)
    for state in states:
        mujoco.mj_rne(mjm, state, 0, state.qfrc_bias)
    model = loader.put_model(mjm).cast(np.float32)
    data = loader.put_data(mjm, states, model, np.float32)
    original = data.qfrc_bias.copy()
    expected = numpy_ref.run(model, data).qfrc_bias
    assert np.any(expected != original)
    kernel = tendon_bias.build(model)
    compiler = compiled_support.fresh()
    neff, compiled = compiler.compile_trn2(kernel.function, *next(kernel.batches(data)),
                                           artifacts_dir=str(tmp_path), simulate_compiled=True)
    assert Path(neff).stat().st_size > 0
    with _testing.simulator_only():
        simulated = kernel.simulate(data).qfrc_bias
    for _label, actual in [('L1', simulated), ('L2', compiled[:7, 0])]:
        _testing.assert_kernel_fields(SEGMENT, ACTIVE, {'qfrc_bias': actual}, {'qfrc_bias': expected})
    np.testing.assert_array_equal(original, data.qfrc_bias)


@pytest.mark.simulator
def test_moving_endpoints_and_pulley():
    from tests.support import kernel_contract_checks as _testing
    from neuron_sim.rigid.tendons.tendon_bias import kernel as tendon_bias

    mjm = mujoco.MjModel.from_xml_string('''<mujoco><worldbody><site name="anchor"/>
      <body><freejoint/><geom size=".1"/><site name="first" pos=".1 .3 .2"/>
      <body pos=".2 0 0"><joint type="ball"/><geom size=".1"/>
      <site name="last" pos=".2 -.3 .1"/></body></body></worldbody><tendon><spatial armature="2">
      <site site="anchor"/><site site="first"/><pulley divisor="3"/>
      <site site="first"/><site site="last"/></spatial></tendon></mujoco>''')
    states = testing.staged(mjm, testing.states(mjm, 7, 34), *static.STAGES)
    model = loader.put_model(mjm).cast(np.float32)
    data = loader.put_data(mjm, states, model, np.float32)
    data.site_xpos[0] = 0
    expected = numpy_ref.run(model, data).qfrc_bias
    with _testing.simulator_only():
        actual = tendon_bias.build(model).simulate(data).qfrc_bias
    _testing.assert_kernel_fields(SEGMENT, '*', {'qfrc_bias': actual}, {'qfrc_bias': expected})


MODEL = 'tendon/armature.xml'


@pytest.fixture(scope='module')
def packet(tmp_path_factory):
    xml = neuron_sim.asset(MODEL).read_text()
    mjm = mujoco.MjModel.from_xml_string(xml)
    model = loader.put_model(mjm).cast(np.float32)
    sources = []
    for speed in (0, 1, 2):
        state = mujoco.MjData(mjm)
        mujoco.mj_resetDataKeyframe(mjm, state, 0)
        state.qvel[:] *= speed
        sources.append(state)
    sources = testing.staged(mjm, sources, *STAGES)
    for state in sources:
        mujoco.mj_rne(mjm, state, 0, state.qfrc_bias)
    rows = np.arange(129) % len(sources)
    data = loader.put_data(mjm, [sources[index] for index in rows], model, np.float32)
    inputs = {name: getattr(data, name).copy() for name in BINDING.reads}
    reference = numpy_ref.run(model, data)
    expected = {name: getattr(reference, name) for name in BINDING.writes}
    staged = testing.staged(mjm, sources, 'mj_fwdVelocity')
    testing.assert_fields(expected, {name: np.stack([getattr(state, name) for state in staged])[rows]
                                     for name in BINDING.writes}, BINDING.segment, MODEL, np.float32)
    delta = expected['qfrc_bias'] - inputs['qfrc_bias']
    assert not delta[rows == 0].any()
    assert delta[rows != 0].any(axis=1).all()
    assert not np.array_equal(delta[127], delta[128])
    path = tmp_path_factory.mktemp('tendon_bias') / 'packet.npz'
    np.savez_compressed(path, xml=xml, **inputs, **{f'expected_{name}': value for name, value in expected.items()})
    return path


def restore(path, nenv):
    from neuron_sim.rigid.tendons.tendon_bias import kernel as tendon_bias

    with np.load(path, allow_pickle=False) as archive:
        model = loader.put_model(mujoco.MjModel.from_xml_string(archive['xml'].item())).cast(np.float32)
        inputs = {name: archive[name][:nenv] for name in BINDING.reads}
        expected = {name: archive[f'expected_{name}'][:nenv] for name in BINDING.writes}
    data = loader.make_data(model, nenv, np.float32)
    for name, value in (*inputs.items(), *expected.items()):
        assert value.dtype == np.float32 and value.shape == getattr(data, name).shape, name
    return tendon_bias.build(model, G=1), data.replace(**inputs), expected


def compiled(kernel, data, folder):
    compile_trn2 = compiled_support.namespace()['compile_trn2']
    chunks = []
    for index, args in enumerate(kernel.batches(data)):
        neff, tile = compile_trn2(kernel.function, *args, artifacts_dir=str(folder / f'batch{index}'),
                                  simulate_compiled=True)
        assert Path(neff).stat().st_size > 0
        assert tile.shape == (128, 1, data.qfrc_bias.shape[1]) and tile.dtype == np.float32
        chunks.append(tile[:, 0])
    assert len(chunks) == (data.nenv + 127) // 128
    return {'qfrc_bias': np.concatenate(chunks)[:data.nenv]}


def check(actual, expected):
    from tests.support import kernel_contract_checks as _testing

    _testing.assert_kernel_fields(BINDING.segment, MODEL, actual, expected)


@pytest.mark.parametrize(('backend', 'nenv'), [pytest.param('nki', 1, marks=pytest.mark.simulator),
                                               pytest.param('nki', 7, marks=pytest.mark.simulator),
                                               pytest.param('nki', 129, marks=pytest.mark.simulator),
                                               pytest.param('compiled', 129, marks=pytest.mark.compiled)])
def test_replay(packet, backend, nenv, tmp_path):
    from tests.support import kernel_contract_checks as _testing

    kernel, data, expected = restore(packet, nenv)
    assert kernel.reads == BINDING.reads and kernel.writes == BINDING.writes == ('qfrc_bias',)
    if backend == 'compiled':
        actual = compiled(kernel, data, tmp_path)
    else:
        with _testing.simulator_only():
            output = kernel.simulate(data)
        actual = {name: getattr(output, name) for name in kernel.writes}
    check(actual, expected)


@pytest.mark.simulator
@pytest.mark.parametrize('fault', ['drop_increment', 'swap_boundary'])
def test_reject_corruption(packet, fault):
    from tests.support import kernel_contract_checks as _testing

    kernel, data, expected = restore(packet, 129)
    with _testing.simulator_only():
        output = kernel.simulate(data).qfrc_bias.copy()
    check({'qfrc_bias': output}, expected)
    if fault == 'drop_increment':
        output[127] = data.qfrc_bias[127]
    else:
        output[[127, 128]] = output[[128, 127]]
    with pytest.raises(AssertionError, match='^qfrc_bias:'):
        check({'qfrc_bias': output}, expected)
