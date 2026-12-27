# Copyright 2023 DeepMind Technologies Limited
# Adapted from https://github.com/google-deepmind/mujoco; upstream terms apply to the original portions.
# Upstream files: mjx/mujoco/mjx/_src/forward_test.py (MuJoCo 4.1.0).
# Changes: JAX -> NumPy, batched arrays.
"""Independent MuJoCo C references for batched scalar actuation, then the kernel against the reference.

The last part replays frozen non-muscle actuation packets in the NKI simulator and as a trn2 compiled program.
"""

from dataclasses import fields as dataclass_fields
from pathlib import Path

import mujoco
import numpy as np
import pytest

import neuron_sim
from neuron_sim.actuation.core.actuation import reference as actuation
from neuron_sim.actuation.core.actuation import reference as numpy_ref
from neuron_sim.actuation.core.actuation import static as contract
from neuron_sim.actuation.core.actuation.static import BINDING, tables
from neuron_sim.runtime import launcher, layout, loader
from neuron_sim.types import DisableBit
from tests.support import compiled as compiled_support
from tests.support import fixtures as testing

DTYPES = (np.float64, np.float32)


@pytest.fixture
def captured_warnings():
    previous = mujoco.get_mju_user_warning()
    messages = []
    mujoco.set_mju_user_warning(messages.append)
    try:
        yield messages
    finally:
        mujoco.set_mju_user_warning(previous)


def check(mjm, sources, dtype):
    expected = testing.staged(mjm, sources, "mj_fwdActuation")
    m = loader.put_model(mjm).cast(dtype)
    d = loader.put_data(mjm, sources, m, dtype)
    snapshot = {field.name: getattr(d, field.name).copy() for field in dataclass_fields(d)
                if isinstance(getattr(d, field.name), np.ndarray)}
    result = launcher.run_segment(m, d, "actuation", device="reference")
    assert result is not d
    for name, value in snapshot.items():
        np.testing.assert_array_equal(getattr(d, name), value, err_msg=name)
    got = {name: getattr(result, name) for name in actuation.BINDING.writes}
    want = {name: np.stack([getattr(source, name) for source in expected]) for name in got}
    testing.assert_fields(got, want, "actuation", dtype=dtype)
    for name, value in snapshot.items():
        if name not in actuation.BINDING.writes:
            np.testing.assert_array_equal(getattr(result, name), value, err_msg=name)
    assert tables(m) is tables(m)
    return result


def stage(mjm, nenv):
    return testing.staged(mjm, testing.states(mjm, nenv, seed=29), "mj_fwdPosition", "mj_fwdVelocity")


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("nenv", (1, 7, 129))
@pytest.mark.parametrize("name", ("actuator/general_dyntype.xml", "actuator/tendon_force_clamp.xml"))
def test_actuator(dtype, nenv, name):
    mjm = testing.model(name)
    sources = stage(mjm, nenv)
    for source in sources:
        source.ctrl *= 1.5
        source.act *= 0.5
        source.act_dot[:] = 123
        source.actuator_force[:] = 123
        source.qfrc_actuator[:] = 123
    check(mjm, sources, dtype)


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("control", (
    [1, 1, 1, -4, 1, -20, 5, -5],
    [0, 0, 0, 0, 0, 0, 0, 0],
    [1, 2, -3, 4, 2, 20, 3, 1],
))
def test_tendon_force_clamp(dtype, control):
    mjm = testing.model("actuator/tendon_force_clamp.xml")
    sources = stage(mjm, 3)
    for source in sources:
        source.ctrl[:] = control
    result = check(mjm, sources, dtype)
    if control == [1, 1, 1, -4, 1, -20, 5, -5]:
        testing.assert_fields({"actuator_force": result.actuator_force},
                              {"actuator_force": np.tile([1, 1, 1, -4 / 3, 1 / 3, -10, 5, -5], (3, 1))},
                              "actuation", dtype=dtype)


@pytest.mark.parametrize("dtype", DTYPES)
def test_tendon_then_actuator_then_joint_clamping(dtype):
    mjm = testing.model("actuator/tendon_force_clamp.xml")
    mjm.actuator_forcelimited[3:6] = True
    mjm.actuator_forcerange[3:6] = [-0.5, 0.5]
    mjm.jnt_actfrclimited[:] = True
    mjm.jnt_actfrcrange[:] = [-0.02, 0.02]
    sources = stage(mjm, 3)
    for source in sources:
        source.ctrl[:] = [1, 1, 1, -4, 1, -20, 5, -5]
    check(mjm, sources, dtype)


@pytest.mark.parametrize("dtype", DTYPES)
def test_rotational_setpoint_wrapping(dtype):
    mjm = mujoco.MjModel.from_xml_string("""
    <mujoco><worldbody><body><joint name="ball" type="ball"/>
      <geom size=".1"/><site name="s1"/></body><site name="s0"/></worldbody>
      <actuator><position joint="ball" kp="100" gear="1.5 0 0"/>
      <general site="s1" refsite="s0" gainprm="50" biastype="affine"
        biasprm="0 -50 0" gear="0 0 0 1.2 0 0"/>
      <general joint="ball" dyntype="integrator" gainprm="40"
        biastype="affine" biasprm="0 -40 0" gear="2 0 0"/></actuator></mujoco>
    """)
    sources = stage(mjm, 5)
    for source in sources:
        source.ctrl[:] = [10, -15, 8]
        source.act[:] = 12
    check(mjm, sources, dtype)


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("dyntype", ("filter", "filterexact"))
@pytest.mark.parametrize("early", ("false", "true"))
def test_filtered_rotational_setpoint_wrapping(dtype, dyntype, early):
    mjm = mujoco.MjModel.from_xml_string(f"""
    <mujoco><worldbody><body><joint name="ball" type="ball"/><geom size=".1"/>
      </body></worldbody><actuator><general joint="ball" gear="0 0 1"
      dyntype="{dyntype}" dynprm="0.1" actearly="{early}" gainprm="1"
      biastype="affine" biasprm="0 -1 0"/></actuator></mujoco>
    """)
    sources = stage(mjm, 3)
    for source in sources:
        source.qpos[:] = [np.cos(1.5), 0, 0, np.sin(1.5)]
        source.act[:] = 3
        source.ctrl[:] = -3
    sources = testing.staged(mjm, sources, "mj_fwdPosition", "mj_fwdVelocity")
    check(mjm, sources, dtype)


def scalar_model(dyntype="none", early="false", tau=0.1):
    return mujoco.MjModel.from_xml_string(f"""
    <mujoco><worldbody><body gravcomp="1"><joint name="joint" type="slide"
      axis="0 0 1" actuatorgravcomp="true" actuatorfrcrange="-9 9"/>
      <geom size=".1"/></body></worldbody><actuator><general joint="joint"
      dyntype="{dyntype}" dynprm="{tau}" actearly="{early}"
      gaintype="affine" gainprm="2 .4 .3" biastype="affine" biasprm=".2 -.7 -.1"
      ctrllimited="true" ctrlrange="-1 1" forcelimited="true" forcerange="-12 12"
      actlimited="{'false' if dyntype == 'none' else 'true'}" actrange="-.3 .3"/>
      </actuator></mujoco>""")


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("dyntype", ("none", "integrator", "filter", "filterexact"))
@pytest.mark.parametrize("disable", (0, DisableBit.CLAMPCTRL, DisableBit.ACTUATION, DisableBit.GRAVITY))
def test_limits_disableflags_and_actearly(dtype, dyntype, disable):
    mjm = scalar_model(dyntype, "true")
    mjm.opt.disableflags |= int(disable)
    sources = stage(mjm, 7)
    for index, source in enumerate(sources):
        source.ctrl[:] = [-20, -1, 0, 1, 20, -0.3, 0.3][index]
        source.act[:] = 0.29 if index % 2 else -0.29
        source.act_dot[:] = 71
    check(mjm, sources, dtype)


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("dyntype", ("filter", "filterexact"))
@pytest.mark.parametrize("tau", (0, 1e-16, 0.1))
def test_filter_minimum_time_constant(dtype, dyntype, tau):
    mjm = scalar_model(dyntype, "true", tau)
    check(mjm, stage(mjm, 3), dtype)


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("bad_control", (np.nan, np.inf, 1e11))
def test_bad_controls_zero_entire_environment(dtype, bad_control, captured_warnings):
    mjm = testing.model("actuator/general_dyntype.xml")
    sources = stage(mjm, 3)
    sources[1].ctrl[0] = bad_control
    check(mjm, sources, dtype)
    assert len(captured_warnings) == 1
    assert "CTRL" in captured_warnings[0]


@pytest.mark.parametrize("dtype", DTYPES)
def test_disabled_actuator_groups(dtype):
    mjm = scalar_model("filterexact", "true")
    mjm.actuator_group[:] = 2
    mjm.opt.disableactuator = 1 << 2
    check(mjm, stage(mjm, 5), dtype)


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("gravity", ("disabled", "zero"))
def test_gravity_guard_ignores_stale_compensation(dtype, gravity):
    mjm = scalar_model()
    if gravity == "disabled":
        mjm.opt.disableflags |= int(DisableBit.GRAVITY)
    else:
        mjm.opt.gravity[:] = 0
    sources = stage(mjm, 3)
    for source in sources:
        source.qfrc_gravcomp[:] = 17
    check(mjm, sources, dtype)


@pytest.mark.parametrize("dtype", DTYPES)
def test_no_actuators(dtype):
    mjm = mujoco.MjModel.from_xml_string("""
    <mujoco><worldbody><body><joint/><geom size=".1"/></body></worldbody></mujoco>
    """)
    check(mjm, stage(mjm, 1), dtype)


def test_direct_run_casts_model_to_data_dtype():
    mjm = testing.model("actuator/general_dyntype.xml")
    sources = stage(mjm, 7)
    expected = testing.staged(mjm, sources, "mj_fwdActuation")
    m = loader.put_model(mjm)
    d = loader.put_data(mjm, sources, m, np.float32)
    result = actuation.run(m, d)
    testing.assert_fields(
        {name: getattr(result, name) for name in actuation.BINDING.writes},
        {name: np.stack([getattr(source, name) for source in expected]) for name in actuation.BINDING.writes},
        "actuation", dtype=np.float32,
    )


def limited_model(name, limits=True):
    """A model with tendon, actuator and joint force limits (``tendon``) or with gravity compensation,
    actuator and joint force limits (``gravcomp``); ``limits=False`` clears every force limit."""
    if name == "tendon":
        mjm = testing.model("actuator/tendon_force_clamp.xml")
        mjm.actuator_forcelimited[3:6] = True
        mjm.actuator_forcerange[3:6] = [-0.5, 0.5]
        mjm.jnt_actfrclimited[:] = True
        mjm.jnt_actfrcrange[:] = [-0.02, 0.02]
    else:
        mjm = scalar_model("filter", "true")
    if not limits:
        mjm.actuator_forcelimited[:] = False
        mjm.tendon_actfrclimited[:] = False
        mjm.jnt_actfrclimited[:] = False
    return mjm


LIMITED_CONTROLS = {"tendon": [[1, 1, 1, -4, 1, -20, 5, -5]] * 3, "gravcomp": [[-20], [20], [0.3]]}


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("name", ("tendon", "gravcomp"))
def test_transmit_with_forcerange_matches_run(dtype, name):
    """``transmit(forcerange=True)`` of the force before any limit is exactly ``run``'s force and load."""
    mjm, free = limited_model(name), limited_model(name, limits=False)
    sources = stage(mjm, 3)
    for source, ctrl in zip(sources, LIMITED_CONTROLS[name], strict=True):
        source.ctrl[:] = ctrl
    m = loader.put_model(mjm).cast(dtype)
    d = loader.put_data(mjm, sources, m, dtype)
    expected = actuation.run(m, d)
    raw = actuation.run(loader.put_model(free).cast(dtype), d).actuator_force
    before = raw.copy()
    force, qfrc = actuation.transmit(m, d, raw, forcerange=True)
    np.testing.assert_array_equal(raw, before)
    np.testing.assert_array_equal(force, expected.actuator_force)
    np.testing.assert_array_equal(qfrc, expected.qfrc_actuator)
    np.testing.assert_array_equal(actuation.transmit(m, d, raw, d.actuator_moment, forcerange=True)[1], qfrc)
    if name == "tendon":
        unclipped, _ = actuation.transmit(m, d, raw)
        np.testing.assert_allclose(unclipped[:, 3], -4 / 3, rtol=1e-6)
        np.testing.assert_array_equal(force[:, 3], -0.5)
    else:
        assert np.all(d.qfrc_gravcomp != 0)


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("mixed", (False, True), ids=("muscle", "mixed"))
def test_muscle_actuation(dtype, mixed):
    before = '<motor joint="slide" gear="-2"/>' if mixed else ''
    after = '''
      <general joint="slide" dyntype="filter" dynprm=".1" gaintype="muscle"
        gainprm=".75 1.25 12 200 .5 1.6 1.5 1.3 1.2" lengthrange="0 1"/>
      <general joint="slide" dyntype="muscle" dynprm=".02 .04" biastype="muscle"
        biasprm=".75 1.25 8 200 .5 1.6 1.5 1.3 1.2" lengthrange="0 1"/>
    ''' if mixed else ''
    mjm = mujoco.MjModel.from_xml_string(f"""
    <mujoco><worldbody><body><joint name="slide" type="slide"/><geom size=".1"/>
    </body></worldbody><actuator>{before}
      <muscle name="pull" joint="slide" lengthrange="0 1" force="10"/>{after}
    </actuator></mujoco>""")
    pull = mjm.actuator("pull").id
    mjm.actuator_actearly[pull] = mixed
    sources = testing.states(mjm, 5, seed=29)
    for index, source in enumerate(sources):
        source.qpos[:] = .4 + .12 * index
        source.qvel[:] = -.3 + .16 * index
        source.act[mjm.actuator_actadr[pull]] = .2 + .1 * index
        source.ctrl[mjm.actuator_ctrladr[pull]] = .75
    sources = testing.staged(mjm, sources, "mj_fwdPosition", "mj_fwdVelocity")
    result = check(mjm, sources, dtype)
    assert np.all(result.act_dot[:, mjm.actuator_actadr[pull]] != 0)
    assert np.all(result.actuator_force != 0)


def test_put_model_rejects_pid():
    mjm = mujoco.MjModel.from_xml_string("""
    <mujoco><worldbody><body><joint name="joint"/><geom size=".1"/></body></worldbody>
      <actuator><pid joint="joint" kp="2" ki="1" kv=".5"/></actuator></mujoco>""")
    with pytest.raises(NotImplementedError, match="PID"):
        loader.put_model(mjm)


@pytest.mark.parametrize("dtype", DTYPES)
def test_rotational_muscle_activation_is_not_a_setpoint(dtype):
    mjm = mujoco.MjModel.from_xml_string("""
    <mujoco><worldbody><body><joint name="ball" type="ball"/><geom size=".1"/></body></worldbody>
      <actuator><general joint="ball" gear="0 0 1" dyntype="muscle" dynprm=".01 .04"
        gainprm="2" biastype="affine" biasprm="0 -2 0"/></actuator></mujoco>""")
    sources = testing.states(mjm, 3)
    for source in sources:
        source.qpos[:] = [np.cos(1.5), 0, 0, -np.sin(1.5)]
        source.act[:] = .8
    check(mjm, testing.staged(mjm, sources, "mj_fwdPosition", "mj_fwdVelocity"), dtype)


@pytest.mark.parametrize("dtype", DTYPES)
def test_wrap_half_away_from_zero(dtype):
    u = np.array([1, -1, 3, -3, 8, -8], dtype=dtype)
    result = actuation._wrap_setpoint(u, np.zeros_like(u), np.array(2, dtype=dtype))
    np.testing.assert_array_equal(result, [-1, 1, -1, 1, 0, 0])
    assert result.dtype == dtype


MODELS = ("pendula", "humanoid", "arm", "quadruped", "actuator/general_dyntype.xml", "actuator/tendon_force_clamp.xml")


def _stage(mjm, size):
    return testing.staged(mjm, testing.states(mjm, size, 23), "mj_fwdPosition", "mj_fwdVelocity")


def _data(mjm, sources):
    model = loader.put_model(mjm)
    return model, loader.put_data(mjm, sources, model, np.float32)


def _fields(data):
    return {name: getattr(data, name) for name in contract.BINDING.writes}


def _compare(mjm, sources, name="*", launch=True):
    """``launch=False``: every written field is empty (no actuators and no dofs), so nothing launches."""
    from tests.support import kernel_contract_checks as _testing

    model, data = _data(mjm, sources)
    with _testing.simulator_only(launch):
        actual = launcher.run_segment(model, data, "actuation", device="sim")
    _testing.assert_kernel_fields("actuation", name, _fields(actual), _fields(numpy_ref.run(model, data)))
    references = testing.staged(mjm, sources, "mj_fwdActuation")
    testing.assert_fields(_fields(actual), {key: np.stack([getattr(ref, key) for ref in references])
                                           for key in _fields(actual)}, "actuation", name, np.float32)
    return actual


@pytest.mark.simulator
def test_binding():
    from neuron_sim.actuation.core.actuation import kernel as actuation

    assert contract.BINDING is numpy_ref.BINDING is actuation.BINDING
    assert contract.BINDING.reads[-1] == "act_dot"


@pytest.mark.simulator
@pytest.mark.parametrize("disabled", [True, False])
def test_old_derivative(disabled):
    mjm = mujoco.MjModel.from_xml_string('''<mujoco><worldbody><body><joint name="j"/><geom size=".1"/>
        </body></worldbody><actuator><general joint="j" dyntype="integrator"/></actuator></mujoco>''')
    if disabled:
        mjm.opt.disableflags |= int(DisableBit.ACTUATION)
    sources = _stage(mjm, 1)
    sources = testing.staged(mjm, sources * 2)
    for source, old in zip(sources, (17, 71), strict=True):
        source.ctrl[:] = 3
        source.act[:] = 2
        source.act_dot[:] = old
        source.actuator_force[:] = source.qfrc_actuator[:] = 9
    actual = _compare(mjm, sources)
    np.testing.assert_array_equal(actual.act_dot[:, 0], [17, 71] if disabled else [3, 3])
    for force in (actual.actuator_force, actual.qfrc_actuator):
        np.testing.assert_array_equal(force, np.full((2, 1), 0 if disabled else 2))


@pytest.mark.simulator
@pytest.mark.parametrize("name", MODELS)
@pytest.mark.parametrize("size,group", [(1, 1), (7, 4), (129, 1)])
def test_numerics_and_padding(name, size, group):
    from neuron_sim.actuation.core.actuation import kernel as actuation
    from tests.support import kernel_contract_checks as _testing

    mjm = testing.model(name)
    model, data = _data(mjm, _stage(mjm, size))
    kernel = actuation.build(model, group)
    with _testing.simulator_only():
        actual = kernel.simulate(data)
    _testing.assert_kernel_fields("actuation", name, _fields(actual), _fields(numpy_ref.run(model, data)))
    padded, valid = layout.pad(data, group)
    for key in kernel.reads:
        getattr(padded, key)[~valid] = 37
    changed = kernel.simulate(padded)
    for key, correct in _fields(actual).items():
        np.testing.assert_array_equal(getattr(changed, key)[valid], correct)


@pytest.mark.compiled
@pytest.mark.parametrize("name", MODELS)
@pytest.mark.parametrize("group", (1, 4))
def test_compiled(name, group, tmp_path):
    from neuron_sim.actuation.core.actuation import kernel as actuation
    from neuron_sim.runtime import conv as _conv
    from tests.support import kernel_contract_checks as _testing

    compiler = compiled_support.fresh()
    mjm = testing.model(name)
    model, data = _data(mjm, _stage(mjm, 7))
    kernel = actuation.build(model, group)
    assert 0 < kernel.sbuf_peak <= _conv.CAPACITY
    neff, results = compiler.compile_trn2(kernel.function, *next(kernel.batches(data)), artifacts_dir=str(tmp_path),
                                         simulate_compiled=True)
    assert Path(neff).stat().st_size > 0
    got = {key: array.reshape(128 * group, -1)[:7] for key, array in zip(kernel.output_names, results, strict=True)}
    expected = numpy_ref.run(model, data)
    _testing.assert_kernel_fields("actuation", name, got, {key: getattr(expected, key) for key in got})


@pytest.mark.simulator
def test_tendon_clamp_and_zero_total():
    mjm = testing.model(MODELS[-1])
    sources = _stage(mjm, 2)
    sources[0].ctrl[:] = [1, 1, 1, -4, 1, -20, 5, -5]
    sources[1].ctrl[:] = 0
    actual = _compare(mjm, sources)
    np.testing.assert_allclose(actual.actuator_force[0], [1, 1, 1, -4/3, 1/3, -10, 5, -5])
    np.testing.assert_array_equal(actual.actuator_force[1], 0)


@pytest.mark.simulator
@pytest.mark.parametrize("disable", (False, True))
def test_clampctrl(disable):
    mjm = testing.model(MODELS[-2])
    mjm.actuator_ctrllimited[1] = True
    mjm.actuator_ctrlrange[1] = [-1, 1]
    if disable:
        mjm.opt.disableflags |= int(DisableBit.CLAMPCTRL)
    sources = _stage(mjm, 1)
    sources[0].ctrl[1] = 5
    actual = _compare(mjm, sources)
    assert actual.act_dot[0, 0] == (5 if disable else 1)


@pytest.mark.simulator
@pytest.mark.parametrize("empty", [True, False])
def test_empty_axes(empty):
    xml = '<mujoco><worldbody><body><joint/><geom size=".1"/></body></worldbody></mujoco>'
    mjm = mujoco.MjModel.from_xml_string("<mujoco/>" if empty else xml)
    actual = _compare(mjm, _stage(mjm, 2), launch=not empty)  # <mujoco/>: nu = nv = 0, no work
    assert actual.actuator_force.shape == actual.act_dot.shape == (2, 0)
    assert actual.qfrc_actuator.shape == (2, mjm.nv)


@pytest.mark.simulator
def test_muscle_build():
    mjm = testing.model("actuator/arm26.xml")
    _compare(mjm, _stage(mjm, 7), "actuator/arm26.xml")


@pytest.mark.simulator
@pytest.mark.parametrize("tau", (0., .1))
def test_wrapped_filterexact_early(tau):
    mjm = mujoco.MjModel.from_xml_string(f'''<mujoco><worldbody><body><joint type="ball" name="ball"/>
        <geom size=".1"/></body></worldbody><actuator><general joint="ball" gear="0 0 1" dyntype="filterexact"
        dynprm="{tau}" actearly="true" gainprm="2" biastype="affine" biasprm="0 -2 0" actrange="-4 4"/>
        </actuator></mujoco>''')
    sources = _stage(mjm, 4)
    for source, ctrl in zip(sources, (15., -15., 9., -9.), strict=True):
        source.ctrl[:] = ctrl
        source.act[:] = -3.5 if ctrl < 0 else 3.5
    _compare(mjm, sources)


@pytest.mark.simulator
def test_bad_control_is_environment_local():
    from neuron_sim.actuation.core.actuation import kernel as actuation
    from tests.support import kernel_contract_checks as _testing

    mjm = testing.model(MODELS[-2])
    sources = _stage(mjm, 5)
    for source, bad in zip(sources[:4], (np.nan, np.inf, -np.inf, 1.1e10), strict=True):
        source.ctrl[0] = bad
    model, data = _data(mjm, sources)
    result = actuation.build(model, 4).simulate(data)
    _testing.assert_kernel_fields("actuation", "*", _fields(result), _fields(numpy_ref.run(model, data)))
    np.testing.assert_array_equal(result.act_dot[:4, 0], 0)
    assert result.act_dot[4, 0] == data.ctrl[4, 1] != 0


@pytest.mark.simulator
def test_force_limits_after_gravity():
    mjm = mujoco.MjModel.from_xml_string('''<mujoco><worldbody><body gravcomp="1"><joint name="j" type="slide"
        axis="0 0 1" actuatorgravcomp="true" actuatorfrcrange="-5 5"/><geom size=".1" mass="1"/></body></worldbody>
        <actuator><general joint="j" gear="-2" gaintype="affine" gainprm="1 1 .5" biastype="affine"
        biasprm="3 1 2" forcerange="-3 3"/></actuator></mujoco>''')
    sources = _stage(mjm, 3)
    for source, ctrl in zip(sources, (100., -100., .3), strict=True):
        source.ctrl[:] = ctrl
    result = _compare(mjm, sources)
    assert np.abs(result.actuator_force[:2]).min() == 3
    assert 5 in result.qfrc_actuator


@pytest.mark.simulator
@pytest.mark.parametrize("disabled", (False, True))
def test_resident_derivative(disabled):
    import nki
    import nki.isa as nisa
    import nki.language as nl

    from neuron_sim.actuation.core.actuation import kernel as actuation
    from neuron_sim.runtime import conv as _conv
    from tests.support import kernel_contract_checks as _testing

    mjm = testing.model(MODELS[-2])
    if disabled:
        mjm.opt.disableflags |= int(DisableBit.ACTUATION)
    model, data = _data(mjm, _stage(mjm, 7))
    data.act_dot[:] = np.arange(7)[:, None] + 17
    cx = _conv.Context(4)
    names = contract.BINDING.reads
    for key in dict.fromkeys(names + contract.BINDING.writes):
        rows, *width = getattr(data, key).shape[1:]
        cx.fields[key] = cx.temp(rows, width[0] if width else 1)
    cx.fields["act_dot"] = cx.binary("scale", cx.fields["act_dot"], 2.)
    live = cx.live
    actuation.emit(cx, model)
    assert cx.instructions["DMA"] == 0 and cx.live == live
    index = cx.binary("neg", cx.fields["act_dot"]).slot
    shapes, ops = tuple(cx.shapes), tuple(cx.ops)

    @nki.jit
    def fused(ctrl, act, length, velocity, moment, grav, old):
        slots = [nl.ndarray(shape, dtype=nl.float32, buffer=nl.sbuf) for shape in shapes]
        for slot, arg in enumerate((ctrl, act, length, velocity, moment, grav, old)):
            nisa.dma_copy(dst=slots[slot], src=arg.reshape(shapes[slot]))
        _conv.execute_ops(slots, ops)
        out = nl.ndarray(shapes[index], dtype=nl.float32, buffer=nl.shared_hbm)
        nisa.dma_copy(dst=out, src=slots[index])
        return out

    padded, valid = layout.pad(data, 4)
    with _testing.simulator_only():
        result = nki.simulate(fused)(*(getattr(padded, key).reshape(shapes[slot]) for slot, key in enumerate(names)))
    expected = numpy_ref.run(model, data.replace(act_dot=2 * data.act_dot))
    _testing.assert_kernel_fields("actuation", "*", {"act_dot": result.reshape(512, model.na)[valid]},
                                  {"act_dot": -expected.act_dot})


MODEL = "actuator/general_dyntype.xml"
FORCES = ("actuator_force", "qfrc_actuator")
INPUTS = (*BINDING.reads, *FORCES)
OUTPUTS = ("act_dot", *FORCES)


def fields(data, names):
    return {name: getattr(data, name) for name in names}


def compare(actual, expected):
    assert set(actual) == set(expected) == set(OUTPUTS)
    testing.assert_fields(actual, expected, BINDING.segment, MODEL, np.float32)


def freeze(path, disabled):
    xml = neuron_sim.asset(MODEL).read_text()
    mjm = mujoco.MjModel.from_xml_string(xml)
    if disabled:
        mjm.opt.disableflags |= mujoco.mjtDisableBit.mjDSBL_ACTUATION
    model = loader.put_model(mjm).cast(np.float32)
    sources = testing.states(mjm, 129, seed=38)
    for row, source in enumerate(sources):
        mujoco.mj_fwdPosition(mjm, source)
        mujoco.mj_fwdVelocity(mjm, source)
        source.ctrl[:] = (row + 1) / 128 + np.arange(mjm.nu)
        source.act[:] = (row + 1) / 256 + np.arange(mjm.na)
        source.act_dot[:] = 10 + row * mjm.na + np.arange(mjm.na)
        source.actuator_force[:] = source.qfrc_actuator[:] = -7
    data = loader.put_data(mjm, sources, model, np.float32)
    inputs = {name: array.copy() for name, array in fields(data, INPUTS).items()}
    expected = fields(numpy_ref.run(model, data), OUTPUTS)
    for source in sources:
        mujoco.mj_fwdActuation(mjm, source)
    compare(expected, {name: np.stack([getattr(source, name) for source in sources]) for name in OUTPUTS})
    if disabled:
        assert np.all(inputs["act_dot"] != 0)
        np.testing.assert_array_equal(expected["act_dot"], inputs["act_dot"])
        for name in FORCES:
            np.testing.assert_array_equal(expected[name], 0)
    else:
        for name in FORCES:
            assert np.all(np.any(expected[name] != 0, axis=1)), name
    np.savez(path, xml=xml, disableflags=mjm.opt.disableflags, **inputs,
             **{f"expected_{name}": array for name, array in expected.items()})


@pytest.fixture(scope="module")
def packets(tmp_path_factory):
    directory = tmp_path_factory.mktemp("actuation")
    paths = {mode: directory / f"{mode}.npz" for mode in ("enabled", "disabled")}
    for mode, path in paths.items():
        freeze(path, disabled=mode == "disabled")
    return paths


def compiled(kernel, data, directory):
    compiler = compiled_support.fresh()
    batches = {name: [] for name in OUTPUTS}
    for index, args in enumerate(kernel.batches(data)):
        neff, outputs = compiler.compile_trn2(kernel.function, *args, artifacts_dir=str(directory / str(index)),
                                              simulate_compiled=True)
        assert Path(neff).stat().st_size > 0
        for name, tile in zip(kernel.output_names, outputs, strict=True):
            batches[name].append(tile.reshape(128 * kernel.G, *getattr(data, name).shape[1:]))
    return {name: np.concatenate(parts)[:data.nenv] for name, parts in batches.items()}


@pytest.mark.simulator
@pytest.mark.parametrize("mode", ["enabled", "disabled"])
@pytest.mark.parametrize("backend", ["nki", pytest.param("compiled", marks=pytest.mark.compiled)])
@pytest.mark.parametrize("nenv", [1, 7, 129])
def test_replay(packets, mode, backend, nenv, tmp_path):
    from neuron_sim.actuation.core.actuation import kernel as actuation
    from tests.support import kernel_contract_checks as _testing

    with np.load(packets[mode], allow_pickle=False) as packet:
        mjm = mujoco.MjModel.from_xml_string(packet["xml"].item())
        mjm.opt.disableflags = packet["disableflags"].item()
        model = loader.put_model(mjm).cast(np.float32)
        inputs = {name: packet[name][:nenv] for name in INPUTS}
        expected = {name: packet[f"expected_{name}"][:nenv] for name in OUTPUTS}
    data = loader.make_data(model, nenv, np.float32).replace(**inputs)
    kernel = actuation.build(model, G=1)
    assert kernel.writes == BINDING.writes == OUTPUTS
    if backend == "compiled":
        actual = compiled(kernel, data, tmp_path)
    else:
        with _testing.simulator_only():
            actual = fields(kernel.simulate(data), OUTPUTS)
    compare(actual, expected)
    np.savez(tmp_path / f"{backend}.npz", **actual)


@pytest.mark.parametrize("field", OUTPUTS)
def test_reject_disabled_corruption(packets, field):
    with np.load(packets["disabled"], allow_pickle=False) as packet:
        expected = {name: packet[f"expected_{name}"] for name in OUTPUTS}
        wrong = {name: array.copy() for name, array in expected.items()}
        wrong[field][-1] = 0 if field == "act_dot" else packet[field][-1]
    with pytest.raises(AssertionError, match=field):
        compare(wrong, expected)
