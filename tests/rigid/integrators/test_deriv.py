"""C qDeriv comparisons; derivative arrays use the passive/damper tolerance."""

from dataclasses import replace

import mujoco
import numpy as np
import pytest

from neuron_sim.actuation.core.actuation.reference import transmit
from neuron_sim.runtime import loader
from tests.support import fixtures as testing
from neuron_sim.rigid.integrators.integrate_implicit.static import check_supported, implicit_tables
from neuron_sim.rigid.integrators.deriv import deriv_smooth_vel
from neuron_sim.types import DisableBit, EnableBit, IntegratorType


def coupled_model():
    return mujoco.MjModel.from_xml_string('''
      <mujoco><option integrator="implicitfast"/>
        <default><joint damping=".4"/><geom size=".13"/></default>
        <worldbody><body><joint name="root"/><geom/>
          <body pos="0 0 .4"><joint name="left"/><geom/></body>
          <body pos=".4 0 0"><joint name="right"/><geom/></body>
        </body><body pos="2 0 0"><joint name="other"/><geom/></body></worldbody>
        <tendon><fixed name="coupling" damping="2.3">
          <joint joint="root" coef=".2"/><joint joint="left" coef="1.2"/>
          <joint joint="right" coef="-.7"/><joint joint="other" coef=".9"/>
        </fixed></tendon>
        <actuator><general tendon="coupling" gaintype="affine" gainprm="1 .3 -.8"
          biastype="affine" biasprm=".1 -.2 -1.7"/></actuator>
      </mujoco>''')


def affine_model(dynamic=False):
    dynamics = 'dyntype="filterexact" dynprm=".02" actearly="true" actlimited="true" actrange="-.2 .3"'
    return mujoco.MjModel.from_xml_string(f'''
      <mujoco><option integrator="implicitfast"/>
        <worldbody><body><joint name="joint" damping=".6"/><geom size=".1"/></body></worldbody>
        <actuator><general joint="joint" gaintype="affine" gainprm="1 .2 -.7"
          biastype="affine" biasprm="0 -.1 -1.3" ctrllimited="true" ctrlrange="-.3 .4"
          {dynamics if dynamic else ''}/></actuator>
      </mujoco>''')


def check_derivative(mjm, dtype, nenv=7, sources=None):
    mjm.opt.integrator = mujoco.mjtIntegrator.mjINT_IMPLICITFAST
    sources = testing.states(mjm, nenv, seed=739) if sources is None else sources
    prepared = testing.staged(mjm, sources, "mj_forward")
    model = loader.put_model(mjm).cast(dtype)
    data = loader.put_data(mjm, prepared, model, dtype=dtype)
    actual = deriv_smooth_vel(model, data)
    expected = testing.staged(mjm, prepared, "mj_implicit")
    rows = np.repeat(np.arange(mjm.nv), mjm.D_rownnz)
    dense = np.zeros((nenv, mjm.nv, mjm.nv), dtype=dtype)
    reference = np.zeros((nenv, mjm.nv, mjm.nv))
    dense[:, rows, mjm.D_colind] = actual
    reference[:, rows, mjm.D_colind] = np.stack([source.qDeriv for source in expected])
    testing.assert_fields({"qfrc_damper": dense}, {"qfrc_damper": reference}, "passive", dtype=dtype)
    assert actual.shape == (nenv, mjm.nD)
    assert actual.dtype == dtype
    return model, data, dense


@pytest.mark.parametrize("dtype", [np.float64, np.float32])
@pytest.mark.parametrize("name", ["pendula", "humanoid", "quadruped", "actuator/general_dyntype.xml"])
def test_c_derivative(name, dtype):
    check_derivative(testing.model(name), dtype)


@pytest.mark.parametrize("dtype", [np.float64, np.float32])
@pytest.mark.parametrize("flag", [0, DisableBit.ACTUATION, DisableBit.DAMPER,
                                  DisableBit.ACTUATION | DisableBit.DAMPER])
def test_coupled_tendon_and_tree_projection(dtype, flag):
    mjm = coupled_model()
    mjm.opt.disableflags |= int(flag)
    model, _, dense = check_derivative(mjm, dtype)
    assert np.all(dense[:, 1, 2] == 0)
    assert np.all(dense[:, :3, 3] == 0)
    if flag == 0:
        assert np.any(dense[:, 0, 1] != 0)
    assert implicit_tables(model) is implicit_tables(model)
    assert not implicit_tables(model)[0].flags.writeable


@pytest.mark.parametrize("dtype", [np.float64, np.float32])
@pytest.mark.parametrize("dynamic", [False, True])
@pytest.mark.parametrize("clamp", ["ctrl", "force", "joint", "disabled_group"])
def test_affine_gain_bias_and_clamping(dtype, dynamic, clamp):
    mjm = affine_model(dynamic)
    if clamp == "force":
        mjm.actuator_forcelimited[:] = True
        mjm.actuator_forcerange[:] = [-.1, .1]
    elif clamp == "joint":
        mjm.jnt_actfrclimited[:] = True
        mjm.jnt_actfrcrange[:] = [-.1, .1]
    elif clamp == "disabled_group":
        mjm.actuator_group[:] = 2
        mjm.opt.disableactuator = 1 << 2
    sources = testing.states(mjm, 7, seed=743)
    for source in sources:
        source.ctrl[:] = 2
    check_derivative(mjm, dtype, sources=sources)


@pytest.mark.parametrize("dtype", [np.float64, np.float32])
def test_tendon_total_force_clamping(dtype):
    mjm = coupled_model()
    mjm.tendon_actfrclimited[:] = True
    mjm.tendon_actfrcrange[:] = [-.1, .1]
    check_derivative(mjm, dtype)


def two_actuator_tendon_data(dtype, nenv):
    """Two velocity-dependent actuators on one tendon whose total actuator force is limited to [-.1, .1]."""
    mjm = mujoco.MjModel.from_xml_string('''
      <mujoco><option integrator="implicitfast"/>
        <default><joint damping=".4"/><geom size=".13"/></default>
        <worldbody><body><joint name="root"/><geom/>
          <body pos="0 0 .4"><joint name="left"/><geom/></body>
        </body></worldbody>
        <tendon><fixed name="coupling" damping="2.3">
          <joint joint="root" coef=".6"/><joint joint="left" coef="-1.1"/>
        </fixed></tendon>
        <actuator>
          <general tendon="coupling" biastype="affine" biasprm="0 0 -1.7"/>
          <general tendon="coupling" biastype="affine" biasprm="0 0 -.9"/>
        </actuator>
      </mujoco>''')
    mjm.tendon_actfrclimited[:] = True
    mjm.tendon_actfrcrange[:] = [-.1, .1]
    prepared = testing.staged(mjm, testing.states(mjm, nenv, seed=751), "mj_forward")
    model = loader.put_model(mjm).cast(dtype)
    return model, loader.put_data(mjm, prepared, model, dtype=dtype)


def actuation_free(model):
    return replace(model, opt=replace(model.opt, disableflags=model.opt.disableflags | DisableBit.ACTUATION))


def test_float32_tendon_clamp_one_ulp_inside_is_gated():
    """A clamped float32 tendon total can land one ulp inside its bound; it still counts as clamped."""
    model, data = two_actuator_tendon_data(np.float32, 4)
    upper = np.float32(.1)
    force = np.zeros((data.nenv, 2), np.float32)
    force[:, 0] = np.nextafter(upper, np.float32(0))
    force[2:] *= -1
    assert np.all(np.abs(force.sum(axis=1)) < upper)
    actual = deriv_smooth_vel(model, data.replace(actuator_force=force))
    expected = deriv_smooth_vel(actuation_free(model), data)
    np.testing.assert_array_equal(actual, expected)


@pytest.mark.parametrize("dtype", [np.float64, np.float32])
def test_tendon_clamp_from_engine_scaled_forces_is_gated(dtype):
    """Forces scaled by the engine so the tendon total sits at its bound drop the actuator derivative."""
    nenv = 256
    model, data = two_actuator_tendon_data(dtype, nenv)
    rng = np.random.default_rng(757)
    raw = rng.uniform(.11, 40, size=(nenv, 2)) * np.where(np.arange(nenv) % 2, 1, -1)[:, None]
    force, _ = transmit(model, data, raw.astype(dtype))
    assert force.dtype == dtype
    np.testing.assert_allclose(np.abs(force.sum(axis=1)), .1, rtol=1e-5)
    actual = deriv_smooth_vel(model, data.replace(actuator_force=force))
    expected = deriv_smooth_vel(actuation_free(model), data)
    np.testing.assert_array_equal(actual, expected)
    unclamped = deriv_smooth_vel(model, data.replace(actuator_force=force * dtype(.5)))
    assert np.all(np.any(unclamped != expected, axis=1))


@pytest.mark.parametrize("feature", ["fluid", "muscle", "polynomial", "cable", "sleep", "unknown_gain"])
def test_explicit_rejections(feature):
    model = loader.put_model(coupled_model())
    if feature == "fluid":
        model = replace(model, opt=replace(model.opt, density=1))
        match = "fluid"
    elif feature == "sleep":
        model = replace(model, opt=replace(model.opt, enableflags=EnableBit.SLEEP))
        match = "SLEEP"
    else:
        arrays = dict(model.arrays)
        name = {"muscle": "actuator_gaintype", "polynomial": "tendon_dampingpoly",
                "cable": "tendon_type", "unknown_gain": "actuator_gaintype"}[feature]
        arrays[name] = arrays[name].copy()
        arrays[name].flat[0] = 2 if feature == "muscle" else 6 if feature == "unknown_gain" else 1
        if feature == "cable":
            arrays["tendon_lengthspring"] = np.array([[0., 1.]])
        model = replace(model, arrays=arrays)
        match = {"muscle": "muscle", "polynomial": "polynomial", "cable": "cable",
                 "unknown_gain": "gain/bias"}[feature]
    with pytest.raises(NotImplementedError, match=match):
        deriv_smooth_vel(model, loader.make_data(model, 7))


def test_undamped_cable_is_accepted():
    model = loader.put_model(coupled_model())
    arrays = dict(model.arrays)
    arrays["tendon_type"] = arrays["tendon_type"].copy()
    arrays["tendon_type"].flat[0] = 1
    arrays["tendon_lengthspring"] = np.array([[0., 1.]])
    arrays["tendon_damping"] = np.zeros_like(arrays["tendon_damping"])
    model = replace(model, arrays=arrays)
    implicit_tables(model)
    actual = deriv_smooth_vel(model, loader.make_data(model, 7))
    assert actual.shape == (7, model.nD)


@pytest.mark.parametrize("integrator", [IntegratorType.IMPLICITFAST, IntegratorType.EULER, IntegratorType.RK4])
@pytest.mark.parametrize("feature", ["cable", "plastic"])
def test_load_check_refuses_damped_cable_and_plastic_tendon(feature, integrator):
    model = loader.put_model(coupled_model())
    arrays = dict(model.arrays)
    if feature == "cable":
        arrays["tendon_type"] = arrays["tendon_type"].copy()
        arrays["tendon_type"].flat[0] = 1
        arrays["tendon_lengthspring"] = np.array([[0., 1.]])
    else:
        arrays["tendon_plasticadr"] = arrays["tendon_plasticadr"].copy()
        arrays["tendon_plasticadr"].flat[0] = 0
    model = replace(model, arrays=arrays, opt=replace(model.opt, integrator=int(integrator)))
    if integrator == IntegratorType.IMPLICITFAST:
        with pytest.raises(NotImplementedError, match="cable or plastic"):
            check_supported(model)
    else:
        check_supported(model)


def test_load_check_accepts_supported_implicitfast_model():
    model = loader.put_model(coupled_model())
    check_supported(model)
    assert implicit_tables(model) is implicit_tables(model)
