import mujoco
import numpy as np
import pytest

from neuron_sim.runtime import loader
from tests.support import fixtures as testing
from neuron_sim.rigid.integrators.rk4_finish_act import rk4_finish_act
from neuron_sim.rigid.integrators.rk4_increment import rk4_increment


def _model():
    return mujoco.MjModel.from_xml_string('''<mujoco>
      <option integrator="RK4" timestep="0.125"/>
      <worldbody><body><joint name="j"/><geom type="sphere" size=".1"/></body></worldbody>
      <actuator>
        <motor joint="j"/>
        <general joint="j" dyntype="integrator" actrange="-.75 .75" group="1"/>
        <general joint="j" dyntype="filterexact" dynprm=".25"/>
      </actuator></mujoco>''')


def _step(mjm, initial, rates):
    """Read the previous derivative at each control call, and the fourth after mj_step."""
    data = mujoco.MjData(mjm)
    data.act[:] = initial
    stages = []

    def control(model, state):
        stages.append(state.act_dot.copy())
        state.ctrl[1] = rates[0]
        state.ctrl[2] = state.act[1] + model.actuator_dynprm[2, 0] * rates[1]

    previous = mujoco.get_mjcb_control()
    mujoco.set_mjcb_control(control)
    try:
        mujoco.mj_step(mjm, data)
    finally:
        mujoco.set_mjcb_control(previous)
    return np.stack([*stages[1:], data.act_dot.copy()]), data.act.copy()


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("rates,initial", [
    ([[2, 4]], [[0.625, -0.5]]),
    ([[-4, -2]], [[-0.5, 0.25]]),
    ([[0, 0]], [[-0.25, 0.75]]),
    ([[1, -2], [-2, 4], [1, -2]], [[0.25, 0.5], [-0.125, -0.25], [-0.5, 0.25]]),
], ids=["positive", "negative", "zero", "batched"])
def test_constant_stages(dtype, rates, initial):
    mjm = _model()
    observed, final = zip(*(_step(mjm, old, rate) for old, rate in zip(initial, rates, strict=True)), strict=True)
    stages = np.stack(observed)
    np.testing.assert_array_equal(stages, np.repeat(np.array(rates)[:, None], 4, axis=1))
    unused = np.zeros((len(initial), 4, mjm.nv), dtype=dtype)
    _, _, delta = rk4_increment(unused, unused, stages.astype(dtype), mjm.opt.timestep)
    act = np.array(initial, dtype=dtype)
    got = rk4_finish_act(loader.put_model(mjm).cast(dtype), act, delta)
    testing.assert_fields({"act": got}, {"act": np.stack(final)}, "integrate_rk4", dtype=dtype)
    np.testing.assert_array_equal(act, initial)


@pytest.mark.parametrize("global_disable", [False, True])
def test_disabled_before_clamp(global_disable):
    mjm = _model()
    if global_disable:
        mjm.opt.disableflags |= mujoco.mjtDisableBit.mjDSBL_ACTUATION
    else:
        mjm.opt.disableactuator = 1 << 1
    act = np.array([[1.0, -0.25]])
    _, final = _step(mjm, act[0], [2, 4])
    got = rk4_finish_act(loader.put_model(mjm), act, np.array([[2, 4]]) * mjm.opt.timestep)
    testing.assert_fields({"act": got}, {"act": final[None]}, "integrate_rk4")
