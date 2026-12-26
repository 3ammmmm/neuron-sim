"""MuJoCo 4.1.0 reference: mj_RungeKutta (engine_forward.c), mj_integratePos (engine_support.c)."""

import mujoco
import numpy as np
import pytest

from neuron_sim.runtime import loader
from tests.support import fixtures as testing
from neuron_sim.rigid.integrators.rk4_stage_state import reference as _rk4_stage_state


def _half_step(mjm, qpos, rate):
    result = qpos.astype(np.float64)
    for position, velocity in zip(result, rate.astype(np.float64), strict=True):
        mujoco.mj_integratePos(mjm, position, velocity, mjm.opt.timestep / 2)
    return result


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("motion", ["translation", "rotation"])
def test_stage3_position_from_step_start(dtype, motion):
    mjm = testing.model("pendula")
    mjm.opt.timestep = 0.125
    model = loader.put_model(mjm).cast(dtype)
    source = mujoco.MjData(mjm)
    source.qpos[:7] = [1, -0.5, 0.25, 0.5, 0.5, 0.5, 0.5]
    components = slice(0, 3) if motion == "translation" else slice(3, 6)
    source.qvel[components] = [2, 0, 0]
    initial = loader.put_data(mjm, [source], model, dtype=dtype)
    second_rate = np.zeros_like(initial.qvel)
    second_rate[:, components] = [0, -3, 0]
    derivatives = [(rate, initial.qacc, initial.act_dot) for rate in (initial.qvel, second_rate)]

    want2 = _half_step(mjm, initial.qpos, initial.qvel)
    want3 = _half_step(mjm, initial.qpos, second_rate)
    stage2 = _rk4_stage_state.run(model, initial, derivatives[:1], stage=1)
    testing.assert_fields({"qpos": stage2.qpos}, {"qpos": want2}, "integrate_rk4", "pendula", dtype)
    stage3 = _rk4_stage_state.run(model, initial, derivatives, stage=2)
    testing.assert_fields({"qpos": stage3.qpos}, {"qpos": want3}, "integrate_rk4", "pendula", dtype)

    wrong = _half_step(mjm, want2, second_rate) if motion == "translation" else want2
    with pytest.raises(AssertionError, match="qpos:"):
        testing.assert_fields({"qpos": wrong.astype(dtype)}, {"qpos": want3}, "integrate_rk4", "pendula", dtype)
