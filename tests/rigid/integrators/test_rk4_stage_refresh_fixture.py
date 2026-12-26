"""One-step C RK4 references and a deliberately frozen first-stage control."""

from dataclasses import dataclass

import mujoco
import numpy as np
import pytest

from tests.support import fixtures as testing
from neuron_sim.rigid.integrators.rk4_increment import rk4_increment

XML = """
<mujoco>
  <option integrator="RK4" timestep="0.1" gravity="0 0 0"/>
  <worldbody>
    <body>
      <joint type="slide" axis="1 0 0" stiffness="25"/>
      <inertial pos="0 0 0" mass="1" diaginertia="0.01 0.01 0.01"/>
    </body>
  </worldbody>
</mujoco>
"""


def _initial(xml, qpos, qvel):
    model = mujoco.MjModel.from_xml_string(xml)
    assert model.opt.integrator == mujoco.mjtIntegrator.mjINT_RK4
    data = mujoco.MjData(model)
    data.qpos[:] = qpos
    data.qvel[:] = qvel
    return model, data


def _snapshot(data):
    return {name: getattr(data, name)[None, :].copy() for name in ("qpos", "qvel")}


@dataclass
class SpringCase:
    xml: str
    qpos: float
    qvel: float
    expected: dict

    @classmethod
    def record(cls, qpos, qvel):
        model, data = _initial(XML, qpos, qvel)
        stepped, = testing.staged(model, [data], "mj_step")
        assert stepped.ncon == stepped.nefc == 0
        assert stepped.time == model.opt.timestep
        return cls(XML, qpos, qvel, _snapshot(stepped))

    def rebuild(self):
        return _initial(self.xml, self.qpos, self.qvel)


def _frozen_step(case, dtype):
    model, data = case.rebuild()
    mujoco.mj_forward(model, data)
    assert data.ncon == data.nefc == 0

    def stages(rate):
        return np.broadcast_to(rate.astype(dtype), (1, 4, rate.size))

    delta_pos, delta_vel, _ = rk4_increment(stages(data.qvel), stages(data.qacc),
                                           stages(data.act_dot), model.opt.timestep)
    return {"qpos": data.qpos.astype(dtype) + delta_pos, "qvel": data.qvel.astype(dtype) + delta_vel}


@pytest.mark.parametrize("qpos,qvel", [(0.4, 0), (0, 1), (0, 0)], ids=["displaced", "moving", "rest"])
def test_rebuild_c_step(qpos, qvel):
    case = SpringCase.record(qpos, qvel)
    model, replay = case.rebuild()
    mujoco.mj_step(model, replay)
    testing.assert_fields(_snapshot(replay), case.expected, "integrate_rk4")


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_frozen_equilibrium(dtype):
    case = SpringCase.record(0, 0)
    testing.assert_fields(_frozen_step(case, dtype), case.expected, "integrate_rk4", dtype=dtype)


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("qpos,qvel,field", [(0.4, 0, "qpos"), (0, 1, "qvel")], ids=["displaced-qpos", "moving-qvel"])
def test_frozen_motion_rejected(qpos, qvel, field, dtype):
    case = SpringCase.record(qpos, qvel)
    frozen = _frozen_step(case, dtype)
    with pytest.raises(AssertionError, match=rf"^{field}: "):
        testing.assert_fields(frozen, {field: case.expected[field]}, "integrate_rk4", dtype=dtype)
