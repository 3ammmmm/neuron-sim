"""After GymStep.step, gym.sim.last_run() describes the step that just ran."""

import numpy as np

from neuron_sim.envs.gym_step_extension import GymStep
from neuron_sim.io.state import step_batch_views as views
from neuron_sim.sim import Sim

MODEL = """
<mujoco>
  <option timestep="0.01" gravity="0 0 0" integrator="Euler"><flag constraint="disable"/></option>
  <worldbody>
    <body name="cart"><joint name="slide" type="slide" axis="1 0 0"/><geom size="0.1" mass="2"/></body>
  </worldbody>
  <actuator><motor joint="slide"/></actuator>
</mujoco>
"""

NENV = 3


def test_step_record_reaches_the_sim():
    gym = GymStep(MODEL, NENV, "cpu")
    # GymStep publishes batch views, so its plan ends with the views step; the reference publishes them too
    reference_sim = Sim(MODEL, NENV, "cpu")
    views.enable(reference_sim)
    action = np.ones((NENV, 1), np.float32)

    gym.sim.step(3)
    assert gym.sim.last_run()["nstep"] == 3
    gym.step(action)
    reference_sim.write(ctrl=action)
    reference_sim.step()

    record = gym.sim.last_run()
    assert record is not None
    assert record["nstep"] == 1, "last_run still reports the earlier direct step"
    expected = reference_sim.last_run()
    assert record["device"] == expected["device"]
    assert record["execution"] == expected["execution"]
    segments = [step["segment"] for step in record["steps"]]
    assert views.BINDING.segment in segments
    assert segments == [step["segment"] for step in expected["steps"]]


def test_record_follows_each_step():
    gym = GymStep(MODEL, NENV, "cpu")
    action = np.zeros((NENV, 1), np.float32)
    gym.step(action)
    first = gym.sim.last_run()
    gym.step(action)
    second = gym.sim.last_run()
    assert first is not None and second is not None
    assert first["nstep"] == second["nstep"] == 1
