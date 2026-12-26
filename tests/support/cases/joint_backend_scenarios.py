"""Replay JointBackend control intervals against public Sim and unit-mass Euler motion."""

import numpy as np

from neuron_sim.envs.joint_backend import JointBackend
from neuron_sim.sim import Sim

DT = 1 / 64
MODEL = f"""
<mujoco>
  <option timestep="{DT}" gravity="0 0 0" integrator="Euler"/>
  <worldbody>
    <body>
      <joint name="slide" type="slide" axis="1 0 0"/>
      <geom type="box" size="0.1 0.1 0.1" mass="1" contype="0" conaffinity="0"/>
    </body>
  </worldbody>
  <actuator><motor joint="slide"/></actuator>
</mujoco>
"""
FRAME = ("time", "qpos", "qvel")


def _check(actual, expected, phase):
    for name, value in expected.items():
        np.testing.assert_array_equal(actual[name], value, strict=True, err_msg=f"{phase}: {name}")


class ArticulationReplay:
    """Check live state, staged commands and the last published frame separately."""

    def __init__(self, nenv, device):
        self.backend = JointBackend(MODEL, nenv, device)
        self.reference = Sim(MODEL, nenv, device)
        self.state = {name: np.zeros((nenv, 1), np.float32) for name in ("qpos", "qvel", "ctrl")}
        self.state["time"] = np.zeros(nenv, np.float32)
        self.staged = self.state["ctrl"].copy()
        self.frame = self._snapshot()
        self._check_all("initial")

    def _snapshot(self):
        return {name: self.state[name].copy() for name in FRAME}

    def _check_all(self, phase):
        expected = self.reference.read(*self.state)
        _check(expected, self.state, f"{phase} reference")
        _check(self.backend.sim.read(*self.state), expected, f"{phase} live")
        _check({"ctrl": self.backend.ctrl}, {"ctrl": self.staged}, f"{phase} staged")
        observed = {"qpos": self.backend.joint_pos, "qvel": self.backend.joint_vel, "time": self.backend.time}
        _check(observed, self.frame, f"{phase} frame")

    def scene(self, env_ids, qpos, qvel, *, reset=False):
        for sim in (self.reference, self.backend.sim):
            operation = sim.reset if reset else sim.write
            operation(env_ids=env_ids, qpos=qpos.copy(), qvel=qvel.copy())
        self.state["qpos"][env_ids] = qpos
        self.state["qvel"][env_ids] = qvel
        if reset:
            self.state["time"][env_ids] = 0
            self.state["ctrl"][env_ids] = 0
        self._check_all("reset" if reset else "write")

    def refresh(self):
        self.backend.refresh()
        self.frame = self._snapshot()
        self._check_all("refresh")

    def stage(self, ctrl):
        self.staged = ctrl.copy()
        self.backend.set_control(ctrl.copy())
        self._check_all("stage")

    def control(self, substeps, *, pending=None, submit=True):
        """Submit once, optionally stage the next action, publish only at the boundary."""
        if submit:
            self.backend.write_data_to_sim()
            self.state["ctrl"] = self.staged.copy()
            self.reference.write(ctrl=self.state["ctrl"])
            self._check_all("submit")
        if pending is not None:
            self.stage(pending)
        for index in range(substeps):
            self.backend.step()
            self.reference.step(n=1)
            self.state["time"] += DT
            self.state["qvel"] += DT * self.state["ctrl"]
            self.state["qpos"] += DT * self.state["qvel"]
            self._check_all(f"substep {index + 1}")
        self.refresh()
