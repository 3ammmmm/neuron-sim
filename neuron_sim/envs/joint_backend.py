"""Batched joint snapshots and explicit control submission over the public Sim."""

import numpy as np

from neuron_sim.sim import Sim


class JointBackend:
    """Own a Sim, a staged control batch and the last refreshed frame.

    All array properties return caller-owned float32 copies, with environment
    first. Joint coordinates follow Sim's generalized coordinate order, so
    quaternion positions and angular velocities need not have equal widths.
    The device is "cpu" (the default), "simulator" or "trainium", as for Sim.
    """

    def __init__(self, source, nenv=1, device="cpu"):
        self.sim = Sim(source, nenv=nenv, device=device)
        self._ctrl = self.sim.read("ctrl")["ctrl"]
        self.refresh()

    @property
    def joint_pos(self):
        """Last refreshed qpos, shape (nenv, nq)."""
        return self._frame["qpos"].copy()

    @property
    def joint_vel(self):
        """Last refreshed qvel, shape (nenv, nv)."""
        return self._frame["qvel"].copy()

    @property
    def time(self):
        """Last refreshed simulation time, shape (nenv,)."""
        return self._frame["time"].copy()

    @property
    def ctrl(self):
        """Staged actuator controls, shape (nenv, nu), not necessarily submitted."""
        return self._ctrl.copy()

    def set_control(self, ctrl):
        """Stage a complete control batch without writing to Sim."""
        if not isinstance(ctrl, np.ndarray) or ctrl.dtype != self._ctrl.dtype:
            raise TypeError("ctrl must be a float32 NumPy array")
        if ctrl.shape != self._ctrl.shape:
            raise ValueError(f"expected ctrl shape {self._ctrl.shape}, got {ctrl.shape}")
        self._ctrl = ctrl.copy()

    def write_data_to_sim(self):
        """Submit the staged controls without advancing physics."""
        self.sim.write(ctrl=self._ctrl)

    def step(self):
        """Advance once using the last submitted controls, leaving the frame alone."""
        self.sim.step()

    def refresh(self):
        """Replace the frame with one snapshot without touching staged controls."""
        self._frame = self.sim.read("qpos", "qvel", "time")
