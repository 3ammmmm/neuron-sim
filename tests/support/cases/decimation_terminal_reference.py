"""Independent physical-tick ledger for a unit-mass Euler slide."""

from dataclasses import dataclass

import numpy as np

DT = 1 / 16
MODEL = f"""
<mujoco>
  <option timestep="{DT}" gravity="0 0 0" integrator="Euler"/>
  <worldbody><body name="cart">
    <joint name="slide" type="slide" axis="1 0 0"/>
    <geom type="sphere" size="0.1" mass="1" contype="0" conaffinity="0"/>
  </body></worldbody>
  <actuator><motor joint="slide"/></actuator>
</mujoco>
"""


@dataclass(frozen=True)
class Frame:
    qpos: np.ndarray
    qvel: np.ndarray
    ctrl: np.ndarray
    elapsed: np.ndarray

    @property
    def time(self):
        return self.elapsed.astype(np.float32) * DT


@dataclass(frozen=True)
class Event:
    sample: np.ndarray
    count: np.ndarray
    terminal: np.ndarray
    advanced: Frame
    reset: Frame | None


def restart(logical):
    return (-4 - logical[:, None] / 256).astype(np.float32)


def scenario(logical, decimation):
    """The first three groups cross zero; the fourth stays below it.

    At unit initial speed the crossing is centered between ticks. The first
    force is at most 129/512, so even five ticks add < DT/2 displacement.
    """
    deadline = np.choose(logical % 4, [1, (decimation + 1) // 2, decimation, -1])
    start = np.where(deadline > 0, (0.5 - deadline) * DT, -3.0)
    initial = Frame(start[:, None].astype(np.float32), np.ones((len(logical), 1), np.float32),
                    np.zeros((len(logical), 1), np.float32), np.zeros_like(logical))
    actions = ((logical[:, None] + 1) / 512 + np.array([0, -1, 1, -2, 2])).astype(np.float32)
    return initial, actions, _events(logical, decimation, deadline, initial, actions)


def _events(logical, decimation, deadline, initial, actions):
    position = initial.qpos.astype(np.float64)
    velocity = initial.qvel.astype(np.float64)
    rows = np.arange(len(logical))
    for tick in range(1, 3 * decimation + 2):
        restarted = (deadline > 0) & (tick > deadline)
        elapsed = tick - np.where(restarted, deadline, 0)
        period, offset = np.divmod(elapsed - 1, decimation)
        index = period + restarted
        ctrl = actions[rows, index, None]
        velocity += DT * ctrl
        position += DT * velocity
        advanced = Frame(position.astype(np.float32), velocity.astype(np.float32), ctrl, elapsed)
        terminal = deadline == tick
        reset = None
        if terminal.any():
            position[terminal] = restart(logical[terminal])
            velocity[terminal] = 0
            reset = Frame(position.astype(np.float32), velocity.astype(np.float32),
                          np.where(terminal[:, None], 0, ctrl), np.where(terminal, 0, elapsed))
        yield Event(offset == 0, index + 1, terminal, advanced, reset)
