from typing import NamedTuple

import numpy as np


class Event(NamedTuple):
    step: int
    lock: np.ndarray
    reset: np.ndarray
    force: np.ndarray


def topology_reset_inputs(nenv, dtype, phase=0):
    """Adjacent rows take opposite branches, including physical slots 127/128."""
    left = np.arange(nenv) % 2 == phase
    for step in range(16):
        lock = ~left if step in (1, 5, 12, 14) else left
        reset = left if step == 11 else np.full(nenv, step == 14)
        force = np.zeros((nenv, 4, 6), dtype)
        if step == 5:
            force[:, 0, 0] = 2
        if step == 7:
            force[left, 1, 0] = 2
        if step == 10:
            force[~left, 0, 0] = -2
        if step in (12, 15):
            force[:, 3, 0] = 2
        yield Event(step, lock, reset, force)
