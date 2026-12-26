"""Reduce repeated actions independently across a batch of environments."""

from typing import NamedTuple

import numpy as np


class ActionRepeatResult(NamedTuple):
    reward: np.ndarray
    steps: np.ndarray
    terminated: np.ndarray
    truncated: np.ndarray
    observation: np.ndarray
    final_observation: np.ndarray
    final_valid: np.ndarray


def action_repeat_reduce(reward, terminated, truncated, obs, valid, repeat, discount=1.0) -> ActionRepeatResult:
    """Reduce (environment, substep) events and matching observations with any trailing shape.

    repeat and discount are shared or per environment. Only valid events spend
    budget and advance the discount, starting at weight one. Include the first
    ending event. Return the last consumed observation (zero if none), and a
    separate final snapshot only for ended rows, zero elsewhere.
    """
    if reward.ndim != 2 or reward.dtype not in (np.float32, np.float64):
        raise ValueError("reward must be a float32 or float64 matrix")
    if obs.shape[:2] != reward.shape or obs.dtype != reward.dtype:
        raise ValueError("obs must match reward axes and precision")
    for flag in (terminated, truncated, valid):
        if flag.shape != reward.shape or flag.dtype != np.bool_:
            raise ValueError("event flags must be boolean matrices matching reward")

    batch = reward.shape[:1]
    budget = np.asarray(repeat)
    gamma = np.asarray(discount)
    if budget.shape not in ((), batch) or budget.dtype.kind not in "iu" or np.any(budget < 0):
        raise ValueError("repeat must contain nonnegative integers, shared or per environment")
    if gamma.shape not in ((), batch) or gamma.dtype.kind not in "iuf" or not np.all((gamma >= 0) & (gamma <= 1)):
        raise ValueError("discount must be in [0, 1], shared or per environment")
    gamma = np.broadcast_to(gamma.astype(reward.dtype, copy=False), batch)

    total = np.zeros(batch, dtype=reward.dtype)
    weight = np.ones_like(total)
    steps = np.zeros(batch, dtype=np.int64)
    stop = np.zeros(batch, dtype=bool)
    timeout = np.zeros(batch, dtype=bool)
    last = np.zeros(batch + obs.shape[2:], dtype=obs.dtype)
    for index in range(reward.shape[1]):
        take = valid[:, index] & (steps < budget) & ~(stop | timeout)
        total[take] += weight[take] * reward[take, index]
        weight[take] *= gamma[take]
        steps[take] += 1
        last[take] = obs[take, index]
        stop[take] = terminated[take, index]
        timeout[take] = truncated[take, index]

    ended = stop | timeout
    final = np.zeros_like(last)
    final[ended] = last[ended]
    return ActionRepeatResult(total, steps, stop, timeout, last, final, ended)
