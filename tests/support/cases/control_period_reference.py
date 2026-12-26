"""Per-environment control-period return, discount, step count, last observation and end flags."""

import numpy as np


def control_period_reference(reward, discount, valid, terminated, truncated, obs):
    rows = []
    for env in range(len(valid)):
        total = np.zeros(reward.shape[2:], reward.dtype)
        factor = discount.dtype.type(1)
        last = np.zeros(obs.shape[2:], obs.dtype)
        count = 0
        terminal = timeout = False
        for step, enabled in enumerate(valid[env]):
            if not enabled:
                break
            total += reward[env, step] * factor
            factor *= discount[env, step]
            count += 1
            last = obs[env, step]
            terminal = terminated[env, step]
            timeout = truncated[env, step]
            if terminal or timeout:
                break
        rows.append((total, factor, count, last, terminal, timeout, bool(count) and not terminal))
    return tuple(np.stack(column) for column in zip(*rows, strict=True))
