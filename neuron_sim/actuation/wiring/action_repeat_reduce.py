"""action_repeat_reduce as a tool: hold the current controls for ``repeat`` steps and reduce the substeps.

``sim.tool("action_repeat_reduce", repeat=R, fields=("qpos", "qvel"), reward=f, terminated=g,
truncated=h, discount=0.9)`` advances the simulation ``max(R)`` steps with the controls it holds. After
each step the observation of every environment is ``sim.read(*fields)`` flattened and joined in that
order; ``reward``, ``terminated`` and ``truncated`` are functions of that read (a mapping of the fields,
each (nenv, ...)) that return one value per environment (default: zero reward, no ending). The
operator then sums the discounted rewards of each environment over its first ``R`` substeps up to its
first ending and returns the last observation it counted and the observation at the ending.

All environments advance together: an environment whose ``R`` is smaller than ``max(R)``, or which ends
early, is still stepped; only its first counted substeps enter its result.
"""

import numpy as np

from neuron_sim import ops


def _flags(function, frame, nenv):
    if function is None:
        return np.zeros(nenv, bool)
    return np.broadcast_to(np.asarray(function(frame), dtype=bool), (nenv,))


def run(sim, device, repeat, fields=('qpos', 'qvel'), reward=None, terminated=None, truncated=None, discount=1.0):
    """Step ``sim`` and return the operator's ``ActionRepeatResult`` for the substeps it took."""
    budget = np.asarray(repeat)
    if budget.dtype.kind not in 'iu' or np.any(budget < 0):
        raise ValueError('action_repeat_reduce: repeat is a nonnegative integer, shared or per environment')
    if not fields:
        raise ValueError('action_repeat_reduce: fields names the simulation fields of the observation')
    nenv = sim._data.nenv
    dtype = np.dtype(sim._data.dtype) if device == 'reference' else np.dtype(np.float32)
    rewards, stops, timeouts, observations = [], [], [], []
    for _ in range(int(budget.max(initial=0))):
        sim.step()
        frame = sim.read(*fields)
        observations.append(np.concatenate([np.asarray(frame[name]).reshape(nenv, -1) for name in fields], axis=1))
        value = np.zeros(nenv) if reward is None else np.asarray(reward(frame))
        rewards.append(np.broadcast_to(value, (nenv,)))
        stops.append(_flags(terminated, frame, nenv))
        timeouts.append(_flags(truncated, frame, nenv))
    count = len(observations)
    width = observations[0].shape[1] if count else sum(
        int(np.prod(sim.read(name)[name].shape[1:])) for name in fields)
    obs = np.stack(observations, axis=1).astype(dtype) if count else np.zeros((nenv, 0, width), dtype)
    reward_steps = np.stack(rewards, axis=1).astype(dtype) if count else np.zeros((nenv, 0), dtype)
    stop = np.stack(stops, axis=1) if count else np.zeros((nenv, 0), bool)
    timeout = np.stack(timeouts, axis=1) if count else np.zeros((nenv, 0), bool)
    valid = np.ones((nenv, count), bool)
    return ops.run('action_repeat_reduce', reward_steps, stop, timeout, obs, valid, budget, discount, device=device)
