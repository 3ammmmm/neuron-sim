"""Bounded action repeats on independent environment lanes."""

from math import prod
from typing import NamedTuple

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.runtime.conv import Context, Kernel, execute_ops
from neuron_sim.types import Binding, make_data_class


class ActionRepeatResult(NamedTuple):
    reward: np.ndarray
    steps: np.ndarray
    terminated: np.ndarray
    truncated: np.ndarray
    observation: np.ndarray
    final_observation: np.ndarray
    final_valid: np.ndarray


BINDING = Binding("action_repeat_reduce",
                  ("rewards", "stops", "timeouts", "obs", "valid", "repeat", "discount"),
                  ActionRepeatResult._fields)
_Data = make_data_class(BINDING.reads + BINDING.writes)
_INTEGERS = {"stops", "timeouts", "valid", "repeat", "steps", "terminated", "truncated", "final_valid"}


def bind(reward, terminated, truncated, obs, valid, repeat, discount=1.0):
    """Pack action-repeat arrays, reserving one dummy element for empty physical axes."""
    if reward.ndim != 2 or reward.dtype != np.float32 or obs.dtype != np.float32 or obs.shape[:2] != reward.shape:
        raise ValueError("expected float32 reward and obs with matching environment and step axes")
    for flag in (terminated, truncated, valid):
        if flag.shape != reward.shape or flag.dtype != np.bool_:
            raise ValueError("expected boolean event matrices matching reward")
    batch = reward.shape[:1]
    budget, gamma = np.asarray(repeat), np.asarray(discount)
    if budget.shape not in ((), batch) or budget.dtype.kind not in "iu" or (budget < 0).any():
        raise ValueError("expected nonnegative integer repeat")
    if gamma.shape not in ((), batch) or gamma.dtype.kind not in "iuf" or not ((gamma >= 0) & (gamma <= 1)).all():
        raise ValueError("expected discount in [0, 1]")
    budget = np.broadcast_to(budget.clip(max=np.iinfo(np.int32).max).astype(np.int32), batch)
    gamma = np.broadcast_to(gamma.astype(np.float32), batch)
    steps = max(1, reward.shape[1])
    tail = obs.shape[2:]
    if not reward.shape[1]:
        reward = np.zeros(batch + (steps,), np.float32)
        terminated = truncated = valid = np.zeros(reward.shape, bool)
    if not obs.size:
        obs = np.zeros(batch + (steps, max(1, prod(tail))), np.float32)
    state = batch + (max(1, prod(tail)),)
    return _Data(len(reward), np.float32, reward, terminated, truncated, obs, valid, budget, gamma,
                 np.empty(batch, np.float32), np.empty(batch, np.int64),
                 np.empty(batch, bool), np.empty(batch, bool), np.empty(state, np.float32),
                 np.empty(state, np.float32), np.empty(batch, bool))


def emit(cx, nstep, width):
    """Commit an event atomically under its lane's pre-event eligibility."""
    fields = cx.fields
    total, steps, stop, timeout, last, final, ended = (fields[name] for name in BINDING.writes)
    for tile in (total, steps, stop, timeout, last, ended):
        cx.issue("fill", tile, tile, 0)
    weight = cx.temp(1, 1)
    ones = cx.temp(width, 1)
    cx.issue("fill", weight, weight, 1.)
    cx.issue("fill", ones, ones, 1.)
    mask = cx.temp(width, 1)
    for index in range(nstep):
        room = cx.binary("greater", fields["repeat"], steps)
        active = cx.binary("greater", fields["valid"].rows(index, 1), ended)
        take = cx.binary("mul", room, active)
        cx.release(active)
        cx.release(room)
        safe = cx.select(take, fields["rewards"].rows(index, 1), 0.)
        cx.issue("mul", safe, safe, weight)
        cx.issue("add", total, total, safe)
        cx.release(safe)
        next_weight = cx.binary("mul", weight, fields["discount"])
        cx.issue("copy_if", weight, next_weight, take)
        cx.release(next_weight)
        cx.issue("add", steps, steps, take)
        cx.issue("copy_if", stop, fields["stops"].rows(index, 1), take)
        cx.issue("copy_if", timeout, fields["timeouts"].rows(index, 1), take)
        cx.issue("add", ended, stop, timeout)
        cx.issue("ge", ended, ended, 1)
        cx.issue("mul_rows", mask, ones, take)
        cx.issue("copy_if", last, fields["obs"].rows(index * width, width), mask)
        cx.release(take)
    cx.issue("mul_rows", mask, ones, ended)
    cx.issue("fill", final, final, 0.)
    cx.issue("copy_if", final, last, mask)
    for tile in (weight, ones, mask):
        cx.release(tile)


def build(nstep, obs_shape=(), G=1):
    """Specialize only the static substep bound and flattened observation size."""
    if nstep < 0 or any(size < 0 for size in obs_shape):
        raise ValueError("negative event dimension")
    width = max(1, prod(obs_shape))
    count = max(1, nstep)
    cx = Context(G)
    rows = (count, count, count, count * width, count, 1, 1, 1, 1, 1, 1, width, width, 1)
    for name, length in zip(BINDING.reads + BINDING.writes, rows, strict=True):
        cx.fields[name] = cx.temp(length, 1, nl.int32 if name in _INTEGERS else nl.float32)
    emit(cx, nstep, width)
    shapes, dtypes, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    nreads = len(BINDING.reads)
    cx.instructions["DMA"] = len(rows)

    @nki.jit
    def kernel(rewards, stops, timeouts, obs, valid, repeat, discount):
        slots = [nl.ndarray(shapes[index], dtypes[index], buffer=nl.sbuf) for index in range(len(shapes))]
        inputs = (rewards, stops, timeouts, obs, valid, repeat, discount)
        for index in range(nreads):
            nisa.dma_copy(dst=slots[index], src=inputs[index])
        execute_ops(slots, ops)
        results = []
        for index in range(nreads, len(rows)):
            output = nl.ndarray(shapes[index], dtypes[index], buffer=nl.shared_hbm)
            nisa.dma_copy(dst=output, src=slots[index])
            results.append(output)
        return tuple(results)

    inputs = tuple(np.int32 if name in _INTEGERS else np.float32 for name in BINDING.reads)
    return Kernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions, cx.slot_bytes,
                  kernel, shapes[:nreads], input_dtypes=inputs)


def action_repeat_reduce(reward, terminated, truncated, obs, valid, repeat, discount=1.0):
    data = bind(reward, terminated, truncated, obs, valid, repeat, discount)
    tail = obs.shape[2:]
    result = build(reward.shape[1], tail).simulate(data)
    shape = (len(reward), *tail)
    return ActionRepeatResult(result.reward, result.steps, result.terminated, result.truncated,
                              result.observation[:, :prod(tail)].reshape(shape),
                              result.final_observation[:, :prod(tail)].reshape(shape), result.final_valid)
