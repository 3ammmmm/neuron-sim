"""Single-frame batched control transitions."""

from typing import NamedTuple

import numpy as np

BEFORE, ACTIVE, DONE = range(3)


class InterpolationHistory(NamedTuple):
    origin: np.ndarray
    target: np.ndarray
    start: np.ndarray
    end: np.ndarray
    time: np.ndarray


class InterpolationResult(NamedTuple):
    ctrl: np.ndarray
    phase: np.ndarray
    history: InterpolationHistory


def interpolate(current, target, time, start, end, *, mode="linear", history=None, reset_ids=()):
    """Sample a batch of [start, end] commands without modifying inputs.

    Supply (nenv, nu) current output and target, and (nenv,) timestamps,
    all of one float precision. Carry ctrl as current and history as history.
    A changed target or interval starts a new segment from current; otherwise
    retain the original anchor. Reset rows discard history and use the supplied
    post-reset current. Only those rows may rewind time.

    BEFORE holds the anchor, ACTIVE covers [start, end), and DONE holds the
    target from end onward (an instant step for start == end). Use one mode
    throughout a segment: linear or cubic smoothstep ("smooth").
    """
    if mode not in ("linear", "smooth"):
        raise ValueError("mode must be linear or smooth")
    if current.ndim != 2 or current.dtype not in (np.float32, np.float64):
        raise ValueError("current must be a float32 or float64 control frame")
    nenv = current.shape[0]
    command = InterpolationHistory(current, target, start, end, time)
    for state in (command,) if history is None else (command, history):
        for name, value in zip(InterpolationHistory._fields, state, strict=True):
            shape = current.shape if name in ("origin", "target") else (nenv,)
            if value.shape != shape or value.dtype != current.dtype:
                raise ValueError(f"{name} must match batch shape and precision")
            if not np.isfinite(value).all():
                raise ValueError(f"{name} must be finite")
        if np.any(state.end < state.start):
            raise ValueError("end precedes start")
    ids = np.asarray(reset_ids)
    if ids.ndim != 1 or (ids.size and ids.dtype.kind not in "iu"):
        raise ValueError("reset_ids must be a one-dimensional integer sequence")
    if np.any(ids < 0) or np.any(ids >= nenv):
        raise IndexError("reset_ids outside batch")

    origin = current.copy()
    if history is not None:
        reset = np.zeros(nenv, dtype=bool)
        reset[ids.astype(np.intp, copy=False)] = True
        if np.any((time < history.time) & ~reset):
            raise ValueError("time rewind requires reset")
        keep = ~reset & (start == history.start) & (end == history.end)
        keep &= np.all(target == history.target, axis=1)
        origin[keep] = history.origin[keep]

    done = time >= end
    active = (time >= start) & ~done
    phase = np.full(nenv, BEFORE, dtype=np.int32)
    phase[active] = ACTIVE
    phase[done] = DONE
    ctrl = origin.copy()
    ctrl[done] = target[done]
    inside = active & (time > start)
    weight = (time[inside] - start[inside]) / (end[inside] - start[inside])
    if mode == "smooth":
        weight = weight * weight * (3 - 2 * weight)
    ctrl[inside] += weight[:, None] * (target[inside] - origin[inside])
    state = InterpolationHistory(origin, target.copy(), start.copy(), end.copy(), time.copy())
    return InterpolationResult(ctrl, phase, state)
