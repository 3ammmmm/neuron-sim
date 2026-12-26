"""Batched control packet reception and timeout fallback."""

from typing import NamedTuple

import numpy as np


class ControlPacketResult(NamedTuple):
    ctrl: np.ndarray
    last_ctrl: np.ndarray
    last_seq: np.ndarray
    last_arrival: np.ndarray
    age: np.ndarray
    accepted: np.ndarray
    timed_out: np.ndarray


def control_packet_state(
    ctrl, seq, arrival, dropped, now, timeout, safe_ctrl, last_ctrl, last_seq, last_arrival, *, reset_ids=()
) -> ControlPacketResult:
    """Process one candidate per environment without changing inputs.

    Use (nenv, nu) controls and (nenv,) vectors; timeout may also be scalar.
    Start last_seq at -1 and last_ctrl and last_arrival at zero. Carry these
    three result fields forward. Reset selected rows before receiving packets.

    Within an episode advance now monotonically. Only strictly newer sequence
    numbers with arrival in [last_arrival, now] count. Future packets are not
    queued; present them again when due. A drop also represents no packet.
    Age is time since accepted arrival, zero for empty history. Empty history
    or age >= timeout selects safe_ctrl without erasing reception history.
    """
    if ctrl.ndim != 2 or ctrl.dtype not in (np.float32, np.float64):
        raise ValueError("ctrl must be a float32 or float64 frame")
    nenv = ctrl.shape[0]
    for frame in (last_ctrl, safe_ctrl):
        if frame.shape != ctrl.shape or frame.dtype != ctrl.dtype:
            raise ValueError("last_ctrl and safe_ctrl must match ctrl shape and precision")
    for name, values, minimum in (("seq", seq, 0), ("last_seq", last_seq, -1)):
        if values.shape != (nenv,) or values.dtype.kind != "i" or np.any(values < minimum):
            raise ValueError(f"{name} must be a signed integer vector with entries >= {minimum}")
    if dropped.shape != (nenv,) or dropped.dtype != np.bool_:
        raise ValueError("dropped must be a boolean vector per batch")
    for times in (arrival, now, last_arrival):
        if times.shape != (nenv,) or times.dtype != ctrl.dtype:
            raise ValueError("time vectors must match ctrl batch and precision")
        if not np.all(np.isfinite(times)) or np.any(times < 0):
            raise ValueError("times must be finite and nonnegative")
    timeout = np.asarray(timeout, dtype=ctrl.dtype)
    if timeout.shape not in ((), (nenv,)) or not np.all(np.isfinite(timeout)) or np.any(timeout < 0):
        raise ValueError("timeout must be a finite nonnegative scalar or per-environment vector")
    ids = np.asarray(reset_ids)
    if ids.ndim != 1 or (ids.size and ids.dtype.kind not in "iu"):
        raise ValueError("reset_ids must be a one-dimensional integer sequence")
    if np.any(ids < 0) or np.any(ids >= nenv):
        raise IndexError("reset_ids outside batch")
    ids = ids.astype(np.intp, copy=False)

    history = last_ctrl.copy()
    sequence = last_seq.astype(np.result_type(last_seq, seq))
    stamp = last_arrival.copy()
    sequence[ids] = -1
    empty = sequence == -1
    history[empty] = 0
    stamp[empty] = 0
    if np.any(now < stamp):
        raise ValueError("now precedes the last accepted arrival")
    accepted = ~dropped & (seq > sequence) & (arrival >= stamp) & (arrival <= now)
    history[accepted] = ctrl[accepted]
    sequence[accepted] = seq[accepted]
    stamp[accepted] = arrival[accepted]
    age = np.where(sequence == -1, 0, now - stamp)
    timed_out = (sequence == -1) | (age >= timeout)
    effective = np.where(timed_out[:, None], safe_ctrl, history)
    return ControlPacketResult(effective, history, sequence, stamp, age, accepted, timed_out)
