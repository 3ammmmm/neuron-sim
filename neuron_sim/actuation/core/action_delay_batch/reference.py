"""Batched raw-action delay and sampled actuator calibration."""

import numpy as np


def action_delay_batch(ctrl, queue, cursor, delay, gain, bias, ctrlrange, *, disabled=None, reset_ids=()):
    """Return effective ctrl, new queue, next write cursors and bad-control mask.

    ctrl is (nenv, nu) or (nenv, steps, nu); queue is (nenv, capacity, nu).
    cursor and delay are integer vectors in [0, capacity). Reset selected rows
    to zero history and cursor before the first write. Split a sequence at
    resets or sample changes, carrying both returned state arrays forward.

    Apply (nenv, nu) gain and bias at read time, then clip to (nu, 2) bounds.
    A disabled (nu,) or (nenv, nu) mask forces zero even outside the bounds.
    As in actuation, a bad post-limit value zeros the whole environment's
    output for that frame. The boolean mask has shape ctrl.shape[:-1].
    """
    if ctrl.ndim not in (2, 3) or ctrl.dtype not in (np.float32, np.float64):
        raise ValueError("ctrl must be a float32 or float64 frame or sequence")
    nenv, nu = ctrl.shape[0], ctrl.shape[-1]
    if queue.ndim != 3 or queue.shape[::2] != (nenv, nu) or queue.dtype != ctrl.dtype:
        raise ValueError("queue must match ctrl batch, width and precision")
    capacity = queue.shape[1]
    if not capacity:
        raise ValueError("queue must have positive capacity")
    for name, indices in (("delay", delay), ("cursor", cursor)):
        if indices.shape != (nenv,) or indices.dtype.kind not in "iu":
            raise ValueError(f"{name} must be an integer vector per batch")
        if np.any(indices < 0) or np.any(indices >= capacity):
            raise ValueError(f"{name} outside queue")
    ids = np.asarray(reset_ids)
    if ids.ndim != 1 or (ids.size and ids.dtype.kind not in "iu"):
        raise ValueError("reset_ids must be a one-dimensional integer sequence")
    if np.any(ids < 0) or np.any(ids >= nenv):
        raise IndexError("reset_ids outside batch")
    ids = ids.astype(np.intp, copy=False)
    gain, bias, bounds = (np.asarray(value, dtype=ctrl.dtype) for value in (gain, bias, ctrlrange))
    if gain.shape != (nenv, nu) or bias.shape != (nenv, nu):
        raise ValueError("gain and bias must match the control frame")
    if bounds.shape != (nu, 2) or not np.all(bounds[:, 0] <= bounds[:, 1]):
        raise ValueError("expected ordered ctrlrange pairs per actuator")
    if disabled is not None:
        disabled = np.asarray(disabled)
        if disabled.dtype.kind != "b" or disabled.shape not in ((nu,), (nenv, nu)):
            raise ValueError("disabled must be a boolean actuator mask")

    history = queue.copy()
    write = cursor.astype(np.intp)
    lag = delay.astype(np.intp, copy=False)
    history[ids] = 0
    write[ids] = 0
    rows = np.arange(nenv)
    frames = ctrl[:, None, :] if ctrl.ndim == 2 else ctrl
    effective = np.empty_like(frames)
    for step in range(frames.shape[1]):
        history[rows, write] = frames[:, step]
        effective[:, step] = history[rows, (write - lag) % capacity]
        write = (write + 1) % capacity

    with np.errstate(over="ignore", invalid="ignore"):
        effective *= gain[:, None, :]
        effective += bias[:, None, :]
    np.clip(effective, *bounds.T, out=effective)
    if disabled is not None:
        np.copyto(effective, 0, where=disabled[..., None, :])
    effective = effective.reshape(ctrl.shape)
    bad = np.any(~np.isfinite(effective) | (np.abs(effective) > 1e10), axis=-1)
    effective[bad] = 0
    return effective, history, write, bad
