"""Single-frame policy actions to batched scalar control slots."""

from typing import NamedTuple

import numpy as np


class Route(NamedTuple):
    source: int
    ctrladr: int
    interval: tuple[float, float] | None = None


class Slot(NamedTuple):
    mode: str = "direct"
    merge: str = "single"
    unmapped: str = "baseline"
    disabled: str = "zero"


def action_routing(action, baseline, routes, slots, ctrlrange, *, disabled=None, reset_ids=()):
    """Return (ctrl, clipped, valid) of shape (nenv, nu), without changing inputs.

    action is (nenv, na); baseline is (nenv, nu) in the same precision.
    Declare one Slot per ctrl address. Route.interval maps normalized [-1, 1]
    affinely to physical units; None passes through an already physical input.
    'single' rejects collisions, 'sum' adds in declaration order, 'last' uses
    only the last source. 'position_delta' adds baseline once after merging;
    'velocity' and 'direct' are absolute targets in their respective units.
    Clip to (nu, 2) ctrlrange after merging (use +/-inf for unlimited slots).
    clipped includes normalization saturation of any contributing input.

    Unmapped and dynamically disabled slots use 'baseline' or 'zero' without
    clipping. disabled is a boolean (nu,) or (nenv, nu) mask. Reset rows always
    restore baseline. All fallback paths clear both bits; nonfinite sources
    or nonfinite merged targets invalidate just their slot and restore baseline.
    """
    if action.ndim != 2 or action.dtype not in (np.float32, np.float64):
        raise ValueError("action must be a float32 or float64 matrix")
    nenv, width = action.shape
    nu = len(slots)
    if baseline.shape != (nenv, nu) or baseline.dtype != action.dtype or not np.isfinite(baseline).all():
        raise ValueError("baseline must be finite and match batch, slots and precision")
    bounds = np.asarray(ctrlrange, dtype=action.dtype)
    if (bounds.shape != (nu, 2) or not np.all(bounds[:, 0] <= bounds[:, 1])
            or np.any(bounds[:, 0] == np.inf) or np.any(bounds[:, 1] == -np.inf)):
        raise ValueError("expected ordered ctrlrange per control slot")
    ids = np.asarray(reset_ids)
    if ids.ndim != 1 or (ids.size and ids.dtype.kind not in "iu"):
        raise ValueError("reset_ids must be an integer vector")
    if np.any(ids < 0) or np.any(ids >= nenv):
        raise IndexError("reset_ids outside batch")
    reset = np.zeros(nenv, dtype=bool)
    reset[ids.astype(np.intp)] = True
    if disabled is None:
        disabled = np.zeros(nu, dtype=bool)
    disabled = np.asarray(disabled)
    if disabled.dtype.kind != "b" or disabled.shape not in ((nu,), baseline.shape):
        raise ValueError("disabled must be a boolean slot mask")
    disabled = np.broadcast_to(disabled, baseline.shape)

    grouped = [[] for slot in slots]
    for source, adr, interval in routes:
        for index, size in ((source, width), (adr, nu)):
            if not isinstance(index, (int, np.integer)) or isinstance(index, bool) or not 0 <= index < size:
                raise ValueError("invalid route index")
        if interval is not None:
            interval = np.asarray(interval, dtype=action.dtype)
            if interval.shape != (2,) or not np.isfinite(interval).all() or interval[0] > interval[1]:
                raise ValueError("expected a finite ordered interval")
        grouped[adr].append((source, interval))

    ctrl = baseline.copy()
    clipped = np.zeros_like(ctrl, dtype=bool)
    valid = np.zeros_like(clipped)
    for adr, slot in enumerate(slots):
        if slot.mode not in ("position_delta", "velocity", "direct") or slot.merge not in ("single", "sum", "last"):
            raise ValueError("unknown mode or merge rule")
        if slot.unmapped not in ("baseline", "zero") or slot.disabled not in ("baseline", "zero"):
            raise ValueError("unknown fallback")
        inputs = grouped[adr]
        if len(inputs) > 1 and slot.merge == "single":
            raise ValueError("multiple sources require an explicit merge rule")
        off = disabled[:, adr]
        if slot.disabled == "zero":
            ctrl[off & ~reset, adr] = 0
        active = ~off & ~reset
        if not inputs:
            if slot.unmapped == "zero":
                ctrl[active, adr] = 0
            continue
        if slot.merge == "last":
            inputs = inputs[-1:]
        target = np.zeros(nenv, dtype=action.dtype)
        saturated = np.zeros(nenv, dtype=bool)
        with np.errstate(over="ignore", invalid="ignore"):
            for source, interval in inputs:
                value = action[:, source]
                active &= np.isfinite(value)
                if interval is not None:
                    lower, upper = interval
                    saturated |= np.abs(value) > 1
                    unit = np.clip(value, -1, 1)
                    value = lower * ((1 - unit) * 0.5) + upper * ((1 + unit) * 0.5)
                target += value
            if slot.mode == "position_delta":
                target += baseline[:, adr]
        active &= np.isfinite(target)
        limited = np.clip(target, *bounds[adr])
        ctrl[active, adr] = limited[active]
        clipped[:, adr] = active & (saturated | (target != limited))
        valid[:, adr] = active
    return ctrl, clipped, valid
