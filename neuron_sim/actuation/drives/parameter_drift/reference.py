"""Exact mean-reverting parameter transitions driven by external innovations."""

import numpy as np


def parameter_drift(baseline, bias, innovation, dt, tau, sigma, bounds, *, group=None,
                    enabled=True, frozen=False, reset=False, restore=False):
    """Return (bounded parameter, next bias), both (E, P), without mutating inputs.

    baseline, positive time constant tau and stationary deviation sigma are
    (P,), bounds are inclusive (P, 2), bias is (E, P), dt is scalar or (E,).
    group[P] indexes columns of unit innovations (E, G); default G=P in order.
    For r=dt/tau, bias evolves as exp(-r)*bias + sigma*sqrt(1-exp(-2r))*z.
    Only the published sum of baseline and bias is clipped.

    All switches accept a boolean or (E,) mask; enabled and frozen also accept
    (E, P). Reset clears history before the step. Restore clears it and skips
    the step. Disabled entries show baseline while retaining history; frozen
    or zero-time entries show the held value. Zero sigma still permits decay.
    """
    if bias.ndim != 2 or bias.dtype not in (np.float32, np.float64):
        raise ValueError('expected a float32 or float64 bias matrix')
    nenv, nparam = bias.shape
    dtype = bias.dtype
    if innovation.ndim != 2 or innovation.shape[0] != nenv or innovation.dtype != dtype:
        raise ValueError('expected innovations of the same precision and batch size')
    baseline, tau, sigma, bounds, dt = (np.asarray(field, dtype=dtype)
                                        for field in (baseline, tau, sigma, bounds, dt))
    if any(field.shape != (nparam,) for field in (baseline, tau, sigma)) or bounds.shape != (nparam, 2):
        raise ValueError('expected one baseline, tau, sigma and bounds pair per parameter')
    if not np.all(np.isfinite(baseline) & (bounds[:, 0] <= baseline) & (baseline <= bounds[:, 1])):
        raise ValueError('baseline must be finite and within bounds')
    if not np.all(np.isfinite(tau) & (tau > 0) & np.isfinite(sigma) & (sigma >= 0)):
        raise ValueError('expected finite positive tau and finite nonnegative sigma')
    if dt.shape not in ((), (nenv,)) or not np.all(np.isfinite(dt) & (dt >= 0)):
        raise ValueError('expected a finite nonnegative scalar or per-environment step')
    dt = dt.reshape(-1, 1)
    if group is None:
        if innovation.shape[1] != nparam:
            raise ValueError('expected one innovation per parameter without group')
    else:
        group = np.asarray(group)
        if (group.shape != (nparam,) or group.dtype.kind not in 'iu'
                or np.any(group < 0) or np.any(group >= innovation.shape[1])):
            raise ValueError('invalid innovation column indices')
        innovation = innovation[:, group]

    def mask(value, per_parameter=False):
        value = np.asarray(value)
        if value.dtype != np.bool_:
            raise ValueError('expected a boolean mask')
        if per_parameter and value.shape == bias.shape:
            return value
        if value.shape not in ((), (nenv,)):
            raise ValueError('expected a scalar or per-environment mask')
        return value.reshape(-1, 1)

    enabled, frozen = mask(enabled, True), mask(frozen, True)
    reset, restore = mask(reset), mask(restore)
    active = enabled & ~frozen & ~restore & (dt > 0)
    history = np.where(reset | restore, dtype.type(0), bias)
    with np.errstate(over='ignore', under='ignore'):
        rate = dt / tau
        scale = sigma * np.sqrt(-np.expm1(-2 * rate))
        increment = np.zeros_like(bias)
        np.multiply(scale, innovation, out=increment, where=active & (sigma > 0))
        next_bias = np.where(active, np.exp(-rate) * history + increment, history)
        value = np.clip(baseline + next_bias, *bounds.T)
    return np.where(enabled & ~restore, value, baseline), next_bias
