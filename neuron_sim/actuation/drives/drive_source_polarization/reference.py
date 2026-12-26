"""Shared Thevenin sources with a parallel RC polarization branch."""

from typing import NamedTuple

import numpy as np


class SourcePolarizationResult(NamedTuple):
    electrical_power: np.ndarray
    bus_power: np.ndarray
    bus_voltage: np.ndarray
    current: np.ndarray
    source_power: np.ndarray
    loss: np.ndarray
    capacitor_power: np.ndarray
    unmet_power: np.ndarray
    history: np.ndarray


def run(requested_power, group_slots, previous, timestep, open_voltage, resistance,
        polarization_resistance, time_constant, voltage_min, voltage_max,
        discharge_limit, charge_limit) -> SourcePolarizationResult:
    """Sample terminal quantities at step start, then hold current for timestep.

    Signed watts (env, drive; positive draw) and previous RC volts (env, group)
    share float32 or float64. Other SI parameters broadcast to previous, with
    nonnegative current magnitudes in A and RC time constant in s. group_slots
    lists unique drive indices per group, padded with -1; unlisted drives are off.

    Use the high-voltage branch of P = I (open_voltage - previous - R I).
    Deliver as much net power as feasible without reversing or exceeding it.
    Otherwise disconnect (also at zero net load): report actual unloaded volts
    even outside the window, and let polarization relax. Local exchange survives;
    only the excess direction is curtailed, proportionally. unmet_power is signed
    group demand minus bus_power. loss includes both resistors; capacitor_power
    is instantaneous stored power, not the interval-average energy change.
    """
    request, previous, slots = map(np.asarray, (requested_power, previous, group_slots))
    dtype = request.dtype
    if dtype not in (np.float32, np.float64) or previous.dtype != dtype:
        raise ValueError('expected matching float32 or float64 state')
    nenv, nu = request.shape
    if slots.ndim != 2 or slots.dtype.kind not in 'iu' or np.any(slots < -1) or np.any(slots >= nu):
        raise ValueError('expected a matrix of drive indices or -1')
    members = slots[slots >= 0]
    if np.unique(members).size != members.size or previous.shape != (nenv, len(slots)):
        raise ValueError('duplicate drive or inconsistent history shape')
    if not np.isfinite(request).all() or not np.isfinite(previous).all():
        raise ValueError('nonfinite state')

    def parameter(value):
        array = np.broadcast_to(np.asarray(value, dtype=dtype), previous.shape)
        if not np.all(np.isfinite(array) & (array >= 0)):
            raise ValueError('expected finite nonnegative parameter')
        return array

    dt, source, series, branch, tau, vmin, vmax, discharge, charge = map(parameter, (
        timestep, open_voltage, resistance, polarization_resistance, time_constant,
        voltage_min, voltage_max, discharge_limit, charge_limit))
    if np.any((source == 0) | (branch == 0) | (tau == 0) | (vmax == 0) | (vmin > vmax)):
        raise ValueError('expected positive source, RC parameters and valid voltage window')

    draw, regen = np.zeros_like(previous), np.zeros_like(previous)
    for group, row in enumerate(slots):
        demand = request[:, row[row >= 0]]
        draw[:, group] = np.maximum(demand, 0).sum(axis=1)
        regen[:, group] = np.maximum(-demand, 0).sum(axis=1)
    net = draw - regen
    idle = source - previous
    lower = np.maximum(-charge, np.divide(idle - vmax, series, out=-charge, where=series > 0))
    upper = np.minimum(discharge, np.divide(idle - np.maximum(vmin, idle / 2), series,
                                            out=discharge.copy(), where=series > 0))
    feasible = (lower <= upper) & ((series > 0) | ((idle >= vmin) & (idle <= vmax) & (idle > 0)))
    low_power = lower * (idle - series * lower)
    high_power = upper * (idle - series * upper)
    target = np.clip(net, low_power, high_power)
    connected = feasible & (target != 0) & (target >= np.minimum(net, 0)) & (target <= np.maximum(net, 0))
    power = np.where(connected, target, 0)
    delta = np.sqrt(np.maximum(idle**2 - 4 * series * power, 0))
    root = (idle + delta) / 2
    current = np.divide(power, root, out=np.zeros_like(power), where=root > 0)
    np.divide(idle - delta, 2 * series, out=current, where=(idle < 0) & connected)
    current = np.where(power == high_power, upper, np.where(power == low_power, lower, current))
    current = np.where(connected, current, 0)
    voltage = idle - series * current

    unmet = net - power
    excess = np.where(unmet > 0, draw, regen)
    budget = np.where(unmet > 0, regen + power, draw - power)
    actual = np.zeros_like(request)
    for group, row in enumerate(slots):
        index = row[row >= 0]
        demand = request[:, index]
        limited = (unmet[:, group, None] != 0) & (np.sign(demand) == np.sign(unmet[:, group, None]))
        share = np.divide(demand, excess[:, group, None], out=np.zeros_like(demand), where=limited)
        actual[:, index] = np.where(limited, share * budget[:, group, None], demand)

    leakage = previous / branch
    loss = series * current**2 + previous * leakage
    stored = previous * (current - leakage)
    history = previous * np.exp(-dt / tau) - branch * current * np.expm1(-dt / tau)
    return SourcePolarizationResult(actual, power, voltage, current, source * current, loss, stored, unmet, history)
