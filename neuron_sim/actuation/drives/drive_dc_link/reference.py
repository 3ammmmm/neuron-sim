"""Batched ideal DC link capacitors with an upper voltage shunt."""

from typing import NamedTuple

import numpy as np


class DCLinkResult(NamedTuple):
    supply_current: np.ndarray
    drive_current: np.ndarray
    regen_current: np.ndarray
    capacitor_current: np.ndarray
    shunt_current: np.ndarray
    charge: np.ndarray
    voltage: np.ndarray
    energy: np.ndarray
    energy_change: np.ndarray
    supply_work: np.ndarray
    drive_work: np.ndarray
    regen_work: np.ndarray
    shunt_work: np.ndarray


def run(voltage, capacitance, voltage_limit, group_id, supply_current, drive_current, regen_current,
        timestep, *, connected=True) -> DCLinkResult:
    """Advance one constant-current interval (SI); pass voltage to the next call.

    Voltage (env, group) and the three nonnegative current magnitudes
    (env, branch) share float32 or float64. Static group_id maps each branch
    to one capacitor; -1 or a false connected mask opens all its channels.
    Capacitance and ceiling broadcast over voltage, connected over currents.

    Supply and regeneration inject charge, drives withdraw it. Share a
    shortage at zero volts proportionally among drives; divert surplus at
    the ceiling to the shunt. Currents are interval averages. All discrete
    works use the mean of the two terminal voltages, so input work equals
    drive plus shunt work plus the change in stored energy. Channel currents
    and works are per branch; capacitor and shunt quantities are per group.
    """
    voltage = np.asarray(voltage)
    dtype = voltage.dtype
    if voltage.ndim != 2 or dtype not in (np.float32, np.float64):
        raise ValueError('expected float32 or float64 voltage matrix')
    groups = np.asarray(group_id)
    if (groups.ndim != 1 or groups.dtype.kind not in 'iu' or np.any(groups < -1)
            or np.any(groups >= voltage.shape[1])):
        raise ValueError('invalid branch group id')
    shape = (len(voltage), len(groups))
    mask = np.asarray(connected)
    if mask.dtype.kind != 'b':
        raise ValueError('expected boolean connection mask')
    active = np.broadcast_to(mask, shape) & (groups >= 0)

    def channel(value):
        array = np.asarray(value)
        if array.shape != shape or array.dtype != dtype:
            raise ValueError('inconsistent branch shape or precision')
        current = np.where(active, array, 0)
        if not np.all(np.isfinite(current) & (current >= 0)):
            raise ValueError('expected finite nonnegative active currents')
        return current

    supply, drive, regen = map(channel, (supply_current, drive_current, regen_current))
    dt = np.asarray(timestep, dtype=dtype)
    cap, limit = (np.broadcast_to(np.asarray(value, dtype=dtype), voltage.shape)
                  for value in (capacitance, voltage_limit))
    if dt.ndim or not np.isfinite(dt) or dt <= 0 or not np.all(np.isfinite(cap) & (cap > 0)):
        raise ValueError('expected positive finite timestep and capacitance')
    if not np.all(np.isfinite(limit) & (voltage >= 0) & (voltage <= limit)):
        raise ValueError('voltage outside finite link limits')

    listed = groups >= 0
    index = groups[listed]
    incoming = np.zeros_like(voltage)
    demand = np.zeros_like(voltage)
    np.add.at(incoming.T, index, (supply[:, listed] + regen[:, listed]).T)
    np.add.at(demand.T, index, drive[:, listed].T)
    net = incoming - demand
    discharge = cap * voltage / dt
    room = cap * (limit - voltage) / dt
    scale = np.divide(incoming + discharge, demand, out=np.ones_like(demand), where=net < -discharge)
    drive[:, listed] *= scale[:, index]
    shunt = np.maximum(net - room, 0)
    current = np.clip(net, -discharge, room)
    end = np.clip(voltage + current * dt / cap, 0, limit)
    end = np.where(net >= room, limit, np.where(net <= -discharge, 0, end))
    mean = (voltage + end) / 2
    terminal = np.zeros(shape, dtype=dtype)
    terminal[:, listed] = mean[:, index]
    charge = cap * end
    return DCLinkResult(supply, drive, regen, current, shunt, charge, end, charge * end / 2,
                        current * dt * mean, supply * dt * terminal, drive * dt * terminal,
                        regen * dt * terminal, shunt * dt * mean)
