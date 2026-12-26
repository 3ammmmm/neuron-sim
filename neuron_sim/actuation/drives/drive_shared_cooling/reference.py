"""Backward Euler for winding nodes connected to shared heat sinks."""

from typing import NamedTuple

import numpy as np


class SharedCoolingResult(NamedTuple):
    winding_temperature: np.ndarray
    sink_temperature: np.ndarray
    loss_power: np.ndarray
    ambient_heat: np.ndarray
    available_force: np.ndarray


def run(winding_temperature, sink_temperature, current, dt, group, *, resistance, winding_capacity,
        contact_resistance, sink_capacity, conductance, ambient, force_limit, winding_onset, winding_cutoff,
        sink_onset, sink_cutoff) -> SharedCoolingResult:
    """Advance both temperatures (°C) with constant actual current (A) over dt (s).

    Winding temperature and current are (nenv, nu), sink temperature is
    (nenv, ngroup), all in one float32/64 precision. Integer group (nu,)
    maps each winding to one sink. Parameters broadcast to their node arrays.
    Resistance (ohm) sets I²R loss (W); contact resistance is in K/W,
    capacities in J/K and sink-to-ambient conductance in W/K. Ambient heat
    (J per sink) is positive outwards. Each updated node permits full force
    through onset, then linearly less to zero at cutoff. The tighter of the
    winding and sink fractions scales the drive's nonnegative force limit.
    """
    winding, sink, current, group = map(np.asarray, (winding_temperature, sink_temperature, current, group))
    dtype = winding.dtype
    if winding.ndim != 2 or current.shape != winding.shape or sink.ndim != 2 or sink.shape[0] != winding.shape[0]:
        raise ValueError('inconsistent winding, sink or current shape')
    if dtype not in (np.float32, np.float64) or sink.dtype != dtype or current.dtype != dtype:
        raise ValueError('expected matching float32 or float64 arrays')
    if not all(np.isfinite(field).all() for field in (winding, sink, current)):
        raise ValueError('expected finite temperatures and current')
    if (group.shape != winding.shape[1:] or group.dtype.kind not in 'iu'
            or np.any((group < 0) | (group >= sink.shape[1]))):
        raise ValueError('expected one valid integer sink index per drive')
    dt = np.asarray(dt, dtype=dtype)
    if dt.ndim or not np.isfinite(dt) or dt < 0:
        raise ValueError('expected finite nonnegative scalar dt')

    def parameter(value, shape):
        value = np.asarray(value, dtype=dtype)
        if not np.isfinite(value).all():
            raise ValueError('expected finite parameters')
        return np.broadcast_to(value, shape)

    resistance, winding_capacity, contact_resistance, force_limit, winding_onset, winding_cutoff = (
        parameter(value, winding.shape) for value in
        (resistance, winding_capacity, contact_resistance, force_limit, winding_onset, winding_cutoff))
    sink_capacity, conductance, ambient, sink_onset, sink_cutoff = (
        parameter(value, sink.shape) for value in (sink_capacity, conductance, ambient, sink_onset, sink_cutoff))
    if np.any(winding_capacity <= 0) or np.any(sink_capacity <= 0) or np.any(contact_resistance <= 0):
        raise ValueError('capacities and contact resistance must be positive')
    if np.any(resistance < 0) or np.any(conductance < 0) or np.any(force_limit < 0):
        raise ValueError('resistance, conductance and force limit must be nonnegative')
    if np.any(winding_onset >= winding_cutoff) or np.any(sink_onset >= sink_cutoff):
        raise ValueError('onset must precede cutoff')

    loss = resistance * np.square(current)
    heat = dt * loss
    contact = dt / contact_resistance
    diagonal = winding_capacity + contact
    fraction = contact / diagonal
    cooling = dt * conductance
    sink_diagonal = sink_capacity + cooling
    sink_rhs = cooling * (ambient - sink)
    np.add.at(sink_diagonal.T, group, (fraction * winding_capacity).T)
    np.add.at(sink_rhs.T, group, (fraction * (winding_capacity * (winding - sink[:, group]) + heat)).T)
    updated_sink = np.where(dt == 0, sink, sink + sink_rhs / sink_diagonal)
    change = (heat + contact * (updated_sink[:, group] - winding)) / diagonal
    updated_winding = np.where(dt == 0, winding, winding + change)
    winding_scale = np.clip((winding_cutoff - updated_winding) / (winding_cutoff - winding_onset), 0, 1)
    sink_scale = np.clip((sink_cutoff - updated_sink) / (sink_cutoff - sink_onset), 0, 1)
    available = force_limit * np.minimum(winding_scale, sink_scale[:, group])
    return SharedCoolingResult(updated_winding, updated_sink, loss, cooling * (updated_sink - ambient), available)
