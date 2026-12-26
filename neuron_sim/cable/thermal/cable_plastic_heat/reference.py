"""Explicit plastic heating at prescribed cable configurations."""

from typing import NamedTuple

import numpy as np

from neuron_sim.cable.core.cable_plastic_stretch import reference as cable_plastic_stretch


class CablePlasticHeat(NamedTuple):
    trial_tension: np.ndarray
    yielded: np.ndarray
    tension: np.ndarray
    plastic_stretch: np.ndarray
    plastic_increment: np.ndarray
    elastic_energy: np.ndarray
    viscous_work: np.ndarray
    plastic_work: np.ndarray
    edge_heat: np.ndarray
    node_heat: np.ndarray
    thermostat_heat: np.ndarray
    temperature: np.ndarray
    next_reference_length: np.ndarray
    next_rest_length: np.ndarray


def run(position, edges, reference_length, stiffness, yield_tension, hardening, plastic_stretch,
        temperature, heat_capacity, heat_fraction, expansion, reference_temperature, *,
        fixed_temperature=False, valid=True, damping=0, extension_rate=0, dt=1) -> CablePlasticHeat:
    """Advance plastic stretch and temperature; keep the original reference inputs fixed.

    position is (nenv, nnode, 3); temperatures, capacities and thermostat mask
    broadcast to (nenv, nnode), other fields to (nenv, nedge). extension_rate
    is the signed axial rate relative to thermal expansion. The parallel
    dashpot dissipates only on taut segments and does not drive plastic flow.
    During isothermal elastic unloading the drop in elastic_energy is returned.

    Split converted work in proportion to endpoint heat capacities. node_heat
    includes the share removed by thermostats. Thermal expansion applies to
    original length only; next_rest_length also includes permanent stretch.
    """
    if position.ndim != 3 or position.shape[-1] != 3 or position.dtype not in (np.float32, np.float64):
        raise ValueError('expected float32 or float64 positions of shape (nenv, nnode, 3)')
    edges = np.asarray(edges)
    if edges.ndim != 2 or edges.shape[1] != 2 or edges.dtype.kind not in 'iu':
        raise ValueError('expected integer edges of shape (nedge, 2)')
    if np.any(edges < 0) or np.any(edges >= position.shape[1]):
        raise ValueError('node index out of range')
    nodes = position.shape[:2]
    segments = (len(position), len(edges))

    def field(value, shape):
        array = np.broadcast_to(np.asarray(value, dtype=position.dtype), shape)
        if not np.isfinite(array).all():
            raise ValueError('expected finite material and state fields')
        return array

    temperature, capacity, baseline = (field(value, nodes) for value in
                                       (temperature, heat_capacity, reference_temperature))
    original, expansion, fraction, history, damping, rate, dt = (
        field(value, segments) for value in
        (reference_length, expansion, heat_fraction, plastic_stretch, damping, extension_rate, dt)
    )
    fixed = np.broadcast_to(fixed_temperature, nodes)
    if fixed.dtype != np.bool_:
        raise ValueError('expected a boolean thermostat mask')
    if np.any(capacity <= 0) or np.any(original <= 0) or np.any((fraction < 0) | (fraction > 1)):
        raise ValueError('expected positive capacity and length, heat fraction in [0, 1]')
    if np.any(damping < 0) or np.any(dt < 0):
        raise ValueError('expected nonnegative damping and timestep')
    start, end = edges.T

    def thermal_length(state):
        change = state - baseline
        length = original + original * expansion * (0.5 * (change[:, start] + change[:, end]))
        if np.any(length <= 0) or not np.isfinite(length).all():
            raise ValueError('expected positive finite thermal reference length')
        return length

    response = cable_plastic_stretch.run(position, edges, thermal_length(temperature), stiffness,
                                         yield_tension, hardening, history, valid)
    increment = response.plastic_stretch - history
    work = response.tension * increment
    elastic = 0.5 * response.tension * response.elastic_stretch
    viscous = np.where(response.elastic_stretch > 0, damping * rate * rate * dt, 0)
    heat = fraction * work
    rise = heat / (capacity[:, start] + capacity[:, end])
    received = np.zeros_like(temperature)
    for endpoint in (start, end):
        np.add.at(received, (slice(None), endpoint), rise * capacity[:, endpoint])
    removed = np.where(fixed, received, 0)
    updated = np.where(fixed | (received == 0), temperature, temperature + received / capacity)
    reference = thermal_length(updated)
    return CablePlasticHeat(response.trial_tension, response.yielded, response.tension, response.plastic_stretch,
                            increment, elastic, viscous, work, heat, received, removed, updated,
                            reference, reference + response.plastic_stretch)
