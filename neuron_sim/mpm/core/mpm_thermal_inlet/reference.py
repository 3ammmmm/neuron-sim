"""Mass and total enthalpy of well-mixed, independently metered MPM inlets."""

from typing import NamedTuple

import numpy as np

from neuron_sim.mpm.core.mpm_thermal_inlet.static import BINDING as BINDING

from neuron_sim.mpm.thermal.mpm_heat_capacity_curve import reference as curve
from neuron_sim.mpm.core.mpm_inlet_spawn import reference as spawn
from neuron_sim.mpm.domain.mpm_cell_resample.reference import Particles
from neuron_sim.mpm.core.mpm_layout import Layout
from neuron_sim.mpm.core.mpm_open_port.reference import _check


class State(NamedTuple):
    particles: Particles
    particle_temperature: np.ndarray
    specific_enthalpy: np.ndarray
    particle_energy: np.ndarray
    remaining_mass: np.ndarray
    remaining_enthalpy: np.ndarray
    cursor: np.ndarray
    generation: np.ndarray
    stock_material: np.ndarray


class Inlets(NamedTuple):
    flow: spawn.Inlets
    inlet_temperature: np.ndarray
    source_generation: np.ndarray
    arrival_start: np.ndarray
    arrival_stop: np.ndarray


class Curves(NamedTuple):
    knot_temperature: np.ndarray
    specific_heat: np.ndarray
    reference_temperature: np.ndarray
    reference_enthalpy: np.ndarray


class Result(NamedTuple):
    state: State
    entry_inlet: np.ndarray
    count: np.ndarray
    supplied_mass: np.ndarray
    supplied_enthalpy: np.ndarray
    released_mass: np.ndarray
    released_enthalpy: np.ndarray
    discarded_mass: np.ndarray
    discarded_enthalpy: np.ndarray
    momentum: np.ndarray


def run(layout: Layout, state: State, inlets: Inlets, dt, curves: Curves, reset=None) -> Result:
    """Intersect frame-relative arrival windows with [0, dt); only supply is gated by time.

    Disabled templates freeze inventory and cursor. Generation changes (even closed),
    enabled material changes and per-environment reset retire stock before arrivals,
    not existing particles. Zero-rate enabled sources can still drain mixed stock.
    Source arrays are (env, inlet); dt and optional boolean reset are (env,).
    """
    flow, temperature, generation, start, stop = inlets
    rate, initial, samples = flow
    enabled, material = initial.particle_valid, initial.material
    dtype = layout.dtype
    if rate.ndim != 2:
        raise ValueError('expected inlet matrix')
    rows = (layout.nenv, rate.shape[1])
    _check(dt, (layout.nenv,), dtype)
    if reset is None:
        reset = np.zeros(layout.nenv, bool)
    _check(reset, dt.shape, bool)
    for field in state[1:4]:
        _check(field, (layout.nenv, layout.nparticle), dtype)
    for field in (temperature, start, stop, rate, state.remaining_mass, state.remaining_enthalpy):
        _check(field, rows, dtype)
    for field in (generation, state.generation, state.cursor):
        _check(field, rows, np.int64)
    _check(state.stock_material, rows, np.int32)
    _check(material, rows, np.int32)
    _check(enabled, rows, bool)
    if not all(np.isfinite(field).all() for field in (start, stop, dt, rate, state.remaining_mass,
                                                       state.remaining_enthalpy)):
        raise ValueError('nonfinite inlet budget or time')
    if (dt < 0).any() or (stop < start).any() or (rate < 0).any() or (state.remaining_mass < 0).any():
        raise ValueError('invalid interval, rate or mass')
    if ((state.remaining_mass == 0) & (state.remaining_enthalpy != 0)).any():
        raise ValueError('enthalpy without mass')

    retire = reset[:, None] | (generation != state.generation) | (enabled & (material != state.stock_material))
    previous = spawn.State(state.particles, np.where(retire, 0, state.remaining_mass),
                           np.where(retire, 0, state.cursor))
    duration = np.maximum(0, np.minimum(dt[:, None], stop) - np.maximum(0, start))
    metered = flow._replace(mass_rate=np.where(enabled, rate, 0) * duration)
    claims = spawn.run(layout, previous, metered, np.ones_like(dt))
    supplied = claims.supplied_mass
    available = previous.remaining + supplied
    active = enabled & (available > 0)
    incoming = curve.run(np.ones_like(rate), np.where(supplied > 0, temperature, 0),
                         np.zeros_like(rate), material, active, *curves)
    supplied_energy = supplied * incoming.initial_specific_enthalpy
    total = np.where(retire, 0, state.remaining_enthalpy) + supplied_energy
    if not np.isfinite(total).all():
        raise OverflowError('inlet enthalpy overflow')
    specific = np.divide(total, available, out=np.zeros_like(rate), where=active)
    balance = claims.state.remaining
    used = np.where(balance == 0, total, claims.released_mass * specific)
    remaining = total - used

    from_stock = (claims.count > 0) & (previous.remaining > 0)
    reference = np.zeros_like(rate)
    delta = np.zeros_like(rate)
    ids = material[from_stock]
    reference[from_stock] = curves.reference_temperature[ids]
    delta[from_stock] = specific[from_stock] - curves.reference_enthalpy[ids]
    mixed = curve.run(np.ones_like(rate), reference, delta, material, from_stock, *curves)
    particle_temperature, enthalpy, energy = (field.copy() for field in state[1:4])
    dest = np.nonzero(claims.entry_inlet >= 0)
    source = dest[0], claims.entry_inlet[dest]
    particle_temperature[dest] = np.where(from_stock, mixed.particle_temperature, temperature)[source]
    enthalpy[dest] = specific[source]
    energy[dest] = claims.state.particles.particle_mass[dest] * enthalpy[dest]
    updated = State(claims.state.particles, particle_temperature, enthalpy, energy, balance, remaining,
                    claims.state.cursor, generation.copy(), np.where(enabled | retire, material, state.stock_material))
    return Result(updated, claims.entry_inlet, claims.count, supplied, supplied_energy,
                  claims.released_mass, used, np.where(retire, state.remaining_mass, 0),
                  np.where(retire, state.remaining_enthalpy, 0), claims.momentum)
