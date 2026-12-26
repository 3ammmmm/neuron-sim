"""Adiabatic volume work, heat and simultaneous gas transport on cloth shells."""

from typing import NamedTuple

import numpy as np

from neuron_sim.cloth.loads.cloth_chamber_energy.static import BINDING as BINDING
from neuron_sim.cloth.loads.cloth_chamber_exchange.reference import _geometry, _pairs


class ClothChamberEnergy(NamedTuple):
    previous_volume: np.ndarray
    volume: np.ndarray
    valid: np.ndarray
    work: np.ndarray
    initial_pressure: np.ndarray
    flux: np.ndarray
    transfer: np.ndarray
    energy_transfer: np.ndarray
    gas: np.ndarray
    energy: np.ndarray
    pressure: np.ndarray
    temperature: np.ndarray
    face_force: np.ndarray
    node_force: np.ndarray


def _ratio(numerator, denominator, mask):
    return np.divide(numerator, denominator, out=np.zeros_like(numerator), where=mask)


def _exchange(gas, energy, pressure, valid, openings, conductance, step, exterior, exterior_specific):
    environments, count = gas.shape
    start, end = _pairs(openings, count)
    rows = np.arange(environments)[:, None]
    pressures = np.column_stack((pressure, exterior))
    enabled = np.column_stack((valid, np.ones(environments, dtype=bool)))
    drive = pressures[:, start] - pressures[:, end]
    demand = np.where(enabled[:, start] & enabled[:, end], step * conductance * drive, 0)
    donor = np.where(demand >= 0, start, end)
    receiver = np.where(demand >= 0, end, start)
    outgoing = np.zeros_like(pressures)
    np.add.at(outgoing, (rows, donor), np.abs(demand))
    total = outgoing[:, :count]
    scale = np.ones_like(pressures)
    np.divide(gas, total, out=scale[:, :count], where=total > gas)
    transfer = demand * scale[rows, donor]
    specific = np.column_stack((_ratio(energy, gas, gas > 0), exterior_specific))
    transported = transfer * specific[rows, donor]
    remaining = np.maximum(gas - total, 0)
    retained = energy * _ratio(remaining, gas, gas > 0)

    def receive(amount):
        incoming = np.zeros_like(pressures)
        np.add.at(incoming, (rows, receiver), np.abs(amount))
        return incoming[:, :count]

    return transfer, transported, remaining + receive(transfer), retained + receive(transported)


def cloth_chamber_energy(previous_position, position, faces, sides, gas, energy, heat, openings,
                         conductance, dt, external_pressure=0, external_temperature=1, active=True,
                         *, gas_constant=1, cv=1) -> ClothChamberEnergy:
    """Advance one split step for a single ideal gas with constant R and cv.

    Positions (E,N,3) share triangle indices (F,3). Wind each face once from
    sides[:,0] to sides[:,1]; opening pairs use the same sign and -1 exterior.
    Mass gas and internal energy are (C,) or (E,C). Heat is signed energy per
    step broadcast to (E,C), conductance to (E,O), active to (E,F) for both
    frames. dt and exterior states are scalar or (E,); R and cv are scalars.

    Integrate p dV exactly along a closed adiabatic path (work positive
    out), then add heat to occupied chambers. initial_pressure is before
    exchange. dt scales only the linear pressure-driven mass flow. Outlets
    share the donor inventory proportionally and carry its specific internal
    energy, not enthalpy. No re-export of incoming mass within the step.
    Empty chambers report zero temperature. Either frame invalid freezes
    both inventories, blocks ports and contributes zero gauge pressure.
    """
    if position.ndim != 3 or position.shape[-1] != 3 or previous_position.shape != position.shape:
        raise ValueError('expected matching (env, vertex, 3) positions')
    dtype = position.dtype
    if dtype not in (np.float32, np.float64) or previous_position.dtype != dtype:
        raise TypeError('expected matching float32 or float64 positions')
    if np.ndim(gas) not in (1, 2) or not np.shape(gas)[-1]:
        raise ValueError('expected gas per chamber')
    environments, count = len(position), np.shape(gas)[-1]

    def parameter(value, shape, *, signed=False):
        array = np.broadcast_to(np.asarray(value, dtype=dtype), shape)
        if not np.all(np.isfinite(array)) or (not signed and np.any(array < 0)):
            raise ValueError('expected finite parameters, nonnegative except heat')
        return array

    gas_constant = parameter(gas_constant, ())
    cv = parameter(cv, ())
    if cv == 0 or gas_constant == 0:
        raise ValueError('expected positive gas constant and heat capacity')
    gas = parameter(gas, (environments, count))
    energy = parameter(energy, gas.shape)
    if np.any((gas == 0) & (energy != 0)):
        raise ValueError('empty chambers cannot store internal energy')
    heat = parameter(heat, gas.shape, signed=True)
    step = parameter(dt, (environments,))[:, None]
    exterior = parameter(external_pressure, (environments,))[:, None]
    exterior_specific = cv * parameter(external_temperature, (environments,))
    conductance = parameter(conductance, (environments, len(openings)))
    previous, _, _, _ = _geometry(previous_position, faces, sides, count, active)
    volume, area, minus, plus = _geometry(position, faces, sides, count, active)
    valid = (previous > 0) & (volume > 0)
    exponent = gas_constant / cv
    ratio = np.divide(previous, volume, out=np.ones_like(volume), where=valid)
    adiabatic = energy * ratio ** exponent
    work = energy - adiabatic
    heated = adiabatic + np.where(valid & (gas > 0), heat, 0)
    if np.any(heated < 0):
        raise ValueError('cooling exceeds stored energy')
    initial = _ratio(exponent * heated, volume, valid)
    transfer, transported, mass, updated = _exchange(
        gas, heated, initial, valid, openings, conductance, step, exterior, exterior_specific)
    flux = _ratio(transfer, step, step > 0)
    pressure = _ratio(exponent * updated, volume, valid)
    temperature = _ratio(updated, cv * mass, valid & (mass > 0))
    boundary = np.column_stack((np.where(valid, pressure, exterior), exterior))
    face_force = (boundary[:, minus] - boundary[:, plus])[..., None] * area
    node_force = np.zeros_like(position)
    np.add.at(node_force, (slice(None), faces), face_force[:, :, None, :] / 3)
    return ClothChamberEnergy(previous, volume, valid, work, initial, flux, transfer, transported,
                              mass, updated, pressure, temperature, face_force, node_force)
