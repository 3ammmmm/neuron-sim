"""Local electrothermal stage, not registered with runtime.layout.

Bind actuator_moment from transmission.run and qvel from the same Data.
Replace (do not add to) actuator_force and qfrc_actuator for these drives.
Feed local current, temperature and bus_voltage back together on the next
call; initialize to zero, ambient and source_voltage. Do not also advance
motor_current, drive_thermal or drive_dc_bus for the same winding.
"""

from typing import NamedTuple

import numpy as np


class ElectrothermalResult(NamedTuple):
    actuator_velocity: np.ndarray
    voltage: np.ndarray
    available_current: np.ndarray
    current: np.ndarray
    actuator_force: np.ndarray
    qfrc_actuator: np.ndarray
    copper_loss: np.ndarray
    cooling_power: np.ndarray
    temperature: np.ndarray
    electrical_power: np.ndarray
    group_power: np.ndarray
    bus_current: np.ndarray
    bus_voltage: np.ndarray
    bad_env: np.ndarray


def run(actuator_moment, qvel, voltage, current, temperature, bus_voltage, group, timestep, *,
        resistance, inductance, torque_constant, current_limit, ambient, capacity, conductance,
        onset, cutoff, source_voltage, bus_resistance, enabled=True) -> ElectrothermalResult:
    """Advance one positive interval (s) with frozen speed and supply.

    Data share float32 or float64. Moment is (env, nu, nv), qvel and
    qfrc_actuator (env, nv), bus_* and group_power (env, ngroup), bad_env
    (env,), other fields (env, nu). Static group[nu] indexes buses. Model
    parameters are scalar or per drive (source_voltage and bus_resistance
    per bus). Boolean enabled broadcasts over drives.

    Scale rated amps by old bus/source voltage and a linear ramp from 1
    at onset to 0 at cutoff (deg C). Clip requested volts to the old bus,
    solve the RL step (L=0: steady state), then clamp signed end current.
    SI torque and back-EMF constants coincide. Hold end-current copper
    watts fixed in the exact lumped thermal step (J/K, W/K); cooling_power
    is the signed heat flow at entry, not an additional energy debit.

    An ideal converter draws signed terminal watts / old bus volts (zero
    when unpowered). Net regeneration offsets demand but excess is shunted.
    Ohmic droop affects only the NEXT step. Disabled windings open and
    hold temperature. Invalid active data or nonfinite results zero the
    entire row and set bad_env; reset such rows before reuse.
    """
    moment, speed, command, previous, start, supply = map(
        np.asarray, (actuator_moment, qvel, voltage, current, temperature, bus_voltage))
    dtype = speed.dtype
    if dtype not in (np.float32, np.float64) or any(
            field.dtype != dtype for field in (moment, command, previous, start, supply)):
        raise ValueError('expected matching float32 or float64 data')
    nenv, nu, nv = moment.shape
    if speed.shape != (nenv, nv) or any(field.shape != (nenv, nu) for field in (command, previous, start)):
        raise ValueError('inconsistent transmission or drive shapes')
    if supply.ndim != 2 or supply.shape[0] != nenv:
        raise ValueError('expected (env, ngroup) bus voltage')
    groups = supply.shape[1]
    group = np.asarray(group)
    if group.shape != (nu,) or group.dtype.kind not in 'iu' or np.any((group < 0) | (group >= groups)):
        raise ValueError('invalid drive to bus mapping')
    active = np.broadcast_to(enabled, start.shape)
    if active.dtype != np.bool_:
        raise ValueError('expected boolean enabled')
    dt = np.asarray(timestep, dtype=dtype)
    if dt.ndim or not np.isfinite(dt) or dt <= 0:
        raise ValueError('expected positive scalar timestep')

    def parameter(value, size=nu):
        array = np.asarray(value, dtype=dtype)
        if not np.isfinite(array).all():
            raise ValueError('nonfinite model parameter')
        return np.broadcast_to(array, (size,))

    resistance, inductance, constant, limit, ambient, capacity, conductance, onset, cutoff = map(
        parameter, (resistance, inductance, torque_constant, current_limit, ambient, capacity, conductance,
                    onset, cutoff))
    source = parameter(source_voltage, groups)
    internal = parameter(bus_resistance, groups)
    if np.any((resistance <= 0) | (inductance < 0) | (constant < 0) | (limit < 0)):
        raise ValueError('invalid winding parameters')
    if np.any((capacity <= 0) | (conductance < 0) | (onset >= cutoff)):
        raise ValueError('invalid thermal parameters')
    if np.any((source <= 0) | (internal < 0)):
        raise ValueError('invalid supply parameters')

    moment = np.where(active[..., None], moment, 0)
    command = np.where(active, command, 0)
    previous = np.where(active, previous, 0)
    bad = ((supply < 0) | (supply > source)).any(axis=1)

    def invalid(field):
        return ~np.isfinite(field).all(axis=tuple(range(1, field.ndim)))

    for field in (moment, speed, command, previous, start, supply):
        bad |= invalid(field)
    with np.errstate(over='ignore', invalid='ignore', divide='ignore'):
        velocity = (moment @ speed[..., None])[..., 0]
        bus = supply[:, group]
        applied = np.clip(command, -bus, bus)
        scale = np.clip((cutoff - start) / (cutoff - onset), 0, 1)
        available = np.where(active, limit * scale * (bus / source[group]), 0)
        steady = (applied - constant * velocity) / resistance
        dynamic = inductance > 0
        exponent = -dt * resistance / np.where(dynamic, inductance, 1)
        transient = previous * np.exp(exponent) - steady * np.expm1(exponent)
        current = np.clip(np.where(dynamic, transient, steady), -available, available)
        force = constant * current
        load = (moment.swapaxes(1, 2) @ force[..., None])[..., 0]
        loss = resistance * current**2
        cooling = np.where(active, conductance * (start - ambient), 0)
        rate = dt / capacity
        decay = conductance * rate
        gain = np.divide(-np.expm1(-decay), conductance, out=rate, where=decay != 0)
        updated = np.where(active, start + gain * (loss - cooling), start)
        power = applied * current
        demand = np.zeros_like(supply)
        np.add.at(demand.T, group, power.T)
        draw = np.divide(demand, supply, out=np.zeros_like(supply), where=supply > 0)
        next_bus = np.clip(source - internal * draw, 0, source)

    outputs = (velocity, applied, available, current, force, load, loss, cooling, updated, power,
               demand, draw, next_bus)
    for field in outputs:
        bad |= invalid(field)
    return ElectrothermalResult(*(np.where(bad[:, None], 0, field) for field in outputs), bad)
