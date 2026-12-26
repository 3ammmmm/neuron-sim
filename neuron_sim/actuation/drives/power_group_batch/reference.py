"""Identity-based DC supply histories and single-step energy accounts."""

from typing import NamedTuple

import numpy as np

from neuron_sim.actuation.drives.drive_dc_bus import reference as drive_dc_bus


class PowerGroupState(NamedTuple):
    group_id: np.ndarray
    energy: np.ndarray
    bus_voltage: np.ndarray
    current: np.ndarray


class PowerGroupResult(NamedTuple):
    state: PowerGroupState
    entry: PowerGroupState
    source_slot: np.ndarray
    bus: drive_dc_bus.BusResult
    draw: np.ndarray
    regen: np.ndarray
    unmet: np.ndarray
    rejected: np.ndarray


def _ids(values, nenv):
    values = np.asarray(values)
    if (values.ndim != 2 or len(values) != nenv or values.dtype.kind not in 'iu'
            or np.any(values < -1) or np.any(values > np.iinfo(np.int64).max)):
        raise ValueError('expected integer IDs per environment, -1 for unused')
    return values.astype(np.int64)


def _index(row):
    lookup = {identity: slot for slot, identity in enumerate(row) if identity >= 0}
    if len(lookup) != np.count_nonzero(row >= 0):
        raise ValueError('duplicate group ID in environment')
    return lookup


def _entry(groups, initial, voltage, previous, reset):
    nenv = len(groups)
    source = np.full(groups.shape, -1, np.intp)
    entry = PowerGroupState(groups, initial.copy(), voltage.copy(), np.zeros_like(initial))
    if previous is not None:
        old = _ids(previous.group_id, nenv)
        if any(field.shape != old.shape or field.dtype != initial.dtype for field in previous[1:]):
            raise ValueError('inconsistent history shape or precision')
        for env, row in enumerate(old):
            lookup = _index(row)
            if not reset[env]:
                source[env] = [lookup.get(identity, -1) for identity in groups[env]]
        rows, slots = np.nonzero(source >= 0)
        for target, history in zip(entry[1:], previous[1:], strict=True):
            target[rows, slots] = history[rows, source[rows, slots]]
    return entry, source


def run(actuator_moment, qvel, candidate_force, group_id, actuator_group, initial_energy, capacity,
        timestep, open_voltage, resistance, drive_budget, regen_budget, drive_efficiency=1,
        regen_efficiency=1, enabled=True, *, previous=None, reset=False) -> PowerGroupResult:
    """Commit one step. Pass result.state as previous; inputs are never updated.

    group_id (env, group) and actuator_group (env, motor) use row-local IDs,
    with -1 for padding or disconnected motors. Live IDs must be unique per
    row; removing an ID drops its history. New IDs and reset (env,) rows
    start at initial_energy and open circuit, with source_slot = -1.
    Parameters follow drive_dc_bus.run in current slot order. Voltage and
    current are snapshots; only entry energy constrains the static circuit.
    Draw and regen are gross accepted electrical joules before netting;
    unmet draw and rejected regen are positive magnitudes, also in joules.
    """
    moment, speed, force = map(np.asarray, (actuator_moment, qvel, candidate_force))
    nenv, nu, nv = moment.shape
    if not nenv or speed.shape != (nenv, nv) or force.shape != (nenv, nu):
        raise ValueError('inconsistent motor state shapes or empty batch')
    groups = _ids(group_id, nenv)
    owners = _ids(actuator_group, nenv)
    reset = np.broadcast_to(reset, (nenv,))
    if owners.shape != force.shape or reset.dtype.kind != 'b':
        raise ValueError('expected one ID per actuator and boolean reset per environment')
    live = groups >= 0

    def parameter(value, pad=0):
        return np.where(live, np.broadcast_to(np.asarray(value, speed.dtype), groups.shape), pad)

    initial, limit = parameter(initial_energy), parameter(capacity)
    if not np.all((initial >= 0) & (initial <= limit)):
        raise ValueError('initial energy outside capacity')
    dt, voltage = parameter(timestep, 1), parameter(open_voltage, 1)
    entry, source = _entry(groups, initial, np.where(live, voltage, 0), previous, reset)
    params = (entry.energy, limit, dt, voltage, parameter(resistance), parameter(drive_budget), parameter(regen_budget))
    motor, generator = (np.broadcast_to(np.asarray(value, speed.dtype), force.shape)
                        for value in (drive_efficiency, regen_efficiency))
    enabled = np.broadcast_to(enabled, force.shape)
    draw, regen, unmet, rejected = (np.zeros_like(initial) for _ in range(4))
    results = []
    for env, row in enumerate(groups):
        lookup = _index(row)
        members = [[] for _ in row]
        for actuator, identity in enumerate(owners[env]):
            if identity == -1:
                continue
            if identity not in lookup:
                raise ValueError('unknown actuator group ID')
            members[lookup[identity]].append(actuator)
        slots = np.full((len(row), max(map(len, members), default=0)), -1, np.intp)
        for slot, indices in enumerate(members):
            slots[slot, :len(indices)] = indices
        batch = slice(env, env + 1)
        bus = drive_dc_bus.run(moment[batch], speed[batch], force[batch], slots,
                               *(field[batch] for field in params), motor[batch], generator[batch], enabled[batch])
        bus.bus_voltage[0, ~live[env]] = 0
        results.append(bus)
        shaft = bus.actuator_velocity[0] * np.where(enabled[env] & (owners[env] >= 0), force[env], 0)
        request = np.where(shaft >= 0, shaft / motor[env], shaft * generator[env])
        for slot, indices in enumerate(members):
            key = env, slot
            accepted = bus.electrical_power[0, indices]
            draw[key] = dt[key] * np.maximum(accepted, 0).sum()
            regen[key] = dt[key] * np.maximum(-accepted, 0).sum()
            excess = dt[key] * (request[indices].sum() - bus.bus_power[0, slot])
            unmet[key], rejected[key] = max(excess, 0), max(-excess, 0)
    bus = drive_dc_bus.BusResult(*(np.concatenate(fields) for fields in zip(*results, strict=True)))
    state = PowerGroupState(groups.copy(), bus.energy, bus.bus_voltage, bus.current)
    return PowerGroupResult(state, entry, source, bus, draw, regen, unmet, rejected)
