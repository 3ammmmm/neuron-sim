"""Identity-aware initialization and one electrothermal frame on shared supplies."""

from typing import NamedTuple

import numpy as np

KEEP, COLD, POINT, RESTORE = range(4)


class DriveState(NamedTuple):
    current: np.ndarray
    temperature: np.ndarray
    energy: np.ndarray


class DriveSnapshot(NamedTuple):
    env_id: np.ndarray
    episode: np.ndarray
    state: DriveState


class JointInitResult(NamedTuple):
    initial: DriveState
    history: DriveSnapshot
    voltage: np.ndarray
    actuator_force: np.ndarray
    qfrc_actuator: np.ndarray
    copper_loss: np.ndarray
    electrical_power: np.ndarray
    bus_power: np.ndarray
    bad_env: np.ndarray


def run(previous, episode, mode, actuator_moment, qvel, voltage, group, timestep, *,
        resistance, inductance, torque_constant, current_limit, ambient, heat_capacity,
        conductance, onset, cutoff, capacity, voltage_limit, drive_budget, regen_budget,
        point=None, history=None) -> JointInitResult:
    """Select entry states, then advance selected groups without mutating inputs.

    previous defines target row order. Snapshots have integer env_id (E,),
    episode (E,G), current and temperature (E,M), energy (E,G). Target
    episode and mode broadcast to (E,G); group (M,) maps motors to supplies.
    KEEP freezes a group, COLD uses zero A, ambient deg C and full J, POINT
    takes a row-aligned DriveState, RESTORE looks up a unique history row by
    env_id (default previous) and requires the requested episode per group.
    Missing sources or invalid active values reject the whole environment:
    retain previous metadata/state and emit zero frame outputs.

    Motor parameters broadcast to (E,M), supply parameters from capacity
    onward to (E,G). SI units. A point must respect entry thermal and net
    terminal watt limits. Restored winding memory need only respect rated
    amps: the last frame may have crossed a thermal threshold or emptied
    storage. Clip volts before the constant-speed RL step. Derate at entry,
    then proportionally curtail only excess draw or return on an ideal bus.
    End current determines torque, terminal power and constant copper heat.
    """
    moment, speed, command = map(np.asarray, (actuator_moment, qvel, voltage))
    nenv, motors, dofs = moment.shape
    dtype = speed.dtype
    motor_shape = (nenv, motors)
    supply_shape = previous.state.energy.shape
    if len(supply_shape) != 2 or supply_shape[0] != nenv or speed.shape != (nenv, dofs):
        raise ValueError('inconsistent batch shapes')
    if dtype not in (np.float32, np.float64) or moment.dtype != dtype or command.dtype != dtype:
        raise ValueError('expected matching float32 or float64 inputs')
    group = np.asarray(group)
    if group.shape != (motors,) or group.dtype.kind not in 'iu' or np.any((group < 0) | (group >= supply_shape[1])):
        raise ValueError('invalid motor to supply mapping')
    mode, episode = (np.broadcast_to(value, supply_shape) for value in (mode, episode))
    history = previous if history is None else history
    for snapshot in (previous, history):
        rows = len(snapshot.env_id)
        if (snapshot.env_id.shape != (rows,) or snapshot.episode.shape != (rows, supply_shape[1])
                or snapshot.env_id.dtype.kind not in 'iu' or snapshot.episode.dtype != episode.dtype):
            raise ValueError('invalid snapshot identity or episode')
    if len(previous.env_id) != nenv or mode.dtype.kind not in 'iu' or episode.dtype.kind not in 'iu':
        raise ValueError('expected integer modes and episodes in target order')
    for state, rows in ((previous.state, nenv), (history.state, len(history.env_id)), (point, nenv)):
        if state is not None:
            for field, width in zip(state, (motors, motors, supply_shape[1]), strict=True):
                if field.shape != (rows, width) or field.dtype != dtype:
                    raise ValueError('inconsistent state shape or precision')
    dt = np.asarray(timestep, dtype=dtype)
    if command.shape != motor_shape or dt.ndim or not np.isfinite(dt) or dt <= 0:
        raise ValueError('expected motor voltages and positive scalar timestep')

    selected = mode != KEEP
    active = selected[:, group]
    ids = previous.env_id
    _, inverse, counts = np.unique(ids, return_inverse=True, return_counts=True)
    advancing = selected.any(axis=1)
    bad = advancing & ((ids < 0) | (counts[inverse] != 1))
    bad |= (selected & ((mode < COLD) | (mode > RESTORE) | (episode < 0))).any(axis=1)
    lookup = {}
    for row, identity in enumerate(history.env_id.tolist()):
        lookup[identity] = -1 if identity in lookup else row
    source = np.array([lookup.get(identity, -1) for identity in ids.tolist()], dtype=np.intp)
    restore = mode == RESTORE
    if len(history.env_id):
        bad |= (restore & ((source[:, None] < 0) | (history.episode[source] != episode))).any(axis=1)
        saved = DriveState(*(field[source] for field in history.state))
    else:
        bad |= restore.any(axis=1)
        saved = previous.state
    if point is None:
        bad |= (mode == POINT).any(axis=1)
        point = previous.state

    def checked(value, mask, fallback=0):
        array = np.broadcast_to(np.asarray(value, dtype=dtype), mask.shape)
        bad[:] |= (mask & ~np.isfinite(array)).any(axis=1)
        return np.where(mask, array, fallback)

    resistance, inductance, constant, limit, ambient, thermal, conductance, onset, cutoff = (
        checked(value, active, 1) for value in (resistance, inductance, torque_constant, current_limit,
                                               ambient, heat_capacity, conductance, onset, cutoff))
    capacity, volts, draw, regen = (checked(value, selected) for value in (
        capacity, voltage_limit, drive_budget, regen_budget))
    bad |= (active & ((resistance <= 0) | (inductance < 0) | (constant < 0) | (limit < 0)
                      | (ambient < -273.15) | (thermal <= 0) | (conductance < 0) | (onset >= cutoff))).any(axis=1)
    bad |= (selected & ((capacity < 0) | (volts <= 0) | (draw < 0) | (regen < 0))).any(axis=1)
    kinds = mode[:, group]
    initial = DriveState(*(checked(np.where(kind == COLD, cold, np.where(kind == POINT, target, old)), mask)
                           for kind, cold, target, old, mask in zip(
                               (kinds, kinds, mode), (0, ambient, capacity), point, saved,
                               (active, active, selected), strict=True)))
    current, start, energy = initial
    bad |= ((abs(current) > limit) | (start < -273.15)).any(axis=1)
    bad |= ((energy < 0) | (energy > capacity)).any(axis=1)
    moment = np.where(active[..., None], moment, 0)
    speed = np.where(advancing[:, None], speed, 0)
    applied = np.clip(checked(command, active), -volts[:, group], volts[:, group])

    def totals(power):
        result = np.zeros_like(energy)
        np.add.at(result.T, group, power.T)
        return result

    with np.errstate(all='ignore'):
        velocity = (moment @ speed[..., None])[..., 0]
        available = limit * np.clip((cutoff - start) / np.where(active, cutoff - onset, 1), 0, 1)
        bad |= ((kinds == POINT) & (abs(current) > available)).any(axis=1)
        empty = energy / dt
        full = (capacity - energy) / dt
        draw = np.minimum(draw, empty)
        regen = np.minimum(regen, full)
        entry = totals(applied * current)
        bad |= ((mode == POINT) & ((entry > draw) | (entry < -regen))).any(axis=1)
        steady = (applied - constant * velocity) / resistance
        exponent = -resistance * dt / np.where(inductance > 0, inductance, 1)
        transient = current * np.exp(exponent) - steady * np.expm1(exponent)
        trial = np.clip(np.where(inductance > 0, transient, steady), -available, available)
        demand = applied * trial
        positive = totals(np.maximum(demand, 0))
        negative = totals(np.maximum(-demand, 0))
        net = positive - negative
        forward = np.where(net > draw, (draw + negative) / positive, 1)
        reverse = np.where(net < -regen, (regen + positive) / negative, 1)
        actual = trial * np.where(demand > 0, forward[:, group], np.where(demand < 0, reverse[:, group], 1))
        force = constant * actual
        load = (moment.swapaxes(1, 2) @ force[..., None])[..., 0]
        loss = resistance * actual**2
        rate = dt / thermal
        decay = conductance * rate
        gain = np.divide(-np.expm1(-decay), conductance, out=rate, where=decay != 0)
        temperature = start + gain * (loss - conductance * (start - ambient))
        power = applied * actual
        bus = totals(power)
        end = np.clip(energy - dt * bus, 0, capacity)
        end = np.where((net >= empty) & (draw == empty), 0,
                       np.where((net <= -full) & (regen == full), capacity, end))

    outputs = applied, force, load, loss, power, bus
    for field in (velocity, demand, positive, negative, actual, temperature, end, *outputs):
        bad |= ~np.isfinite(field).all(axis=1) & advancing
    commit = selected & ~bad[:, None]
    advance = commit[:, group]

    def merge(state):
        return DriveState(*(np.where(mask, new, old) for mask, new, old in zip(
            (advance, advance, commit), state, previous.state, strict=True)))

    next_state = merge((actual, temperature, end))
    snapshot = DriveSnapshot(ids.copy(), np.where(commit, episode, previous.episode), next_state)
    return JointInitResult(merge(initial), snapshot, *(np.where(bad[:, None], 0, field) for field in outputs), bad)
