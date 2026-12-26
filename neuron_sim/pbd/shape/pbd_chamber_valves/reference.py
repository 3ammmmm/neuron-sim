"""Isothermal valve networks on closed PBD surfaces."""

from typing import NamedTuple

import numpy as np

from neuron_sim.pbd.shape.pbd_connected_chambers.reference import _topology
from neuron_sim.pbd.core.pbd_predict.reference import pbd_predict
from neuron_sim.pbd.core.pbd_velocity_recovery.reference import pbd_velocity_recovery


class ChamberValveStep(NamedTuple):
    position: np.ndarray
    velocity: np.ndarray
    inventory: np.ndarray
    volume: np.ndarray
    pressure: np.ndarray
    flow: np.ndarray
    load_pressure: np.ndarray
    node_force: np.ndarray


def _surface(position, triangles, face_chamber, anchors):
    first, second, third = (position[:, column] for column in triangles.T)
    normal = np.cross(second - first, third - first)
    moment = np.sum((first - position[:, anchors[face_chamber]]) * normal, axis=-1)
    volume = np.zeros((len(position), len(anchors)), position.dtype)
    np.add.at(volume, (slice(None), face_chamber), moment)
    volume /= 6
    if not np.all(np.isfinite(volume) & (volume > 0)) or np.any(np.all(normal == 0, axis=-1)):
        raise ValueError('expected nondegenerate outward shells with positive signed volume')
    return volume, normal


def _exchange(dt, inventory, pressure, valves, conductance, opening, one_way):
    left, right = valves.T
    drop = pressure[:, left] - pressure[:, right]
    request = dt * conductance * opening * np.where(one_way, np.maximum(drop, 0), drop)
    source = np.where(request < 0, right, left)
    sink = np.where(request < 0, left, right)
    rows = np.arange(len(inventory))[:, None]
    outgoing = np.zeros_like(inventory)
    np.add.at(outgoing, (rows, source), np.abs(request))
    scale = np.ones_like(inventory)
    np.divide(inventory, outgoing, out=scale, where=outgoing > inventory)
    transfer = request * scale[rows, source]
    updated = inventory - np.minimum(outgoing, inventory)
    np.add.at(updated, (rows, sink), np.abs(transfer))
    return updated, transfer / dt


def pbd_chamber_valves(timestep, position, velocity, acceleration, inv_mass, inventory, external_pressure,
                       triangles, face_chamber, valves, conductance, opening, one_way, valid) -> ChamberValveStep:
    """Advance one explicit step at common constant temperature, Q = nRT = pV.

    Outward triangles (F,3) and labels (F,) define one closed shell per
    chamber, listing shared walls on both sides. Q and ambient pressure are
    (E,C). Integer valves (M,2) and boolean one_way (M,) are shared. Flow
    in Q/time is conductance * opening * (p_left - p_right), clipped below
    at zero for check valves. Both controls are (E,M), opening in [0,1].
    All edges sample initial pressures; actual signed flow is scaled per
    donor to spend at most its initial Q, never what it receives in the same step.

    load_pressure uses updated Q at initial volume. Net gauge loads include
    support reactions on fixed nodes. Particle vectors are (E,P,3), external
    acceleration is mass-adjusted, inv_mass and valid are (E,P). Padding
    cannot belong to a shell. Volume and absolute pressure are end states.
    A collapsed or inverted shell at either endpoint rejects the step.
    """
    dt = np.asarray(timestep, dtype=position.dtype)
    if dt.ndim or not np.isfinite(dt) or dt <= 0:
        raise ValueError('expected finite positive scalar timestep')
    prediction = pbd_predict(dt, position, velocity, np.where(inv_mass > 0, 1, inv_mass),
                             acceleration, (0, 0, 0), valid)
    if inventory.ndim != 2 or len(inventory) != len(position) or external_pressure.shape != inventory.shape:
        raise ValueError('expected inventory and external pressure (E,C)')
    chambers = inventory.shape[1]
    _topology(triangles, face_chamber, np.arange(chambers), position.shape[1], chambers, chambers)
    if not valid[:, triangles].all():
        raise ValueError('chamber faces cannot reference padding')
    if (valves.ndim != 2 or valves.shape[1] != 2 or valves.dtype.kind not in 'iu'
            or np.any(valves < 0) or np.any(valves >= chambers) or np.any(valves[:, 0] == valves[:, 1])):
        raise ValueError('expected distinct valid chamber endpoints (M,2)')
    if (conductance.shape != (len(position), len(valves)) or opening.shape != conductance.shape
            or one_way.shape != (len(valves),) or one_way.dtype != np.bool_):
        raise ValueError('expected valve controls (E,M) and boolean one_way (M,)')
    for field in (inventory, external_pressure, conductance, opening):
        if field.dtype != position.dtype:
            raise TypeError('gas parameters must match particle precision')
        if not np.all(np.isfinite(field) & (field >= 0)):
            raise ValueError('expected finite nonnegative gas parameters')
    if np.any(opening > 1):
        raise ValueError('expected opening in [0,1]')

    anchors = triangles[np.unique(face_chamber, return_index=True)[1], 0]
    volume, normal = _surface(position, triangles, face_chamber, anchors)
    updated, flow = _exchange(dt, inventory, inventory / volume, valves, conductance, opening, one_way)
    load_pressure = updated / volume
    corner = (load_pressure - external_pressure)[:, face_chamber, None] * normal / 6
    force = np.zeros_like(position)
    np.add.at(force, (slice(None), triangles), corner[:, :, None, :])
    moved = prediction.predicted_position
    dynamic = prediction.dynamic
    moved[dynamic] += dt * dt * inv_mass[dynamic, None] * force[dynamic]
    recovered = pbd_velocity_recovery(dt, position, moved, inv_mass, valid)
    final_volume, _ = _surface(moved, triangles, face_chamber, anchors)
    return ChamberValveStep(moved, recovered, updated, final_volume, updated / final_volume,
                            flow, load_pressure, force)
