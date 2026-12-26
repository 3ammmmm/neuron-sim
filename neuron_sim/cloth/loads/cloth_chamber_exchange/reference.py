"""Isothermal gas exchange and pressure loads on a multi-chamber cloth mesh."""

from typing import NamedTuple

import numpy as np

from neuron_sim.cloth.loads.cloth_pressure.reference import _chambers


class ClothChamberExchange(NamedTuple):
    volume: np.ndarray
    valid: np.ndarray
    initial_pressure: np.ndarray
    flux: np.ndarray
    transfer: np.ndarray
    gas: np.ndarray
    pressure: np.ndarray
    face_force: np.ndarray
    node_force: np.ndarray


def _pairs(pairs, count):
    pairs = np.asarray(pairs)
    if pairs.ndim != 2 or pairs.shape[1] != 2 or pairs.dtype.kind != 'i':
        raise ValueError('expected signed integer chamber pairs')
    if np.any((pairs < -1) | (pairs >= count)) or np.any(pairs[:, 0] == pairs[:, 1]):
        raise ValueError('expected distinct chamber indices or -1 for exterior')
    return pairs.T


def _geometry(position, faces, sides, count, active):
    if faces.ndim != 2 or faces.shape[1] != 3 or faces.dtype.kind not in 'iu' or len(faces) != len(sides):
        raise ValueError('expected one integer triangle per face pair')
    if np.any(faces < 0) or np.any(faces >= position.shape[1]):
        raise IndexError('face vertex out of bounds')
    if len(np.unique(np.sort(faces, axis=1), axis=0)) != len(faces):
        raise ValueError('each physical face must appear once')
    minus, plus = _pairs(sides, count)
    active = np.broadcast_to(active, (len(position), len(faces)))
    if active.dtype != np.bool_:
        raise TypeError('expected boolean activity')
    finite = np.isfinite(position).all(axis=-1)
    points = np.where(finite[..., None], position, 0)
    origin, first, second = np.moveaxis(points[:, faces], 2, 0)
    cross = np.cross(first - origin, second - origin)
    intact = active & finite[:, faces].all(axis=-1) & np.any(cross != 0, axis=-1)
    volume = np.zeros((len(position), count), dtype=position.dtype)
    for chamber in range(count):
        indices = np.flatnonzero((minus == chamber) | (plus == chamber))
        reverse = plus[indices] == chamber
        shell = faces[indices]
        shell[reverse] = shell[reverse, ::-1]
        _, anchors = _chambers(shell)
        if len(anchors) != 1:
            raise ValueError('expected one closed shell per chamber')
        offset = origin[:, indices] - points[:, anchors]
        terms = np.sum(offset * cross[:, indices], axis=-1)
        terms[:, reverse] *= -1
        volume[:, chamber] = np.where(intact[:, indices].all(axis=1), terms.sum(axis=1) / 6, 0)
    return volume, cross / 2, minus, plus


def cloth_chamber_exchange(position, faces, sides, gas, openings, conductance, dt,
                           external_pressure=0, active=True) -> ClothChamberExchange:
    """Advance gas pV once at fixed geometry, then assemble updated loads.

    position (E,V,3) sets precision. Each triangle (F,3) appears once, wound
    from sides[:,0] to sides[:,1]. Both sides (F,2) and openings (O,2) use
    -1 for the fixed-pressure exterior. gas is (C,) or (E,C); dt and exterior
    pressure are scalars or (E,). conductance and active broadcast to (E,O)
    and (E,F), respectively. Conductance already includes opening area.

    Signed demand is dt * conductance * initial pressure difference. All
    outlets share their donor's starting inventory proportionally; exterior
    supply is unlimited. transfer is actual pV, flux its rate (zero at dt=0).
    Inactive, collapsed or nonfinite faces disable incident shells. Invalid
    shells (including nonpositive volume) keep gas, block flow and exert no
    gauge load; their reported pressures are zero.
    """
    if position.ndim != 3 or position.shape[-1] != 3:
        raise ValueError('expected position (env, vertex, 3)')
    dtype = position.dtype
    if dtype not in (np.float32, np.float64):
        raise TypeError('expected float32 or float64 positions')
    environments = len(position)

    def parameter(value, shape):
        array = np.broadcast_to(np.asarray(value, dtype=dtype), shape)
        if not np.all(np.isfinite(array) & (array >= 0)):
            raise ValueError('expected finite nonnegative gas, conductance, time and pressure')
        return array

    count = np.shape(gas)[-1]
    gas = parameter(gas, (environments, count))
    exterior = parameter(external_pressure, (environments,))[:, None]
    step = parameter(dt, (environments,))[:, None]
    conductance = parameter(conductance, (environments, len(openings)))
    start, end = _pairs(openings, count)
    volume, area, minus, plus = _geometry(position, faces, sides, count, active)
    valid = volume > 0
    initial = np.divide(gas, volume, out=np.zeros_like(gas), where=valid)
    pressures = np.column_stack((initial, exterior))
    enabled = np.column_stack((valid, np.ones(environments, dtype=bool)))
    drive = pressures[:, start] - pressures[:, end]
    demand = np.where(enabled[:, start] & enabled[:, end], step * conductance * drive, 0)
    donor = np.where(demand >= 0, start, end)
    receiver = np.where(demand >= 0, end, start)
    rows = np.arange(environments)[:, None]
    outgoing = np.zeros_like(pressures)
    np.add.at(outgoing, (rows, donor), np.abs(demand))
    scale = np.ones_like(outgoing)
    total = outgoing[:, :count]
    np.divide(gas, total, out=scale[:, :count], where=total > gas)
    transfer = demand * scale[rows, donor]
    flux = np.divide(transfer, step, out=np.zeros_like(transfer), where=step > 0)
    incoming = np.zeros_like(pressures)
    np.add.at(incoming, (rows, receiver), np.abs(transfer))
    updated = gas - np.minimum(total, gas) + incoming[:, :count]
    pressure = np.divide(updated, volume, out=np.zeros_like(gas), where=valid)
    boundary = np.column_stack((np.where(valid, pressure, exterior), exterior))
    jump = boundary[:, minus] - boundary[:, plus]
    face_force = jump[..., None] * area
    node_force = np.zeros_like(position)
    np.add.at(node_force, (slice(None), faces), face_force[:, :, None, :] / 3)
    return ClothChamberExchange(volume, valid, initial, flux, transfer, updated, pressure, face_force, node_force)
