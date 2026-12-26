"""Conservative moisture transfer and lumped wet cloth loads."""

from typing import NamedTuple

import numpy as np


class ClothMoistureMass(NamedTuple):
    water: np.ndarray
    exchange: np.ndarray
    absorbed: np.ndarray
    released: np.ndarray
    wet_mass: np.ndarray
    mass: np.ndarray
    inv_mass: np.ndarray
    body_force: np.ndarray
    fixed_load: np.ndarray


def _fraction(available, requested):
    return np.divide(available, requested, out=np.ones_like(available), where=requested > available)


def run(faces, adjacency, reference_area, dry_mass, water, capacity, flux, conductance, dt, fixed, gravity, valid=True):
    """Advance water (E, F) by one explicit step on triangles (F, 3).

    Dry mass, water and capacity are masses per face. Face quantities broadcast
    to (E, F). Each distinct undirected pair in adjacency (P, 2) transfers
    dt * conductance * difference in water per reference area. Both scalars
    are nonnegative. All pairs use the old state; competing transfers share
    donor water and receiver space proportionally, using the tighter limit.
    Signed external flux (mass/area/time) acts afterwards. Exchange is net
    inward mass; absorbed and released are nonnegative actual external masses.
    Invalid or nonpositive-area faces retain their state but contribute no load.

    Boolean fixed flags (V,) or (E, V) define the vertex count. Gravity
    broadcasts to (E, 3). Fixed vertices retain their mass and body force;
    fixed_load isolates this applied force, not the support reaction.
    """
    water = np.asarray(water)
    if water.ndim != 2 or water.dtype not in (np.float32, np.float64):
        raise ValueError('expected float32 or float64 water (environment, face)')
    environments, count = water.shape
    fixed = np.asarray(fixed)
    if fixed.ndim not in (1, 2) or fixed.dtype != np.bool_:
        raise ValueError('expected boolean vertex flags')
    fixed = np.broadcast_to(fixed, (environments, fixed.shape[-1]))
    faces, adjacency = np.asarray(faces), np.asarray(adjacency)
    if faces.shape != (count, 3) or faces.dtype.kind not in 'iu':
        raise ValueError('expected integer triangles')
    if adjacency.ndim != 2 or adjacency.shape[1] != 2 or adjacency.dtype.kind not in 'iu':
        raise ValueError('expected integer face pairs')
    if np.any(faces < 0) or np.any(faces >= fixed.shape[1]) or np.any(adjacency < 0) or np.any(adjacency >= count):
        raise IndexError('cloth index out of bounds')

    def field(value):
        return np.broadcast_to(np.asarray(value, dtype=water.dtype), water.shape)

    area = field(reference_area)
    active = np.broadcast_to(np.asarray(valid, dtype=bool), water.shape) & (area > 0)
    dry_mass, capacity = field(dry_mass), np.where(active, field(capacity), 0)
    initial = np.where(active, water, 0)
    dt, conductance = water.dtype.type(dt), water.dtype.type(conductance)
    if dt < 0 or conductance < 0 or np.any(active & ((dry_mass < 0) | (water < 0) | (water > capacity))):
        raise ValueError('expected nonnegative parameters and water within capacity')

    left, right = np.unique(np.sort(adjacency, axis=1), axis=0).T
    density = np.divide(water, area, out=np.zeros_like(water), where=active)
    request = dt * conductance * (density[:, left] - density[:, right])
    request = np.where(active[:, left] & active[:, right], request, 0)
    batch = np.arange(environments)[:, None]
    donor = (batch, np.where(request >= 0, left, right))
    receiver = (batch, np.where(request >= 0, right, left))
    outgoing, incoming = np.zeros_like(water), np.zeros_like(water)
    np.add.at(outgoing, donor, abs(request))
    np.add.at(incoming, receiver, abs(request))
    supply = _fraction(initial, outgoing)
    space = _fraction(capacity - initial, incoming)
    transfer = abs(request) * np.minimum(supply[donor], space[receiver])
    exchange = np.zeros_like(water)
    np.add.at(exchange, donor, -transfer)
    np.add.at(exchange, receiver, transfer)

    internal = np.clip(initial + exchange, 0, capacity)
    external = np.where(active, dt * area * field(flux), 0)
    absorbed = np.minimum(np.maximum(external, 0), capacity - internal)
    released = np.minimum(np.maximum(-external, 0), internal)
    updated = np.where(active, np.minimum(internal + absorbed, capacity) - released, water)
    wet_mass = np.where(active, dry_mass + updated, 0)
    mass = np.zeros(fixed.shape, dtype=water.dtype)
    np.add.at(mass, (slice(None), faces), wet_mass[..., None] / 3)
    inv_mass = np.divide(1, mass, out=np.zeros_like(mass), where=~fixed & (mass > 0))
    gravity = np.broadcast_to(np.asarray(gravity, dtype=water.dtype), (environments, 3))
    body_force = mass[..., None] * gravity[:, None, :]
    fixed_load = np.where(fixed[..., None], body_force, 0)
    return ClothMoistureMass(updated, exchange, absorbed, released, wet_mass, mass, inv_mass, body_force, fixed_load)
