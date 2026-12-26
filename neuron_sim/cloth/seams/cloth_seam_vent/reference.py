"""Pressure feedback from failed cloth stitches at the current geometry."""

from typing import NamedTuple

import numpy as np

from neuron_sim.cloth.seams.cloth_seam_vent.static import BINDING as BINDING
from neuron_sim.cloth.loads.cloth_chamber_exchange.reference import cloth_chamber_exchange


class ClothSeamVent(NamedTuple):
    gap: np.ndarray
    area: np.ndarray
    conductance: np.ndarray
    external_loss: np.ndarray
    volume: np.ndarray
    valid: np.ndarray
    initial_pressure: np.ndarray
    flux: np.ndarray
    transfer: np.ndarray
    gas: np.ndarray
    pressure: np.ndarray
    face_force: np.ndarray
    node_force: np.ndarray


def cloth_seam_vent(position, gas, damage, permeability, dt, external_pressure=0, active=True,
                    *, faces, sides, edges, coordinate, width, openings) -> ClothSeamVent:
    """Exchange gas once using the current cloth_seam_damage damage, not a failure event.

    Each stitch owns one strip of material width and one signed chamber
    pair (S,2), -1 denoting exterior. Interpolate both edges (S,2,2) at
    coordinate (S,2). Gap is point distance; only fully failed stitches
    expose width * gap. Nonfinite endpoints disable the strip. Damage and
    conductance per unit area broadcast to (E,S), width to (S,).

    Shell geometry, face activity and gas follow cloth_chamber_exchange.
    A vent does not remove a shell face. external_loss (E,) counts actual
    outward pV minus intake; internal transfers do not enter this balance.
    Pass returned gas and the next damage history to the next step.
    """
    if position.ndim != 3 or position.shape[-1] != 3:
        raise ValueError('expected position (env, vertex, 3)')
    dtype = position.dtype
    if dtype not in (np.float32, np.float64):
        raise TypeError('expected float32 or float64 positions')
    edges = np.asarray(edges)
    openings = np.asarray(openings)
    if edges.ndim != 3 or edges.shape[1:] != (2, 2) or edges.dtype.kind not in 'iu':
        raise ValueError('expected integer edge pairs (stitch, 2, 2)')
    if np.any(edges < 0) or np.any(edges >= position.shape[1]):
        raise IndexError('stitch vertex out of bounds')
    if openings.shape != (len(edges), 2):
        raise ValueError('expected one opening per stitch')

    def field(value, shape):
        array = np.broadcast_to(np.asarray(value, dtype=dtype), shape)
        if not np.all(np.isfinite(array) & (array >= 0)):
            raise ValueError('expected finite nonnegative stitch parameters')
        return array

    shape = (len(position), len(edges))
    fraction = field(coordinate, edges.shape[:2])
    damage = field(damage, shape)
    if np.any(fraction > 1) or np.any(damage > 1):
        raise ValueError('expected coordinate and damage in [0, 1]')
    endpoints = position[:, edges]
    finite = np.isfinite(endpoints).all(axis=(-3, -2, -1))
    weights = np.stack((1 - fraction, fraction), axis=-1)
    points = (np.where(finite[..., None, None, None], endpoints, 0) * weights[..., None]).sum(axis=-2)
    gap = np.linalg.norm(points[:, :, 1] - points[:, :, 0], axis=-1)
    area = np.where(damage == 1, gap * field(width, (len(edges),)), 0)
    conductance = area * field(permeability, shape)
    exchange = cloth_chamber_exchange(position, faces, sides, gas, openings, conductance, dt,
                                      external_pressure, active)
    start, end = openings.T
    loss = exchange.transfer[:, end == -1].sum(axis=1) - exchange.transfer[:, start == -1].sum(axis=1)
    return ClothSeamVent(gap, area, conductance, loss, *exchange)
