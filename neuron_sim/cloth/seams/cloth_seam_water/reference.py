"""Simultaneous water exchange across breakable cloth stitches."""

from typing import NamedTuple

import numpy as np

from neuron_sim.cloth.seams.cloth_seam_water.static import BINDING as BINDING
from neuron_sim.cloth.thermal.cloth_hygrostrain.reference import cloth_hygrostrain


class ClothSeamWater(NamedTuple):
    damage: np.ndarray
    failed: np.ndarray
    connected: np.ndarray
    flux: np.ndarray
    transfer: np.ndarray
    exchange: np.ndarray
    water: np.ndarray
    moisture: np.ndarray
    stretch: np.ndarray
    reference_metric: np.ndarray
    strain: np.ndarray
    stress: np.ndarray
    energy: np.ndarray
    face_force: np.ndarray
    node_force: np.ndarray
    reaction: np.ndarray
    valid: np.ndarray


def cloth_seam_water(reference, position, faces, pairs, density, capacity, water,
                     conductance, dt, alpha_warp, alpha_weft, warp, weft, shear,
                     damage=0., damage_rate=0., active=True, fixed=False) -> ClothSeamWater:
    """Step two sheets in a common index space, never welding coincident nodes.

    Dry UVs (V,2) or (F,3,2), triangles (F,3) and positions (E,V,3) follow
    cloth_hygrostrain. Lump each dry face mass (area times areal density)
    equally to its corners. Water and capacity are nodal masses (E,V).
    Each row of pairs (S,2) identifies a stitch, positive from first to second.

    Advance active damage by externally supplied overload rate times dt (E,)
    before transport. A stitch reaching one is insulating immediately; pass
    damage and water back, not connected. Seam fields broadcast to (E,S).
    Flux is the requested mass/time from old dry-basis ratios scaled by
    remaining integrity. Transfer is signed actual mass: share old supply
    and free space proportionally, without re-exporting incoming water.
    Face moisture is the linear nodal ratio averaged over each dry triangle.
    """
    reference, position, water = map(np.asarray, (reference, position, water))
    dtype = water.dtype
    if dtype not in (np.float32, np.float64) or reference.dtype != dtype or position.dtype != dtype:
        raise TypeError('expected matching float32 or float64 coordinates and water')
    if water.ndim != 2 or position.shape != (*water.shape, 3):
        raise ValueError('expected nodal water and 3D positions')
    environments, vertices = water.shape
    faces, pairs = np.asarray(faces), np.asarray(pairs)
    for indices, width in ((faces, 3), (pairs, 2)):
        if indices.ndim != 2 or indices.shape[1] != width or indices.dtype.kind not in 'iu':
            raise ValueError('expected integer triangles and seam pairs')
        if np.any(indices < 0) or np.any(indices >= vertices):
            raise IndexError('cloth vertex out of bounds')
    if np.any(pairs[:, 0] == pairs[:, 1]):
        raise ValueError('a stitch requires distinct vertices')

    def field(value, shape):
        result = np.broadcast_to(np.asarray(value, dtype=dtype), shape)
        if not np.all(np.isfinite(result) & (result >= 0)):
            raise ValueError('expected finite nonnegative transport fields')
        return result

    corners = reference[faces] if reference.shape == (vertices, 2) else reference
    if corners.shape != (len(faces), 3, 2):
        raise ValueError('expected dry vertex or corner UVs')
    first, second = (corners[:, 1:] - corners[:, :1]).transpose(1, 0, 2)
    area = abs(first[:, 0] * second[:, 1] - first[:, 1] * second[:, 0]) / 2
    mass = area * field(density, (len(faces),))
    if not np.all(np.isfinite(mass) & (mass > 0)):
        raise ValueError('expected positive dry face masses')
    dry = np.zeros(vertices, dtype=dtype)
    np.add.at(dry, faces, mass[:, None] / 3)
    capacity = field(capacity, water.shape)
    if np.any(dry <= 0) or not np.all((water >= 0) & (water <= capacity)):
        raise ValueError('expected positive nodal dry mass and water within capacity')

    shape = (environments, len(pairs))
    step = field(dt, (environments,))[:, None]
    active = np.broadcast_to(active, shape)
    if active.dtype != np.bool_:
        raise TypeError('expected boolean active mask')
    history = field(damage, shape)
    if np.any(history > 1):
        raise ValueError('damage must be in [0, 1]')
    updated = np.minimum(1, history + np.where(active, step * field(damage_rate, shape), 0))
    failed = updated == 1
    connected = active & ~failed
    left, right = pairs.T
    ratio = water / dry
    mobility = np.where(connected, field(conductance, shape) * (1 - updated), 0)
    flux = mobility * (ratio[:, left] - ratio[:, right])
    request = step * flux
    batch = np.arange(environments)[:, None]
    donor = (batch, np.where(request >= 0, left, right))
    receiver = (batch, np.where(request >= 0, right, left))

    def share(nodes, available):
        total = np.zeros_like(water)
        np.add.at(total, nodes, abs(request))
        return np.divide(available, total, out=np.ones_like(total), where=total > available)[nodes]

    transfer = request * np.minimum(share(donor, water), share(receiver, capacity - water))
    exchange = np.zeros_like(water)
    np.add.at(exchange, (slice(None), left), -transfer)
    np.add.at(exchange, (slice(None), right), transfer)
    final = np.clip(water + exchange, 0, capacity)
    moisture = (final / dry)[:, faces].mean(axis=-1)
    response = cloth_hygrostrain(reference, position, faces, moisture, alpha_warp, alpha_weft,
                                warp, weft, shear, fixed)
    return ClothSeamWater(updated, failed, connected, flux, transfer, exchange, final, moisture, *response)
