"""Hydrostatic buoyancy on piecewise straight cable centerlines."""

from typing import NamedTuple

import numpy as np

from neuron_sim.cable.core import cable_nodal_force


class CableBuoyancy(NamedTuple):
    submerged_interval: np.ndarray
    displaced_volume: np.ndarray
    center_of_buoyancy: np.ndarray
    edge_force: np.ndarray
    node_force: np.ndarray
    support_reaction: np.ndarray


def run(position, edges, water_level, gravity, density, area, fixed=False) -> CableBuoyancy:
    """Integrate constant cross sections along the current submerged length.

    Positions are (nenv, nnode, 3), directed edges (nedge, 2). Water level
    and fluid density broadcast to (nenv,), gravity to (nenv, 3), area to
    (nenv, nedge), and the boolean fixed mask to (nenv, nnode).

    A section is entirely wet iff its centerline z is below water_level.
    The interval gives the closure in start-to-end parameters [0, 1].
    A single surface contact adds no length; parallel edges on the surface
    are dry. Dry and zero-length edges return [0, 0] and zero center.
    The center otherwise denotes the wet midpoint even for zero area.
    Node forces include fixed nodes, before the opposing support reaction.
    """
    dtype = position.dtype
    if position.ndim != 3 or position.shape[-1] != 3 or dtype not in (np.float32, np.float64):
        raise ValueError('expected float32 or float64 positions of shape (nenv, nnode, 3)')
    nenv, nnode = position.shape[:2]
    if edges.ndim != 2 or edges.shape[1] != 2 or not np.issubdtype(edges.dtype, np.integer):
        raise ValueError('expected integer edges of shape (nedge, 2)')
    if np.any(edges < 0) or np.any(edges >= nnode):
        raise ValueError('node index out of range')
    fixed = np.broadcast_to(fixed, (nenv, nnode))
    if fixed.dtype != np.bool_:
        raise ValueError('expected a boolean fixed mask')

    def field(value, shape):
        result = np.broadcast_to(np.asarray(value, dtype=dtype), shape)
        if not np.all(np.isfinite(result)):
            raise ValueError('expected finite fluid and cable parameters')
        return result

    level = field(water_level, (nenv,))[:, None]
    gravity = field(gravity, (nenv, 3))
    density = field(density, (nenv,))[:, None]
    area = field(area, (nenv, len(edges)))
    if np.any(density < 0) or np.any(area < 0):
        raise ValueError('density and area must be nonnegative')

    start, end = edges.T
    first, last = position[:, start], position[:, end]
    length = np.hypot.reduce(last - first, axis=-1)
    depth_start, depth_end = level - first[..., 2], level - last[..., 2]
    wet_start, wet_end = depth_start > 0, depth_end > 0
    crossing = wet_start != wet_end
    depth = np.maximum(depth_start, depth_end)
    fraction = np.divide(depth, np.abs(depth_start - depth_end),
                         out=(wet_start & wet_end).astype(dtype), where=crossing)
    fraction = np.where(length > 0, fraction, 0)
    lower = np.where(crossing & wet_end, 1 - fraction, 0)
    upper = np.where(fraction > 0, np.where(wet_end, 1, fraction), 0)

    half = fraction / 2
    weight_start = np.where(wet_start, 1 - half, half)[..., None]
    weight_end = np.where(wet_end, 1 - half, half)[..., None]
    center = np.where((fraction > 0)[..., None], weight_start * first + weight_end * last, 0)
    volume = length * fraction * area
    force = -(density * volume)[..., None] * gravity[:, None]
    nodes = cable_nodal_force.run(edges, weight_start * force, weight_end * force, fraction > 0, nnode)
    reaction = np.where(fixed[..., None], -nodes.node_force, 0)
    return CableBuoyancy(np.stack((lower, upper), axis=-1), volume, center, force, nodes.node_force, reaction)
