"""Section integrals and consistent nodal loads for circular cable segments."""

from typing import NamedTuple

import numpy as np

from neuron_sim.cable.core import cable_nodal_force
from neuron_sim.cable.core.cable_bending_geometry.reference import _normalize


class CableTaperedSection(NamedTuple):
    edge_mass: np.ndarray
    center_of_mass: np.ndarray
    compliance: np.ndarray
    stiffness: np.ndarray
    tension: np.ndarray
    edge_valid: np.ndarray
    node_mass: np.ndarray
    body_force: np.ndarray
    distributed_force: np.ndarray
    axial_force: np.ndarray
    node_force: np.ndarray


def _inverse_modulus(radius, young):
    """Average 1/E in u = t*r_end/r(t), where dt/r(t)^2 = du/(r_start*r_end).

    Order endpoints by decreasing E/r. With z the smaller/larger ratio,
    the second reciprocal modulus has weight integral z*u/(1-u+z*u).
    Near z=1 expand the removable singularity in powers of 1-z.
    """
    if np.all(young[..., 0] == young[..., 1]):
        return 1 / young[..., 0]
    ratio = young / radius
    swap = ratio[..., 0] < ratio[..., 1]
    first = np.where(swap, young[..., 1], young[..., 0])
    second = np.where(swap, young[..., 0], young[..., 1])
    relative = ratio.min(axis=-1) / ratio.max(axis=-1)
    gap = 1 - relative
    near = gap < 0.125
    weight = np.empty_like(gap)
    weight[~near] = relative[~near] * (-np.log(relative[~near]) - gap[~near]) / gap[~near]**2
    series = np.zeros_like(gap[near])
    for power in range(15, 0, -1):
        series = gap[near] * (1 / ((power + 1) * (power + 2)) + series)
    weight[near] = 0.5 - series
    return (1 - weight) / first + weight / second


def run(reference_position, position, edges, radius, density, young, edge_load=0, endpoint_load=0,
        acceleration=0) -> CableTaperedSection:
    """Integrate linear endpoint radius, volume density and Young's modulus.

    Positions are (nenv, nnode, 3), reference positions broadcast to that
    shape and edges are static (nedge, 2). Section fields broadcast to
    (nenv, nedge, 2) in start/end order; use a trailing singleton for
    per-edge constants. Loads per current length are a constant (..., 3)
    plus linear endpoint values (..., 2, 3). Acceleration is (nenv, 3).

    Mass and compliance use reference length. The world-space mass center
    uses current positions (midpoint if massless). Both lengths must be
    positive for signed axial tension; zero rest length gives zero stiffness.
    """
    dtype = position.dtype
    if position.ndim != 3 or position.shape[-1] != 3 or dtype not in (np.float32, np.float64):
        raise ValueError('expected float32 or float64 positions of shape (nenv, nnode, 3)')
    nenv, nnode = position.shape[:2]
    edges = np.asarray(edges)
    if edges.ndim != 2 or edges.shape[1] != 2 or edges.dtype.kind not in 'iu':
        raise ValueError('expected integer edges of shape (nedge, 2)')
    if np.any(edges < 0) or np.any(edges >= nnode):
        raise ValueError('node index out of range')

    def field(value, shape):
        return np.broadcast_to(np.asarray(value, dtype=dtype), shape)

    shape = (nenv, len(edges), 2)
    radius = field(radius, shape)
    density = field(density, shape)
    young = field(young, shape)
    if not np.all(np.isfinite(radius) & (radius > 0)):
        raise ValueError('radius must be finite and positive')
    if not np.all(np.isfinite(density) & (density >= 0)):
        raise ValueError('density must be finite and nonnegative')
    if not np.all(np.isfinite(young) & (young > 0)):
        raise ValueError('young must be finite and positive')

    start, end = edges.T
    reference = field(reference_position, position.shape)
    rest = np.hypot.reduce(reference[:, end] - reference[:, start], axis=-1)
    length, tangent = _normalize(position[:, end] - position[:, start])
    product = radius[..., 0] * radius[..., 1]
    square = radius**2
    diagonal = 12 * square + 6 * product[..., None] + 2 * square[..., ::-1]
    cross = 3 * square.sum(axis=-1) + 4 * product
    endpoint_mass = (np.pi * rest / 60)[..., None] * (diagonal * density + cross[..., None] * density[..., ::-1])
    edge_mass = endpoint_mass.sum(axis=-1)
    fraction = np.divide(endpoint_mass[..., 1], edge_mass, out=np.full_like(rest, 0.5), where=edge_mass > 0)
    center = (1 - fraction[..., None]) * position[:, start] + fraction[..., None] * position[:, end]
    node_mass = np.zeros((nenv, nnode), dtype=dtype)
    np.add.at(node_mass, (slice(None), edges), endpoint_mass)
    body = node_mass[..., None] * field(acceleration, (nenv, 3))[:, None]

    compliance = rest * _inverse_modulus(radius, young) / (np.pi * product)
    stiffness = np.divide(1, compliance, out=np.zeros_like(rest), where=rest > 0)
    valid = (length > 0) & (rest > 0)
    tension = np.where(valid, stiffness * (length - rest), 0)
    force = tension[..., None] * tangent
    axial = cable_nodal_force.run(edges, force, -force, valid, nnode).node_force

    load = field(endpoint_load, (*shape, 3)) + field(edge_load, (*length.shape, 3))[:, :, None]
    forces = length[..., None, None] * (2 * load + load[:, :, ::-1]) / 6
    distributed = cable_nodal_force.run(edges, forces[:, :, 0], forces[:, :, 1], length > 0, nnode).node_force
    return CableTaperedSection(edge_mass, center, compliance, stiffness, tension, valid, node_mass,
                               body, distributed, axial, body + distributed + axial)
