"""Lumped thermal capacities and explicit axial diffusion on cable segments."""

from typing import NamedTuple

import numpy as np


class CableHeat(NamedTuple):
    temperature: np.ndarray
    node_capacity: np.ndarray
    node_source: np.ndarray
    conduction: np.ndarray
    surface_loss: np.ndarray
    fixed_flux: np.ndarray
    fixed_heat: np.ndarray
    edge_temperature: np.ndarray
    edge_heat: np.ndarray
    net_heat: np.ndarray


def run(position, edges, temperature, area, conductivity, heat_capacity, dt, substeps=1,
        transfer=0, ambient=0, edge_source=0, node_source=0, fixed=False, perimeter=None) -> CableHeat:
    """Advance over scalar dt in equal forward Euler steps at fixed geometry.

    Positions (nenv, nnode, 3) set precision; edges (nedge, 2) are static.
    Temperature, fixed and node_source (W) broadcast to (nenv, nnode).
    Material and ambient fields broadcast to (nenv, nedge). Heat capacity
    and edge_source are per volume. Each end owns half the volume and half
    the lateral area; perimeter defaults to that of a circular section.

    Last substep input rates (W): conduction into each endpoint in edge order,
    surface_loss out of each segment, fixed_flux supplied by the thermostat.
    Zero-capacity nodes also hold their temperature. fixed_heat integrates
    thermostat power over dt. Final edge temperatures are spatial means;
    edge_heat and net_heat are stored energy changes (J) per edge and environment.
    """
    dtype = position.dtype
    if position.ndim != 3 or position.shape[-1] != 3 or dtype not in (np.float32, np.float64):
        raise ValueError('expected float32 or float64 positions of shape (nenv, nnode, 3)')
    if edges.ndim != 2 or edges.shape[1] != 2 or edges.dtype.kind not in 'iu':
        raise ValueError('expected integer edges of shape (nedge, 2)')
    nodes = position.shape[:2]
    if np.any(edges < 0) or np.any(edges >= nodes[1]):
        raise ValueError('node index out of range')
    if isinstance(substeps, bool) or not isinstance(substeps, (int, np.integer)) or substeps < 1:
        raise ValueError('expected a positive integer substep count')
    fixed = np.broadcast_to(fixed, nodes)
    if fixed.dtype != np.bool_:
        raise ValueError('expected a boolean fixed mask')

    start, end = edges.T
    length = np.hypot.reduce(position[:, end] - position[:, start], axis=-1)

    def field(value, shape=length.shape, nonnegative=False):
        array = np.broadcast_to(np.asarray(value, dtype=dtype), shape)
        if not np.isfinite(array).all() or (nonnegative and np.any(array < 0)):
            raise ValueError('expected finite fields and nonnegative material parameters and dt')
        return array

    def assemble(endpoint):
        total = np.zeros(nodes, dtype=dtype)
        np.add.at(total, (slice(None), edges), endpoint)
        return total

    step = field(dt, (), nonnegative=True) / int(substeps)
    initial = field(temperature, nodes)
    current = initial.copy()
    area = field(area, nonnegative=True)
    axial = field(conductivity, nonnegative=True) * area
    conductance = np.divide(axial, length, out=np.zeros_like(length), where=length > 0)
    perimeter = 2 * np.sqrt(np.pi * area) if perimeter is None else field(perimeter, nonnegative=True)
    cooling = field(transfer, nonnegative=True) * perimeter * length / 2
    ambient = field(ambient)
    volume = area * length
    capacity = volume * field(heat_capacity, nonnegative=True)
    node_capacity = assemble(capacity[..., None] / 2)
    source = field(node_source, nodes) + assemble((volume * field(edge_source))[..., None] / 2)
    active = ~fixed & (node_capacity > 0)
    fixed_heat = np.zeros_like(current)

    for _ in range(substeps):
        ends = current[:, edges]
        flow = conductance * (ends[..., 1] - ends[..., 0])
        conduction = np.stack((flow, -flow), axis=-1)
        loss = cooling[..., None] * (ends - ambient[..., None])
        power = source + assemble(conduction - loss)
        fixed_flux = np.where(fixed, -power, 0)
        fixed_heat += step * fixed_flux
        current[active] += step * power[active] / node_capacity[active]

    mean = current[:, edges].mean(axis=-1)
    edge_heat = capacity * (current - initial)[:, edges].mean(axis=-1)
    return CableHeat(current, node_capacity, source, conduction, loss.sum(axis=-1), fixed_flux,
                     fixed_heat, mean, edge_heat, edge_heat.sum(axis=1))
