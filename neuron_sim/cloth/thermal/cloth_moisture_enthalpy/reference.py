"""Capillary transport and sensible enthalpy on a cloth edge network."""

from typing import NamedTuple

import numpy as np


class ClothMoistureEnthalpy(NamedTuple):
    edge_mass: np.ndarray
    edge_enthalpy: np.ndarray
    water_mass: np.ndarray
    wet_mass: np.ndarray
    heat_capacity: np.ndarray
    temperature: np.ndarray
    water_before: np.ndarray
    water_after: np.ndarray
    heat_before: np.ndarray
    heat_after: np.ndarray


def cloth_moisture_enthalpy(
    edges, water_mass, temperature, dry_mass, dry_heat_capacity, water_specific_heat, conductance, dt, *, active=True,
) -> ClothMoistureEnthalpy:
    """Advance matching (E,V) float states without external mass or heat sources.

    Dry mass (kg) and dry heat capacity (J/K) broadcast to nodes. Each
    (P,2) edge requests dt * conductance * difference in old water/dry mass
    ratios. Conductance (kg/s) and active broadcast to (E,P); dt (s) and
    water specific heat (J/kg/K) to (E,). Parallel edges count separately.
    A donor shares only its old water proportionally across requests.

    Edge outputs (E,P) are step totals (kg, J), positive direction first to
    second endpoint. Water carries its donor's old temperature. Nodes with
    no incoming water retain their temperature even if drained completely.
    Global totals (E,) use sensible heat relative to the temperature zero.
    """
    water_mass, temperature = np.asarray(water_mass), np.asarray(temperature)
    nodes = water_mass.shape
    dtype = water_mass.dtype
    if water_mass.ndim != 2 or temperature.shape != nodes:
        raise ValueError('expected water mass and temperature (environment, vertex)')
    if dtype not in (np.float32, np.float64) or temperature.dtype != dtype:
        raise TypeError('expected matching float32 or float64 states')
    edges = np.asarray(edges)
    if edges.ndim != 2 or edges.shape[1] != 2 or edges.dtype.kind not in 'iu':
        raise ValueError('expected integer edges (edge, 2)')
    if np.any(edges < 0) or np.any(edges >= nodes[1]):
        raise IndexError('edge vertex out of bounds')
    active = np.broadcast_to(active, (nodes[0], len(edges)))
    if active.dtype != np.bool_:
        raise TypeError('expected boolean edge mask')

    def field(value, shape):
        return np.broadcast_to(np.asarray(value, dtype=dtype), shape)

    dry_mass = field(dry_mass, nodes)
    dry_heat_capacity = field(dry_heat_capacity, nodes)
    specific = field(water_specific_heat, nodes[:1])[:, None]
    step = field(dt, nodes[:1])[:, None]
    rate = np.where(active, field(conductance, active.shape), 0)
    if not all(np.isfinite(value).all() for value in (
        water_mass, temperature, dry_mass, dry_heat_capacity, specific, step, rate,
    )):
        raise ValueError('expected finite states and material parameters')
    if np.any(dry_mass <= 0) or np.any(specific <= 0):
        raise ValueError('expected positive dry mass and water specific heat')
    if any(np.any(value < 0) for value in (water_mass, dry_heat_capacity, step, rate)):
        raise ValueError('expected nonnegative water mass, dry heat capacity, dt and conductance')

    first, second = edges.T
    moisture = water_mass / dry_mass
    request = step * rate * (moisture[:, first] - moisture[:, second])
    batch = np.arange(nodes[0])[:, None]
    donor = (batch, np.where(request >= 0, first, second))
    receiver = (batch, np.where(request >= 0, second, first))
    demand = np.zeros_like(water_mass)
    np.add.at(demand, donor, abs(request))
    outgoing = np.minimum(demand, water_mass)
    scale = np.divide(outgoing, demand, out=np.zeros_like(demand), where=demand > 0)
    edge_mass = request * scale[donor]
    carried = abs(edge_mass) * specific * temperature[donor]
    edge_enthalpy = np.where(request >= 0, carried, -carried)

    incoming = np.zeros_like(water_mass)
    incoming_heat = np.zeros_like(water_mass)
    np.add.at(incoming, receiver, abs(edge_mass))
    np.add.at(incoming_heat, receiver, carried)
    retained = water_mass - outgoing
    updated = retained + incoming
    capacity = dry_heat_capacity + updated * specific
    heat = (dry_heat_capacity + retained * specific) * temperature + incoming_heat
    mixed = np.divide(heat, capacity, out=temperature.copy(), where=incoming > 0)
    initial_heat = (dry_heat_capacity + water_mass * specific) * temperature
    return ClothMoistureEnthalpy(
        edge_mass, edge_enthalpy, updated, dry_mass + updated, capacity, mixed,
        water_mass.sum(axis=1), updated.sum(axis=1), initial_heat.sum(axis=1), (capacity * mixed).sum(axis=1),
    )
