"""Shared material quadrature and dynamic ports for distributed cable loads."""

from dataclasses import dataclass

import numpy as np

from neuron_sim.types import Binding

STAGES = ()
BINDING = Binding(
    segment='sph_cable_load',
    reads=('pos', 'vel', 'mass', 'fluid_density', 'valid', 'position', 'velocity', 'inv_mass',
           'node_valid', 'edge_valid', 'sample_valid', 'fixed'),
    writes=('active', 'sample_pos', 'sample_vel', 'tangent', 'length_weight', 'boundary_mass',
            'density_increment', 'density', 'pressure', 'pressure_force', 'viscosity_force',
            'particle_force', 'sample_force', 'node_force', 'reaction'),
)


@dataclass(frozen=True)
class Samples:
    """Static edges (S,2) and midpoint quadrature on material intervals.

    cuts (S,Q+1) or (Q+1,) partitions [0,1] on each edge. Effective radius
    broadcasts to (S,Q); use (S,1) for a constant radius per edge.
    """

    edges: np.ndarray
    fraction: np.ndarray
    weight: np.ndarray
    radius: np.ndarray

    def __init__(self, edges, cuts, radius):
        edges = np.array(edges, copy=True)
        if edges.ndim != 2 or edges.shape[1] != 2 or edges.dtype.kind not in 'iu' or np.any(edges < 0):
            raise ValueError('expected nonnegative integer edges (S,2)')
        cuts = np.asarray(cuts, dtype=np.float64)
        if cuts.ndim not in (1, 2) or cuts.shape[-1] < 2:
            raise ValueError('expected at least two material cuts')
        cuts = np.broadcast_to(cuts, (len(edges), cuts.shape[-1]))
        weight = np.diff(cuts, axis=1)
        if (not np.isfinite(cuts).all() or np.any(weight <= 0)
                or np.any(cuts[:, 0] != 0) or np.any(cuts[:, -1] != 1)):
            raise ValueError('material cuts must strictly partition [0,1]')
        fraction = (cuts[:, :-1] + cuts[:, 1:]) / 2
        radius = np.broadcast_to(np.asarray(radius, dtype=np.float64), weight.shape).copy()
        if not np.isfinite(radius).all() or np.any(radius <= 0):
            raise ValueError('expected positive finite radius')
        fields = dict(edges=edges, fraction=fraction, weight=weight, radius=radius)
        for name, field in fields.items():
            field.flags.writeable = False
            object.__setattr__(self, name, field)
