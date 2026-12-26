"""Tensor ports and a reusable single-precision periodic SPH batch."""

import numpy as np

from neuron_sim.types import Binding

STAGES = ()
BINDING = Binding(
    'sph_periodic_multires',
    ('pos', 'vel', 'mass', 'valid', 'origin', 'box_size', 'periodic', 'smoothing_length',
     'reference_density', 'pressure_coefficient', 'external_force', 'dt', 'crossings'),
    ('wrapped_pos', 'pair', 'displacement', 'neighbor_valid', 'pair_valid', 'weight', 'grad',
     'density', 'pressure', 'pair_force', 'force', 'count', 'total_force', 'pos', 'vel', 'crossings', 'bad_mass'),
)


def float32_inputs(nenv=1):
    """Fresh arrays in binding order, including a one-sided corner pair."""
    def batch(values):
        return np.tile(np.asarray(values, np.float32), (nenv, 1))

    pos = np.tile(np.array([[.125, .125, .125], [1.875, 2.875, 3.875],
                            [.5, .375, .25], [1, 1, 2]], np.float32), (nenv, 1, 1))
    mass = batch([1, 2, .75, 1.5])
    mass[:, 1] += np.arange(nenv, dtype=np.float32) / 128
    return dict(pos=pos, vel=np.full_like(pos, .25), mass=mass, valid=np.ones_like(mass, bool),
                origin=np.zeros(3, np.float32), box_size=np.array([2, 3, 4], np.float32),
                periodic=np.ones(3, bool), smoothing_length=batch([.375, .875, .75, 1]),
                reference_density=batch([1, 2, 1, 3]), pressure_coefficient=batch([.5, .75, 1, .25]),
                external_force=np.zeros_like(pos), dt=np.full(nenv, 1/64, np.float32),
                crossings=np.zeros_like(pos, np.int64))
