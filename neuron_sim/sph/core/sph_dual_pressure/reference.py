"""Two SPH pressure projections on one frozen frame."""

import numpy as np

from neuron_sim.sph.core.sph_density_projection.reference import sph_density_projection
from neuron_sim.sph.core.sph_divergence.reference import sph_divergence


def sph_dual_pressure(pos, vel, mass, density, reference_density, valid, fixed,
                      pair, pair_valid, grad_i, dt, divergence_iterations, density_iterations,
                      *, min_neighbors=1):
    """Correct velocity divergence, then density, and advance position once.

    pos (E,N,3) sets precision. Supply each undirected pair once (E,P,2)
    with its mask (E,P) and first-end gradient (E,P,3). Both stages omit
    invalid particles and nonpositive or nonfinite masses and densities.
    Fixed particles keep their prescribed state. min_neighbors applies only
    to density pressure generation. dt is scalar or (E,).

    The two pressure_delta histories (E,rounds,N) are increments in distinct
    units. divergence_vel is the density predictor's input; pos and vel are
    the committed state. Supply fresh frame data on the next call.
    """
    pos = np.asarray(pos)
    vel = np.asarray(vel, dtype=pos.dtype)
    density = np.asarray(density, dtype=pos.dtype)
    valid = np.asarray(valid, dtype=bool)
    if vel.shape != pos.shape or valid.shape != density.shape:
        raise ValueError('pos and vel must match, as must valid and density')
    active = valid & np.isfinite(density) & (density > 0)
    graph = (active, fixed, pair, pair_valid, grad_i)
    first = sph_divergence(vel, mass, density, *graph, divergence_iterations)
    second = sph_density_projection(pos, first['vel'], mass, density, reference_density,
                                    *graph, dt, density_iterations, min_neighbors=min_neighbors)
    return dict(divergence=first['divergence'], divergence_vel=first['vel'],
                divergence_pressure_delta=first['pressure_delta'],
                density_pressure_delta=second['pressure_delta'], density_rate=second['density_rate'],
                predicted_density=second['predicted_density'], constraint=second['constraint'],
                pos=second['pos'], vel=second['vel'])
