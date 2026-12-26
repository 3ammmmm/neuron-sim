"""The ``after`` term ``sph_particle_shift`` against the operator on the frame the step left."""

import numpy as np

from neuron_sim import ops
from neuron_sim.sph.wiring._frame import neighbor_lists
from tests.sph.wiring.test_sph_compression_loss import after_term, one, same, simulation, state

CONSTANTS = dict(strength=.125, max_shift=.0625, surface_threshold=2.)


def test_particle_shift_after_step():
    tension, shift = ops.reference('sph_surface_tension'), ops.reference('sph_particle_shift')

    def update(fields, dt, solver):
        ids, flags = neighbor_lists(fields['pair'], fields['pair_valid'], fields['valid'].shape[1])
        pos, vel = fields['pos'].copy(), fields['vel'].copy()
        for env in range(len(pos)):
            row, radius = one(fields, env), fields['support'][env]
            color = tension(row['pos'], row['vel'], row['mass'], row['density'], ids[env:env + 1],
                            flags[env:env + 1], radius, 0, 0, row['valid'],
                            gradient_threshold=CONSTANTS['surface_threshold'])
            normal = np.where(color['surface'][..., None], -color['gradient'], 0)
            result = shift(row['pos'], row['vel'], row['mass'], row['density'], radius, CONSTANTS['strength'],
                           CONSTANTS['max_shift'], row['valid'], np.zeros_like(row['valid']), row['pair'],
                           row['pair_valid'], normal)
            pos[env], vel[env] = result['pos'][0], result['vel'][0]
        return {'pos': pos, 'vel': vel}

    expected = after_term(state(), update)
    sim = simulation(state(), terms=(ops.Use('sph_particle_shift', **CONSTANTS),))
    sim.step()
    same(sim, expected)
