"""The ``before`` term ``sph_vorticity`` against the operator on the frame the step starts from."""

import numpy as np

from neuron_sim import ops
from tests.sph.wiring.test_sph_compression_loss import before_term, one, same, simulation, state


def test_vorticity_before_step():
    vorticity = ops.reference('sph_vorticity')

    def update(fields, dt, solver):
        vel = fields['vel'].copy()
        for env in range(len(vel)):
            row = one(fields, env)
            vel[env] = vorticity(row['pos'], row['vel'], row['mass'], row['density'], fields['support'][env], .5,
                                 dt[env:env + 1], row['valid'], np.zeros_like(row['valid']), row['pair'],
                                 row['pair_valid'])['vel'][0]
        return {'vel': vel}

    expected = before_term(state(), update)
    sim = simulation(state(), terms=(ops.Use('sph_vorticity', epsilon=.5, fixed=False),))
    sim.step()
    same(sim, expected)
