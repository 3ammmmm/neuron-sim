"""The step variant ``advance='batch'`` against ``sph_batch_state`` on the state the step starts from.

The pair capacity of ``SMALL`` holds half of the pairs, so the cell pairs of the default advance
are truncated and the skin-cache pairs of the batch advance are not.
"""

import numpy as np

import neuron_sim as ns
from neuron_sim import ops
from tests.sph.wiring.test_sph_compression_loss import simulation, state
from tests.sph.wiring.test_sph_implicit_viscosity import close, groups, kicked, variant

SMALL = ns.sph.Config(4, 3, origin=(-.5,) * 3, cell_size=.5, viscosity=.03125)
BATCH = ('particle_id', 'generation', 'next_id', 'material_id', 'smoothing_length', 'skin', 'cache_pos',
         'cache_particle_id', 'cache_valid', 'cache_smoothing_length', 'cache_skin', 'cache_pair',
         'cache_generation', 'cache_pair_valid')


def test_batch_state_variant():
    data = state(SMALL)
    actual, fields, plain = variant(data, SMALL, advance='batch')
    fields.update(simulation(data, SMALL).solver('sph').read(*BATCH))
    layout_type = ops.reference('sph_batch_state', 'BatchLayout')
    names = ops.reference('sph_batch_state', 'BINDING').writes

    def expected(group, radius):
        layout = layout_type(len(group['pos']), SMALL.nparticle, SMALL.nparam, group['pos'].dtype)
        batch = layout.empty().replace(**{name: group['cache_pair_valid' if name == 'pair_valid' else name]
                                          for name in names})
        evaluated, _ = layout.step(batch, radius, group['skin'], 0, viscosity=SMALL.viscosity)
        pos, vel, _ = kicked(group, evaluated.force)
        return {'pos': pos, 'vel': vel, 'density': evaluated.density}

    want = groups(fields, expected)
    assert not np.allclose(want['vel'], plain['vel'], rtol=0, atol=1e-7)
    close({name: actual[name] for name in want}, want)
