"""Tensor ports for the standalone implicit tetrahedral damping step."""

from neuron_sim.types import Binding

STAGES = ()
BINDING = Binding(
    'fem_consistent_damping',
    ('reference', 'tets', 'velocity', 'force', 'density', 'lame_lambda', 'lame_mu', 'alpha', 'beta',
     'dt', 'fixed', 'prescribed', 'valid'),
    ('mass', 'damping', 'next_velocity', 'reaction', 'nodal_power', 'power'),
)
