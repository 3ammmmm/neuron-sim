"""Standalone projection ports; model topology is shared across environments."""

from collections import namedtuple

from neuron_sim.types import Binding

STAGES = ()
BINDING = Binding(
    'coupling_generalized_load',
    ('cdof', 'subtree_com', 'body_id', 'source_id', 'linear_impulse', 'angular_impulse',
     'reference_point', 'dt', 'valid', 'fixed', 'kinematic'),
    ('qfrc_coupling', 'dof_valid', 'projected', 'source_body_id', 'projected_source_id'),
)
Projection = namedtuple('Projection', BINDING.writes)
