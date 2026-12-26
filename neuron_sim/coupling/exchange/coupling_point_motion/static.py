"""Snapshot ports for rigid point motion, without loads or state commits."""

from neuron_sim.types import Binding

STAGES = ()
BINDING = Binding(
    'coupling_point_motion',
    ('xpos', 'xquat', 'body_ipos', 'body_velocity', 'omega', 'body_id', 'local_anchor', 'valid', 'active'),
    ('point_position', 'point_velocity', 'point_valid'),
)
