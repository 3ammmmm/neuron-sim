"""Tensor ports for moving-support point loops; topology and budget are static."""

from neuron_sim.types import Binding

STAGES = ()

BINDING = Binding(
    'maxcoord_moving_loop',
    ('xpos', 'xquat', 'velocity', 'omega', 'inv_mass', 'inv_inertia',
     'support_xpos', 'support_xquat', 'support_velocity', 'support_omega', 'local_anchor', 'valid'),
    ('xpos', 'xquat', 'velocity', 'omega', 'position_residual', 'velocity_residual',
     'correction', 'impulse', 'support_correction', 'support_impulse', 'degenerate',
     'position_conflict', 'velocity_conflict'),
)
