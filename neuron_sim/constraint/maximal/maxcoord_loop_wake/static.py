"""Tensor ports for the first maximal-coordinate loop response."""

from neuron_sim.types import Binding

STAGES = ()
BINDING = Binding(
    'maxcoord_loop_wake',
    ('xpos', 'xquat', 'qvel', 'qacc_warmstart', 'sleeping', 'quiet_time', 'mass', 'inertia',
     'force', 'torque', 'body_id', 'local_anchor', 'valid', 'previous_valid', 'dt', 'regularization',
     'linear_threshold', 'angular_threshold', 'sleep_duration', 'fixed', 'kinematic'),
    ('body_island', 'wake', 'first_awake', 'active', 'joint_active', 'impulse', 'qvel',
     'qacc_warmstart', 'sleeping', 'quiet_time', 'previous_valid', 'flags'),
)
