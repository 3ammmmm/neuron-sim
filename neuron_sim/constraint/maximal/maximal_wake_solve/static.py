"""Standalone ports for a prescribed-support maximal-coordinate frame."""

from neuron_sim.types import Binding

STAGES = ()
BINDING = Binding(
    segment='maximal_wake_solve',
    reads=('state', 'quiet_time', 'prev_xpos', 'prev_xquat', 'mass', 'inertia', 'force', 'torque',
           'gravity', 'dt', 'joints', 'joint_id', 'beta', 'iterations', 'linear_threshold',
           'angular_threshold', 'sleep_duration', 'fixed', 'kinematic', 'history'),
    writes=('source', 'wake', 'first_awake', 'active', 'no_response', 'history_slot', 'seed',
            'impulse', 'state', 'quiet_time', 'history', 'flags'),
)
