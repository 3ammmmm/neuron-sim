"""Tensor ports for one cable and its two supports per environment."""

from neuron_sim.types import Binding

STAGES = ()
STATE = ('mass_id', 'end', 'held', 'arc_length', 'position', 'velocity', 'interval')
BINDING = Binding(
    'cable_reel_handoff',
    STATE + ('mass', 'relative_speed', 'actual_change', 'endpoint_position', 'endpoint_velocity',
             'cable_force', 'external_force', 'dt', 'release', 'release_arc', 'release_position', 'release_velocity'),
    STATE + ('captured', 'active_time', 'remaining', 'unused_travel', 'cable_reaction', 'received_impulse',
             'release_impulse', 'holding_impulse', 'support_reaction'),
)
