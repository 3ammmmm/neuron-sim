"""Array ports for the cable / FEM surface attachment step."""

from neuron_sim.types import Binding

STAGES = ()
BINDING = Binding(
    segment='cable_fem_attachment',
    reads=('cable_position', 'cable_velocity', 'cable_inv_mass', 'cable_fixed',
           'fem_position', 'fem_velocity', 'fem_inv_mass', 'fem_fixed',
           'rest_length', 'arc_length', 'faces', 'weights', 'stiffness', 'damping', 'dt', 'active'),
    writes=('valid', 'segment', 'cable_weights', 'cable_anchor', 'fem_anchor',
            'cable_anchor_velocity', 'fem_anchor_velocity', 'relative_position', 'relative_velocity',
            'link_force', 'cable_moment', 'fem_moment', 'cable_force', 'fem_force',
            'cable_reaction', 'fem_reaction', 'cable_velocity', 'fem_velocity'),
)
