"""Direct particle/segment coupling, distinct from the grid exchange."""

from neuron_sim.types import Binding

STAGES = ()
BINDING = Binding('mpm_pbd_attachment_heat', (
    'timestep', 'particle_id', 'particle_valid', 'mass', 'specific_enthalpy', 'material',
    'knot_temperature', 'specific_heat', 'reference_enthalpy',
    'node_id', 'node_valid', 'node_temperature', 'capacity', 'fixed_temperature', 'position', 'inv_mass',
    'segment_id', 'segment_valid', 'endpoint_id', 'original_length', 'rest_length', 'reference_temperature',
    'expansion', 'compliance', 'attached', 'attachment_particle_id', 'attachment_segment_id', 'weights',
    'conductance'), (
    'active', 'point_temperature', 'exchange', 'particle_heat', 'specific_enthalpy', 'particle_temperature',
    'node_heat', 'compensation', 'external_heat', 'node_temperature', 'effective_length', 'position',
    'multiplier', 'reaction'))
