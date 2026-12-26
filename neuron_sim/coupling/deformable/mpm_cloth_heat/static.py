"""Direct particle/face exchange, distinct from the ordered grid segment."""

from neuron_sim.types import Binding

STAGES = ()
BINDING = Binding('mpm_cloth_enthalpy', (
    'position', 'mass', 'specific_enthalpy', 'material', 'valid', 'particle_fixed',
    'cloth_position', 'cloth_capacity', 'cloth_temperature', 'cloth_fixed', 'face',
    'face_active', 'radius', 'conductance', 'dt'), (
    'initial_temperature', 'sample_position', 'sample_area', 'sample_temperature',
    'weight', 'pair_heat', 'particle_heat', 'node_heat', 'particle_fixed_heat',
    'cloth_fixed_heat', 'specific_enthalpy', 'particle_temperature', 'cloth_temperature'))
