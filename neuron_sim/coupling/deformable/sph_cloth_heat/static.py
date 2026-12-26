"""Fixed-sweep ports; topology, material samples and iterations are build constants."""

from neuron_sim.types import Binding

STAGES = ()
BINDING = Binding(
    'sph_cloth_heat',
    ('pos', 'temperature', 'heat_capacity', 'valid', 'node_pos', 'node_temperature',
     'node_heat_capacity', 'fixed', 'resistance', 'smoothing_length', 'dt', 'particle_fixed'),
    ('sample_pos', 'sample_area', 'weight', 'heat_rate', 'corner_heat', 'heat', 'node_heat',
     'fixed_heat', 'external_heat', 'temperature', 'node_temperature', 'bad_env', 'particle_fixed_heat'),
)
