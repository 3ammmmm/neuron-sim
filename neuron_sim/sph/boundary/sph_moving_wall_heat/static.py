"""Tensor ports for current-frame SPH wall heat exchange."""

from neuron_sim.types import Binding

STAGES = ()
BINDING = Binding(
    'sph_moving_wall_heat',
    ('pos', 'temperature', 'heat_capacity', 'volume', 'valid', 'boundary_pos',
     'boundary_volume', 'boundary_valid', 'wall_id', 'wall_temperature',
     'wall_capacity', 'wall_conductivity', 'wall_fixed', 'wall_valid', 'dt'),
    ('pair_valid', 'pair_conductance', 'pair_heat', 'fluid_heat', 'wall_heat',
     'external_heat', 'temperature', 'wall_temperature'),
)
