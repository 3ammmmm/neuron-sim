"""Tensor ports for the standalone moving-source thermal frame."""

from neuron_sim.types import Binding

STAGES = ()
MIDPOINTS = (0.125, 0.375, 0.625, 0.875)
BINDING = Binding(
    'mpm_source_boundary_path',
    ('position', 'mass', 'volume', 'material', 'valid', 'enthalpy', 'node_index', 'weight', 'neighbor_valid',
     'knot_temperature', 'specific_heat', 'reference_temperature', 'reference_enthalpy', 'grid_shape',
     'conductance', 'substep_dt', 'start', 'end', 'radius', 'power', 'material_mask', 'on_time', 'off_time',
     'enabled', 'origin', 'spacing', 'fixed', 'fixed_temperature'),
    ('particle_enthalpy', 'particle_temperature', 'input_heat', 'fixed_heat', 'enthalpy_change',
     'supplied_heat', 'unabsorbed_heat', 'source_particle_heat', 'grid_temperature', 'conduction_heat',
     'step_fixed_heat', 'step_enthalpy', 'step_temperature'),
)
