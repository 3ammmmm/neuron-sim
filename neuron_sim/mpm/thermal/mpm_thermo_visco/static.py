"""Standalone particle and grid ports; nnode is a static grid extent."""

from neuron_sim.types import Binding

STAGES = ()
BINDING = Binding(
    segment='mpm_thermo_visco',
    reads=('deformation_gradient', 'internal_strain', 'reference_volume', 'material', 'lame_lambda',
           'shear_modulus', 'branch_modulus', 'relaxation_time', 'temperature', 'temperature_knots',
           'shift_factors', 'dt', 'node_index', 'weight_gradient', 'particle_valid', 'neighbor_valid',
           'reference_temperature', 'expansion_coefficient', 'reference_axes', 'reduced_time', 'reset'),
    writes=('thermal_gradient', 'elastic_gradient', 'shift_factor', 'reduced_dt', 'reduced_time',
            'strain', 'internal_strain', 'second_piola', 'kirchhoff', 'dissipation', 'slot_force',
            'grid_force', 'valid', 'nonpositive_stretch', 'invalid_frame'),
)
