"""Ports for conservative remapping followed by target-cloud stress feedback."""

from neuron_sim.types import Binding

STAGES = ()
BINDING = Binding(
    'sph_visco_remap',
    ('source_weight', 'source_mass', 'source_vel', 'source_valid', 'source_conformation',
     'source_history_material', 'target_pos', 'target_valid', 'material', 'smoothing_length',
     'modulus', 'relaxation_time', 'dt'),
    ('mass', 'momentum', 'unallocated_mass', 'unallocated_momentum', 'remapped_vel',
     'remapped_conformation', 'valid', 'density', 'pair', 'pair_valid', 'grad_i',
     'gradient', 'conformation', 'history_material', 'stress', 'pair_force', 'force', 'vel'),
)
