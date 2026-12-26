"""Standalone fixed-slot resampling ports; geometry is model-side."""

from neuron_sim.types import Binding

STAGES = ()
STATE = (
    'particle_position', 'particle_velocity', 'particle_mass', 'reference_volume', 'material',
    'particle_valid', 'deformation_gradient', 'affine', 'history', 'particle_id', 'particle_fraction', 'next_id',
)
BINDING = Binding(
    'mpm_joint_resample',
    STATE + ('merge_slot', 'parent_slot', 'count', 'fraction', 'offset'),
    STATE + ('merge_target', 'child_slot', 'merge_reason', 'split_reason', 'retired', 'grid_mass', 'grid_momentum'),
)
