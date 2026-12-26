"""Environment-first record ports for moving-frame remeshing."""

from neuron_sim.types import Binding

BINDING = Binding(
    'mpm_frame_remesh',
    ('particles', 'particle_id', 'particle_fraction', 'history_valid', 'frame', 'current',
     'cell', 'material', 'survivors', 'parent_id', 'count', 'fraction', 'offset', 'spacing', 'grid_shape', 'origin'),
    ('particles', 'world', 'particle_id', 'particle_fraction', 'history_valid', 'target_slot', 'retired',
     'child_slot', 'reason', 'committed', 'transfer'),
)
