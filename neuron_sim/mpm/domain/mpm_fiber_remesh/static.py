"""Fixed fiber-batch particle/group capacities; every array starts with env.

particle_id, material and particle_fraction use particle slots (fraction may
append species axes). group_id and material_slot index (particle, group);
activation, stretch and fiber_energy share those axes, directions append xyz.
Absent groups have both labels -1 and zero history. Retired particles have
ID -1, false validity and zero payload. Scratch, including stencils, expires.

One operation per call. Split requests (env, request) append child for shares
and child_slot, then xyz for offsets. Invalid splits, particle or int32 ID
exhaustion reject the environment (unhandled, child_slot=-1). Merge requests
append xyz for cell; reason 0..5 follows material coarsening, 6 rejects missing groups,
7 rejects different material rows. No partial bucket writes. target_slot
and retired refer to input particles (-1 mapping for inactive inputs).
Malformed layouts, identities and material references raise before commit.
"""

from neuron_sim.mpm.core.mpm_batch_state import static as batch
from neuron_sim.mpm.core.mpm_fiber_batch import static as fiber
from neuron_sim.types import Binding

STAGES = ()
MISSING_GROUP = 6
MATERIAL_CONFLICT = 7
BASE = ('volume_ratio', 'plastic_ratio', 'lame_lambda', 'shear_modulus', 'bulk_modulus', 'viscosity')
GROUP = ('group_id', 'material_slot', 'reference_direction', 'activation')
STATE = batch.STATE + tuple(name for name in batch.READ_ONLY if batch.AXES[name][0] == 'particle') + (
    'particle_id', 'material', 'particle_fraction', *GROUP)
BINDING = Binding('mpm_fiber_remesh', ('env_id', *STATE, 'parent_slot', 'split_count', 'fraction', 'offset',
                                       'cell', 'merge_material', 'merge_count'),
                  STATE + fiber.HISTORY[2:] + batch.SCRATCH + ('child_slot', 'unhandled', 'target_slot',
                                                               'retired', 'reason'))
