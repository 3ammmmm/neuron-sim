"""Local extension alongside mpm_batch_state; one contact slot per MPM plane."""

from neuron_sim.runtime.layout import FieldSpec
from neuron_sim.mpm.core.mpm_batch_state import static as batch
from neuron_sim.types import Binding

STAGES = ()


def _contacts(model):
    return batch.dimensions(model).nplane


def _fields(kind, shape, names):
    return tuple(FieldSpec(name, shape, kind, 'mpm', name) for name in names.split())


FIELDS = (
    *_fields('real', (), 'dt'),
    *_fields('real', (3,), 'grid_origin grid_spacing'),
    *_fields('int', (), 'grid_version contact_version response_version particle_version'),
    *_fields('int', (_contacts,), 'boundary_id boundary_body_id boundary_node'),
    *_fields('int', ('nbody',), 'rigid_id'),
    *_fields('bool', ('nbody',), 'fixed'),
    *_fields('real', ('nbody',), 'body_mass'),
    *_fields('real', ('nbody', 3, 3), 'inertia'),
    *_fields('real', ('nbody', 4), 'rigid_xquat'),
    *_fields('real', ('nbody', 3), 'rigid_xpos body_velocity omega body_impulse angular_impulse'),
)

_VERSIONS = ('particle_version', 'grid_version', 'response_version')
_PARTICLES = ('particle_position', 'particle_velocity', 'particle_mass', 'particle_valid')
_STENCIL = ('node_index', 'neighbor_valid', 'weight')
_GRID = ('grid_position', 'grid_mass', 'grid_momentum')
_RIGID = ('rigid_xpos', 'rigid_xquat', 'body_velocity', 'omega')

REBUILD = Binding(
    'mpm_rigid_rebuild', (*_VERSIONS, *_PARTICLES, 'grid_origin', 'grid_spacing'),
    (*_STENCIL, 'weight_gradient', *_GRID, 'grid_version'),
)
BINDING = Binding(
    'mpm_rigid_exchange',
    (*_VERSIONS, 'contact_version', 'dt', *_GRID, 'boundary_id', 'boundary_node', 'boundary_body_id',
     'enabled', 'point', 'normal', 'distance', 'friction', 'rigid_id', 'fixed', 'body_mass', 'inertia', *_RIGID),
    ('free_velocity', 'wall_velocity', 'grid_velocity', 'impulse', 'reaction', 'body_impulse',
     'angular_impulse', *_RIGID, 'response_version'),
)
GATHER = Binding(
    'mpm_rigid_gather', (*_VERSIONS, 'dt', *_PARTICLES, *_STENCIL, 'grid_velocity'),
    ('particle_velocity_new', 'particle_velocity', 'particle_position', 'particle_version'),
)
