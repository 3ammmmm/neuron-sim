"""Versioned quadratic PIC / rigid exchange. Pass each returned Data to the next stage."""

import numpy as np

from neuron_sim.runtime.layout import field_shapes
from neuron_sim.mpm.core.mpm_batch_state import static as batch
from neuron_sim.coupling.mpm_rigid.mpm_rigid_exchange.static import BINDING, FIELDS, GATHER, REBUILD
from neuron_sim.constraint.maximal.maximal_free_motion import reference as maximal_free_motion
from neuron_sim.mpm.domain.mpm_grid_boundary.reference import mpm_grid_boundary
from neuron_sim.mpm.core.mpm_grid_to_particle.reference import mpm_grid_to_particle
from neuron_sim.mpm.core.mpm_particle_advection.reference import mpm_particle_advection
from neuron_sim.mpm.core.mpm_quadratic_transfer.reference import _stencil
from neuron_sim.coupling.mpm_rigid.mpm_rigid_coupling.reference import _scatter
from neuron_sim.types import make_data_class

_SPECS = {field.name: field for field in (*batch.FIELDS, *FIELDS)}
_Data = make_data_class(_SPECS)


def create(model, nenv, dtype=None):
    """Allocate a local batch without registering extensions. Supply geometry and body state before use."""
    dtype = model.dtype if dtype is None else dtype
    kinds = {'real': dtype, 'int': np.int32, 'bool': bool}
    arrays = {name: np.full((nenv, *field_shapes(spec, model)[0]), spec.zero, dtype=kinds[spec.kind])
              for name, spec in _SPECS.items()}
    arrays['deformation_gradient'][...] = np.eye(3)
    arrays['rigid_xquat'][..., 0] = 1
    arrays['rigid_id'][...] = np.arange(model.nbody)
    return _Data(nenv, dtype, **arrays)


def _check(model, data, binding):
    sizes = batch.dimensions(model)
    if sizes.nneighbor != 27:
        raise ValueError('quadratic exchange requires 27 neighbors')
    kinds = {'real': data.dtype, 'int': np.int32, 'bool': np.bool_}
    for name in binding.reads:
        spec = _SPECS[name]
        value = getattr(data, name)
        if value.dtype != kinds[spec.kind] or value.shape != (data.nenv, *field_shapes(spec, model)[0]):
            raise ValueError(f'invalid exchange field: {name}')
    version = data.particle_version
    if np.any((version < 0) | (version == np.iinfo(np.int32).max)):
        raise ValueError('invalid particle version')
    if (np.any(data.grid_version != version + int(binding is not REBUILD))
            or np.any(data.response_version != version + int(binding is GATHER))):
        raise ValueError(f'out-of-order grid or response version for {binding.segment}')
    if binding is not REBUILD and not np.all(np.isfinite(data.dt) & (data.dt > 0)):
        raise ValueError('expected finite positive dt')
    return sizes


def rebuild(model, data):
    """Rebuild only from committed particles. Prior responses remain invalid until run replaces them."""
    sizes = _check(model, data, REBUILD)
    origin, spacing = data.grid_origin[:, None], data.grid_spacing[:, None]
    if not np.isfinite(origin).all() or not np.all(np.isfinite(spacing) & (spacing > 0)):
        raise ValueError('invalid grid geometry')
    shape = np.asarray(sizes.grid_shape)
    coords = np.indices(shape, dtype=data.dtype).reshape(3, -1).T
    active = data.particle_valid & (data.particle_mass > 0)
    local = (np.where(active[..., None], data.particle_position, origin) - origin) / spacing
    index, inside, weight, gradient = _stencil(local, active, 0, 1, shape)
    gradient /= spacing[:, :, None]
    mass, momentum = _scatter(data.particle_mass, data.particle_velocity, index, weight, sizes.nnode)
    return data.replace(node_index=index, neighbor_valid=inside, weight=weight, weight_gradient=gradient,
                        grid_position=origin + coords * spacing, grid_mass=mass, grid_momentum=momentum,
                        grid_version=data.particle_version + 1)


def _contacts(data):
    env, slot = np.nonzero(data.enabled)
    node = data.boundary_node[env, slot]
    if np.any((node < 0) | (node >= data.grid_mass.shape[1])):
        raise IndexError('enabled boundary outside grid')
    for name, ids in (('boundary_id', data.boundary_id[env, slot]), ('boundary_node', node)):
        if np.any(ids < 0) or len(np.unique(np.stack((env, ids), axis=1), axis=0)) != len(env):
            raise ValueError(f'invalid or duplicate {name}')
    ids = data.rigid_id
    if np.any(ids < 0) or np.any(np.diff(np.sort(ids, axis=1), axis=1) == 0):
        raise ValueError('invalid or duplicate rigid_id')
    matches = ids[env] == data.boundary_body_id[env, slot, None]
    if not matches.any(axis=1).all():
        raise ValueError('unknown boundary_body_id')
    return env, slot, node, np.nonzero(matches)[1]


def run(model, data):
    """Resolve one current grid, using pre-step COMs and world contact points.

    Enabled boundary IDs and nodes are unique per environment. Many nodes may
    reference one rigid_id. impulse is on the grid, reaction on the boundary;
    body totals include fixed supports. grid_momentum remains pre-contact.
    """
    _check(model, data, BINDING)
    if np.any(data.contact_version != data.grid_version):
        raise ValueError('stale contact version')
    env, slot, node, body = _contacts(data)
    point = data.point[env, slot]
    arm = point - data.rigid_xpos[env, body]
    wall = np.zeros_like(data.point)
    wall[env, slot] = data.body_velocity[env, body] + np.cross(data.omega[env, body], arm)
    mass = data.grid_mass[..., None]
    free = np.divide(data.grid_momentum, mass, out=np.zeros_like(data.grid_momentum), where=mass > 0)
    _, corrected, _, _ = mpm_grid_boundary(
        data.grid_position[env, node, None], data.grid_mass[env, node, None], data.grid_momentum[env, node, None],
        point[:, None], data.normal[env, slot, None], wall[env, slot, None], data.distance[env, slot, None],
        data.friction[env, slot, None], True)
    velocity = free.copy()
    velocity[env, node] = corrected[:, 0]
    impulse = mass * (velocity - free)
    reaction = np.zeros_like(wall)
    reaction[env, slot] = -impulse[env, node]
    linear = np.zeros_like(data.rigid_xpos)
    angular = np.zeros_like(linear)
    np.add.at(linear, (env, body), reaction[env, slot])
    np.add.at(angular, (env, body), np.cross(arm, reaction[env, slot]))
    step = data.dt[:, None, None]
    rigid = maximal_free_motion.run(data.rigid_xpos, data.rigid_xquat, data.body_velocity, data.omega,
                                    data.body_mass, data.inertia, linear / step, angular / step, 0, data.dt,
                                    fixed=data.fixed)
    return data.replace(free_velocity=free, wall_velocity=wall, grid_velocity=velocity, impulse=impulse,
                        reaction=reaction, body_impulse=linear, angular_impulse=angular, rigid_xpos=rigid.xpos,
                        rigid_xquat=rigid.xquat, body_velocity=rigid.velocity, omega=rigid.omega,
                        response_version=data.grid_version.copy())


def gather(model, data):
    """Commit exactly one PIC gather from the corrected grid, not free velocity or a second impulse."""
    _check(model, data, GATHER)
    active = data.particle_valid & (data.particle_mass > 0)
    recovered = mpm_grid_to_particle(data.grid_velocity, data.node_index, data.weight, active, data.neighbor_valid)
    position = mpm_particle_advection(data.particle_position, recovered, data.dt, active)
    return data.replace(particle_velocity_new=recovered, particle_position=position,
                        particle_velocity=np.where(active[..., None], recovered, data.particle_velocity),
                        particle_version=data.response_version.copy())
