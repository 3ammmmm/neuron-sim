"""The MPM-rigid exchange stage computed by mpm_rigid_coupling: ``Options(link, variant='mpm_rigid_coupling')``.

Between the grid rebuild and the particle gather of the MPM-rigid step, the operator scatters the committed
particles, resolves the enabled boundary contacts against the moving bodies and corrects the grid. Its grid
velocities, impulses and per-body impulses replace the exchange outputs; the per-contact reactions are its grid
impulses at the contact nodes, which the link settles through the generalized rigid load as it does the
exchange's. Environments sharing one grid geometry go through one call. The operator's own particle gather and
free-body motion are not committed (the link's gather follows); its body poses and speeds are kept as the
exchange's predicted records.
"""

from copy import copy
from functools import partial

import numpy as np

from neuron_sim import ops

_GRID = ('position', 'mass', 'velocity', 'valid', 'dt', 'xpos', 'xquat', 'body_velocity', 'omega', 'body_mass',
         'inertia', 'fixed', 'node_index', 'body_id', 'point', 'normal', 'distance', 'friction', 'enabled')


def _contacts(batch):
    """Body slot of every contact: the slot whose rigid_id is the contact's boundary_body_id (0 when disabled)."""
    matches = batch.boundary_body_id[..., None] == batch.rigid_id[:, None]
    if np.any(batch.enabled & (matches.sum(axis=2) != 1)):
        raise ValueError('unknown or ambiguous boundary_body_id')
    return np.where(batch.enabled, matches.argmax(axis=2), 0).astype(np.int32)


def _kernel(model, grid, rows, inputs, launch):
    from neuron_sim.coupling.mpm_rigid.mpm_rigid_coupling.kernel import BINDING, Grid
    from neuron_sim.types import make_data_class

    origin, spacing, shape = grid
    nparticle, nbody, ncontact = inputs['position'].shape[1], inputs['xpos'].shape[1], inputs['point'].shape[1]
    key = Grid(nparticle, tuple(map(float, origin)), tuple(map(float, spacing)), shape, nbody, ncontact)
    kernel = model.cache(('mpm_rigid_coupling', 'variant', key), lambda: ops.build('mpm_rigid_coupling', key))
    nodes = int(np.prod(shape))
    outputs = dict(grid_mass=(nodes,), grid_momentum=(nodes, 3), free_velocity=(nodes, 3),
                   wall_velocity=(ncontact, 3), grid_velocity=(nodes, 3), grid_impulse=(nodes, 3),
                   body_impulse=(nbody, 3), angular_impulse=(nbody, 3), inv_inertia=(nbody, 3, 3), inv_mass=(nbody,),
                   particle_velocity=(nparticle, 3), particle_position=(nparticle, 3))
    count = len(rows)
    dtype = inputs['position'].dtype
    arrays = {name: np.ascontiguousarray(inputs[name][rows]) for name in _GRID}
    arrays.update({name: np.zeros((count, *tail), dtype) for name, tail in outputs.items()})
    data = make_data_class(tuple(dict.fromkeys(BINDING.reads + BINDING.writes)))(count, dtype, **arrays)
    leaf = copy(kernel)
    leaf.simulate_batch = partial(launch, kernel)
    result = leaf.simulate(data)
    return {name: getattr(result, name) for name in BINDING.writes}


def run(model, batch, particles, *, launch=None):
    """Exchange-stage outputs for ``batch`` (the stage's ports); ``particles`` holds the committed particle fields."""
    from neuron_sim.mpm.core.mpm_batch_state import static as layout

    shape = tuple(int(size) for size in layout.dimensions(model).grid_shape)
    dtype = batch.dtype
    inputs = dict(position=particles.particle_position, mass=particles.particle_mass,
                  velocity=particles.particle_velocity, valid=particles.particle_valid, dt=batch.dt,
                  xpos=batch.rigid_xpos, xquat=batch.rigid_xquat, body_velocity=batch.body_velocity,
                  omega=batch.omega, body_mass=batch.body_mass, inertia=batch.inertia, fixed=batch.fixed,
                  node_index=np.where(batch.enabled, batch.boundary_node, 0), body_id=_contacts(batch),
                  point=batch.point, normal=batch.normal, distance=batch.distance, friction=batch.friction,
                  enabled=batch.enabled)
    names = ('free_velocity', 'wall_velocity', 'grid_velocity', 'grid_impulse', 'body_impulse', 'angular_impulse')
    outputs = {name: np.zeros_like(getattr(batch, 'impulse' if name == 'grid_impulse' else name)) for name in names}
    rigid = {name: getattr(batch, name).copy() for name in ('rigid_xpos', 'rigid_xquat', 'body_velocity', 'omega')}
    spacing = np.broadcast_to(particles.grid_spacing, particles.grid_origin.shape)
    geometry = np.concatenate((particles.grid_origin, spacing), axis=1)
    for key in np.unique(geometry, axis=0):
        rows = np.flatnonzero((geometry == key).all(axis=1))
        origin, spacing = key[:3].astype(dtype), key[3:].astype(dtype)
        if launch is None:
            result = ops.reference('mpm_rigid_coupling')(
                inputs['position'][rows], inputs['mass'][rows], inputs['velocity'][rows], inputs['valid'][rows],
                origin, spacing, shape, inputs['dt'][rows],
                **{name: inputs[name][rows] for name in _GRID[5:]})
            values = result._asdict()
            values.update(xpos=result.rigid.xpos, xquat=result.rigid.xquat, body_velocity=result.rigid.velocity,
                          omega=result.rigid.omega)
        else:
            values = _kernel(model, (origin, spacing, shape), rows, inputs, launch)
        for name in names:
            outputs[name][rows] = values[name]
        for name, source in (('rigid_xpos', 'xpos'), ('rigid_xquat', 'xquat'), ('body_velocity', 'body_velocity'),
                             ('omega', 'omega')):
            rigid[name][rows] = values[source]
    env, slot = np.nonzero(batch.enabled)
    reaction = np.zeros_like(batch.point)
    reaction[env, slot] = -outputs['grid_impulse'][env, batch.boundary_node[env, slot]]
    return batch.replace(free_velocity=outputs['free_velocity'], wall_velocity=outputs['wall_velocity'],
                         grid_velocity=outputs['grid_velocity'], impulse=outputs['grid_impulse'], reaction=reaction,
                         body_impulse=outputs['body_impulse'], angular_impulse=outputs['angular_impulse'], **rigid,
                         response_version=batch.grid_version.copy())
