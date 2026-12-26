"""Per-plane boundary reactions of the last MPM step: ``sim.query('mpm_boundary_reactions', ...)``.

The step projects the grid velocity on its boundary planes one plane after the other, in plane order,
and keeps only the velocity before the first plane (``free_velocity``) and after the last one
(``grid_velocity``). The operator needs the velocity on both sides of each plane, so this glue
repeats the step's own ``mpm_grid_boundary`` call with one plane enabled at a time, starting from
``free_velocity``; the last snapshot is the velocity after the boundary (the step's
``grid_velocity`` when no velocity term follows the boundary). Impulses, power and moments are then
attributed to particles and materials on the step's stencil. The material of a particle is the
added field ``material_id`` when the frame carries it, else 0. The query is refused after a step
that applied the boundary otherwise: a grid solve with one field per phase (``mpm_multimaterial``,
``mpm_phase_exchange``, ``mpm_porosity_evolution``: the boundary acts on each phase field) or the
velocity term ``mpm_viscous_stress`` (it projects the velocity on the planes a second time). Both
NumPy references run on the host on every device.
"""

import numpy as np

from neuron_sim import ops

__all__ = ['run', 'snapshots']


def _name(item):
    return ops.get(item.name if isinstance(item, ops.Use) else item).name


def _refuse_options(options):
    """Refuse the options under which the step did not apply the boundary once to ``free_velocity``."""
    solve = _name(options.grid_solve)
    if solve != 'mpm_grid_update':
        raise NotImplementedError(f'mpm_boundary_reactions: not after grid_solve={solve!r}, which applies the '
                                  'boundary to each phase field; the single free_velocity does not hold them')
    if 'mpm_viscous_stress' in (_name(item) for item in options.velocity_terms):
        raise NotImplementedError("mpm_boundary_reactions: not with velocity_terms 'mpm_viscous_stress', which "
                                  'projects the velocity on the planes a second time')


def snapshots(grid_position, grid_mass, free_velocity, point, normal, wall_velocity, distance, friction, enabled):
    """Return the grid velocity before and after each plane, both (nenv, nplane, nnode, 3)."""
    nplane = normal.shape[-2]
    if not nplane:
        empty = np.zeros((len(grid_mass), 0, *free_velocity.shape[1:]), free_velocity.dtype)
        return empty, empty.copy()
    boundary = ops.reference('mpm_grid_boundary')
    velocity = free_velocity
    before, after = [], []
    for plane in range(nplane):
        alone = enabled & (np.arange(nplane) == plane)
        before.append(velocity)
        _, velocity, _, _ = boundary(grid_position, grid_mass, grid_mass[..., None] * velocity, point, normal,
                                     wall_velocity, distance, friction, alone)
        after.append(velocity)
    return np.stack(before, axis=1), np.stack(after, axis=1)


def run(sim, opt, grid_position, grid_mass, free_velocity, point, normal, wall_velocity, distance, friction,
        enabled, particle_mass, node_index, weight, particle_valid, neighbor_valid, reference=None):
    """Return the operator's ``Reactions``, every field starting with (nenv, nplane).

    ``reference`` is the point moments are taken about, broadcast to (nenv, nplane, 3); the origin
    when omitted.
    """
    solver = sim.solver('mpm')
    _refuse_options(solver.options)
    if 'material_id' in solver.fields:
        material = solver.read('material_id')['material_id']
    else:
        material = np.zeros(particle_valid.shape, np.int32)
    nmaterial = int(material[particle_valid].max(initial=0)) + 1
    before, after = snapshots(grid_position, grid_mass, free_velocity, point, normal, wall_velocity, distance,
                              friction, enabled)
    dtype = grid_mass.dtype
    if reference is None:
        reference = np.zeros(3, dtype)
    return ops.reference('mpm_boundary_reactions')(
        grid_position, grid_mass, before, after, wall_velocity[:, :, None, :], np.asarray(reference, dtype),
        dtype.type(opt.timestep), particle_mass, material, node_index, weight, particle_valid, neighbor_valid,
        nmaterial)
