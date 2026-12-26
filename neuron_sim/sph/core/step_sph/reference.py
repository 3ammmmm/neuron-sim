"""Cartesian SPH extension: entry diagnostics, buffered candidates and one state commit.

The ``Options`` variants selected on the extension (``variants``) replace parts of the advance
(``_variant_advance``): ``support='particle'`` takes density, pressure and the fluid pressure force
from ``sph_dual_support`` (per-particle smoothing lengths); ``viscosity_model`` replaces the explicit
viscosity by ``sph_variable_viscosity`` or, after the explicit kick, by the ``sph_implicit_viscosity``
solve; ``wall='ghost'`` replaces ``sph_boundary`` by ``sph_ghost_wall``; ``pressure='hydrostatic'``
replaces the pressure force by the ``sph_hydrostatic_balance`` acceleration (gravity included), and
``pressure='dual'`` replaces it by the ``sph_dual_pressure`` projections after the kick;
``advection='transport'`` moves particles with the ``sph_transport_velocity`` transport velocity;
``pressure='rotating'`` replaces the pressure force by the ``sph_rotating_equilibrium`` acceleration
in the frame of the ``frame_*`` state and advances that frame; ``density='shepard'`` and
``density='diffusive'`` correct the summation density with ``sph_density_reinit`` or
``sph_density_diffusion`` before the pressure, and the pressure and viscous forces are then
evaluated from the corrected density (``_fluid_forces``, the pair stages of ``sph_fluid_step``).
``advance`` replaces the whole advance: ``'rotating'`` is ``sph_rotating_domain`` in the moving
frame of the ``frame_*`` state, ``'periodic'`` is ``sph_periodic_step`` (``sph_periodic_multires``
with ``support='particle'``) in the box of the Config, ``'batch'`` takes the internal forces from
``sph_batch_state`` (pairs of the skin cache) and applies them, the walls and the external force
as ``_advance`` does.
Without variants the advance is ``_advance`` alone.

A valid particle with a non-finite position is left out of the step, as the device search leaves it
out (``_park_stray``): it is in no pair, adds no density, takes no wall force and keeps its position
and velocity; the other particles and environments step on.
"""

import numpy as np

from neuron_sim.sph.core.step_sph import host as step_sph
from neuron_sim.sph.core import sph_step_state as step
from neuron_sim.sph.boundary.sph_boundary.reference import sph_boundary
from neuron_sim.sph.boundary.sph_ghost_wall.reference import sph_ghost_wall
from neuron_sim.sph.boundary.sph_periodic_multires.reference import sph_periodic_multires
from neuron_sim.sph.boundary.sph_periodic_step.reference import sph_periodic_step
from neuron_sim.sph.boundary.sph_rotating_domain.reference import sph_rotating_domain
from neuron_sim.sph.boundary.sph_rotating_equilibrium.reference import sph_rotating_equilibrium
from neuron_sim.sph.core.sph_batch_state.reference import BINDING as BATCH_BINDING, BatchLayout
from neuron_sim.sph.core.sph_density_reinit.reference import sph_density_reinit
from neuron_sim.sph.core.sph_dual_pressure.reference import sph_dual_pressure
from neuron_sim.sph.core.sph_dual_support.reference import sph_dual_support
from neuron_sim.sph.core.sph_fluid_step.reference import _poly6, sph_fluid_step
from neuron_sim.sph.core.sph_hydrostatic_balance.reference import sph_hydrostatic_balance
from neuron_sim.sph.core.sph_implicit_viscosity.reference import sph_implicit_viscosity
from neuron_sim.sph.core.sph_neighbor_cache.reference import NeighborCache, sph_neighbor_cache
from neuron_sim.sph.core.sph_pair_force_gather import sph_pair_force_gather
from neuron_sim.sph.core.sph_pair_pressure_force.reference import sph_pair_pressure_force
from neuron_sim.sph.core.sph_particle_step import sph_particle_step
from neuron_sim.sph.core.sph_pressure.reference import sph_pressure
from neuron_sim.sph.core.sph_transport_velocity.reference import sph_transport_velocity
from neuron_sim.sph.core.sph_variable_viscosity.reference import sph_variable_viscosity
from neuron_sim.sph.core.sph_viscosity.reference import sph_viscosity
from neuron_sim.sph.transport.sph_density_diffusion.reference import sph_density_diffusion

BINDING = step_sph.BINDING
_FRAME = ('frame_pos', 'frame_quat', 'frame_vel', 'frame_acc', 'frame_omega', 'frame_alpha')


def _park_stray(config, entry):
    """Valid particles with a non-finite position, and the entry the advance works on.

    The device search leaves such a particle out: it is in no pair and adds no density, and the
    other particles and environments step on. Here it waits at the grid origin with zero mass, so
    every stage leaves it out the same way; ``run`` then carries its state unchanged. Without such
    a particle the entry is returned as given.
    """
    stray = entry.valid & ~np.isfinite(entry.pos).all(axis=-1)
    if not stray.any():
        return stray, entry
    origin = np.asarray(config.origin, entry.pos.dtype)
    return stray, entry.replace(pos=np.where(stray[..., None], origin, entry.pos),
                                mass=np.where(stray, entry.mass.dtype.type(0), entry.mass))


def _candidates(entry):
    ids = np.where(entry.generation == entry.cache_generation, entry.cache_particle_id, -1)
    previous = NeighborCache(entry.cache_pos, ids, entry.cache_valid, entry.cache_smoothing_length,
                             entry.cache_skin, entry.cache_pair)
    result = sph_neighbor_cache(entry.pos, entry.mass, entry.valid, entry.particle_id,
                                entry.support, entry.skin, previous)
    rebuilt = result['rebuild'][:, None]
    return dict(cache_pos=result['cache'].pos, cache_valid=result['cache'].valid,
                cache_particle_id=np.where(rebuilt, entry.particle_id, entry.cache_particle_id),
                cache_generation=np.where(rebuilt, entry.generation, entry.cache_generation),
                cache_smoothing_length=entry.support, cache_skin=entry.skin, cache_pair=result['pair'],
                cache_pair_valid=result['pair_valid'], rebuild=result['rebuild'])


def _advance(config, entry, rows, radius):
    pos, vel, mass, valid = (getattr(entry, name)[rows] for name in ('pos', 'vel', 'mass', 'valid'))
    params = entry.material_params[rows]
    rest, stiffness = params[..., 0], params[..., 1]
    external, dt = entry.external_force[rows], entry.dt[rows]
    fields = sph_fluid_step(pos, vel, mass, valid, config.origin, config.cell_size, radius, config.capacity,
                            rest, stiffness, config.viscosity, external, dt, eos='linear')
    if config.nboundary:
        active = valid & ~fields['bad_mass']
        boundary = sph_boundary(pos, vel, mass, fields['density'], active, entry.boundary_pos[rows],
                                entry.boundary_mass[rows], entry.boundary_valid[rows], entry.wall_id[rows],
                                entry.wall_center[rows], entry.wall_vel[rows], entry.wall_omega[rows],
                                entry.boundary_pair[rows], entry.boundary_pair_valid[rows], radius,
                                rest, stiffness, config.viscosity)
        fields.update(zip(step.BOUNDARY_OUTPUTS, boundary, strict=True))
        applied = external + fields['boundary_pressure_force'] + fields['boundary_viscous_force']
        total = fields['force'] + np.where(active[..., None], applied, 0)
        fields['total_force'] = total
        fields['pos'], fields['vel'], _ = sph_particle_step(pos, vel, mass, total, 0, dt, valid)
    return fields


def _rest_per_environment(rest, active):
    """The one rest density of each environment's active particles.

    An environment with no active particle gets 1. No particle reads it, and the balance step
    needs a positive value for every environment.
    """
    first = np.argmax(active, axis=1)
    value = rest[np.arange(len(rest)), first]
    if np.any(active & (rest != value[:, None])):
        raise ValueError('sph pressure="hydrostatic" needs one rest density per environment')
    return np.where(active.any(axis=1), value, np.ones_like(value))


def _pair_volumes(pair, pair_valid, volume):
    ends = np.where(pair_valid[..., None], pair, 0)
    return (np.take_along_axis(volume, ends[..., 0], axis=1) * np.take_along_axis(volume, ends[..., 1], axis=1)
            * pair_valid)


def _fluid_forces(pos, vel, mass, active, radius, viscosity, density, pressure, pair, pair_valid):
    """The pair stages of ``sph_fluid_step`` on its pairs for a given density and pressure."""
    env, slot = np.nonzero(pair_valid)
    endpoints = pair[env, slot]
    _, gradient = _poly6(pos, mass, active, np.asarray(radius, pos.dtype), env, endpoints)
    index = (env[:, None], endpoints)
    pressure_pair = np.zeros((*pair.shape, 3), dtype=pos.dtype)
    pressure_pair[env, slot] = sph_pair_pressure_force(
        mass[index], density[index], pressure[index], gradient, active[index], pair_valid[env, slot])
    pressure_force, degree = sph_pair_force_gather(pair, pressure_pair[:, :, 0], pair_valid, pos.shape[1])
    weight, viscous_pair, viscous_force = sph_viscosity(pos, vel, mass, density, radius, viscosity, active, pair,
                                                        pair_valid)
    return dict(density=density, pressure=pressure, degree=degree, pressure_pair=pressure_pair,
                pressure_force=pressure_force, viscosity_weight=weight, viscous_pair=viscous_pair,
                viscous_force=viscous_force)


def _pair_mask(pair, pair_valid, nparticle):
    """Directed ``(E,N,N)`` flags of the enabled pairs, the diagonal included."""
    mask = np.broadcast_to(np.eye(nparticle, dtype=bool), (len(pair), nparticle, nparticle)).copy()
    env, slot = np.nonzero(pair_valid)
    ends = pair[env, slot]
    mask[env, ends[:, 0], ends[:, 1]] = True
    mask[env, ends[:, 1], ends[:, 0]] = True
    return mask


def _corrected_density(fields, pos, vel, mass, active, rest, stiffness, radius, dt, variants):
    """Density and pressure after the ``density`` variant, on the pairs of the fluid step."""
    pair, pair_valid = fields['pair'], fields['pair_valid']
    if variants['density'] == 'shepard':
        weight = sph_dual_support(pos, vel, mass, radius, rest, stiffness, 0, 0, active, eos='linear')['weight']
        weight = np.where(_pair_mask(pair, pair_valid, pos.shape[1]), weight, 0)
        corrected = sph_density_reinit(mass, fields['density'], weight, active, np.zeros_like(active), True, rest,
                                       stiffness, min_neighbors=variants['shepard_neighbors'], eos='linear')
        return corrected['density'], corrected['pressure']
    density = sph_density_diffusion(pos, mass, fields['density'], radius, variants['density_diffusivity'], dt, active,
                                    pair, pair_valid)['density']
    return density, sph_pressure(density, rest, stiffness, active, eos='linear')


def _variant_advance(config, entry, rows, radius, variants, boundary_normal, frame=None):
    """``_advance`` with the selected variants; diagnostics refer to the entry, forces to what was applied.

    ``force`` and ``total_force`` are the explicit forces of the kick. ``viscous_pair`` and
    ``viscous_force`` are the viscous forces applied (implicit: the solved impulses over ``dt``);
    ``pressure_pair`` and ``pressure_force`` are zero under the dual projections and the residual
    force under the hydrostatic balance, whose pair forces fill ``pair_force``.
    ``frame`` holds the ``frame_*`` state of the rows; under ``pressure='rotating'`` the result also
    holds the advanced ``frame_pos`` and ``frame_quat``.
    """
    pos, vel, mass, valid = (getattr(entry, name)[rows] for name in ('pos', 'vel', 'mass', 'valid'))
    params = entry.material_params[rows]
    rest, stiffness = params[..., 0], params[..., 1]
    external, dt = entry.external_force[rows], entry.dt[rows]
    fields = sph_fluid_step(pos, vel, mass, valid, config.origin, config.cell_size, radius, config.capacity,
                            rest, stiffness, config.viscosity, external, dt, eos='linear')
    active = valid & ~fields['bad_mass']
    pair, pair_valid = fields['pair'], fields['pair_valid']
    fixed = np.zeros_like(valid)
    if variants.get('density', 'summation') != 'summation':
        corrected = _corrected_density(fields, pos, vel, mass, active, rest, stiffness, radius, dt, variants)
        fields.update(_fluid_forces(pos, vel, mass, active, radius, config.viscosity, *corrected, pair, pair_valid))
    if variants.get('support') == 'particle':
        dual = sph_dual_support(pos, vel, mass, entry.smoothing_length[rows], rest, stiffness, external, dt, valid,
                                eos='linear')
        fields.update(density=dual['density'], pressure=dual['pressure'], pressure_force=dual['force'],
                      pair_force=dual['pair_force'])
        weight, viscous_pair, viscous_force = sph_viscosity(
            pos, vel, mass, fields['density'], radius, config.viscosity, active, pair, pair_valid)
        fields.update(viscosity_weight=weight, viscous_pair=viscous_pair, viscous_force=viscous_force)
    viscosity = variants.get('viscosity_model', 'explicit')
    if viscosity == 'variable':
        lower, upper = variants['viscosity_bounds']
        varied = sph_variable_viscosity(pos, vel, mass, fields['density'], radius, config.viscosity,
                                        variants['shear_slope'], lower, upper, dt, valid, pair, pair_valid)
        fields.update(viscous_pair=varied['pair_force'], viscous_force=varied['force'])
    if config.nboundary:
        boundary = (entry.boundary_pos[rows], entry.boundary_mass[rows], entry.boundary_valid[rows],
                    entry.wall_id[rows], entry.wall_center[rows], entry.wall_vel[rows], entry.wall_omega[rows],
                    entry.boundary_pair[rows], entry.boundary_pair_valid[rows])
        if variants.get('wall') == 'ghost':
            normal = np.zeros_like(boundary[0]) if boundary_normal is None else boundary_normal
            ghost = sph_ghost_wall(pos, vel, mass, fields['density'], fields['pressure'], active, boundary[0], normal,
                                   *boundary[1:], radius, config.viscosity, variants['gravity'],
                                   slip=variants['slip'])
            fields.update(density_increment=np.zeros_like(mass),
                          boundary_density=np.where(active, fields['density'], 0),
                          boundary_pressure=np.where(active, fields['pressure'], 0),
                          boundary_pressure_force=ghost[3], boundary_viscous_force=ghost[4], reaction=ghost[5],
                          torque=ghost[6])
        else:
            walls = sph_boundary(pos, vel, mass, fields['density'], active, *boundary, radius, rest, stiffness,
                                 config.viscosity)
            fields.update(zip(step.BOUNDARY_OUTPUTS, walls, strict=True))
        external = external + fields['boundary_pressure_force'] + fields['boundary_viscous_force']
    pressure = variants.get('pressure', 'eos')
    force = np.zeros_like(pos)
    if pressure == 'eos':
        force += fields['pressure_force']
    else:
        fields.update(pressure_pair=np.zeros_like(fields['pressure_pair']),
                      pressure_force=np.zeros_like(fields['pressure_force']))
    if viscosity != 'implicit':
        force += fields['viscous_force']
    total = force + np.where(active[..., None], external, 0)
    acceleration = 0
    if pressure == 'hydrostatic':
        balance = sph_hydrostatic_balance(pos, vel, mass, valid, fields['density'], fields['pressure'],
                                          _rest_per_environment(rest, active), variants['gravity'],
                                          variants['free_surface'], radius, dt)
        acceleration = balance['acceleration']
        fields.update(pressure_force=balance['perturbation_force'], pair_force=balance['pair_force'])
    if pressure == 'rotating':
        balance = sph_rotating_equilibrium(pos, vel, mass, valid, fields['density'], fields['pressure'],
                                           _rest_per_environment(rest, active), variants['gravity'],
                                           variants['free_surface'], radius, dt, frame['frame_omega'],
                                           frame['frame_pos'], frame['frame_quat'], frame['frame_vel'])
        acceleration = balance['acceleration']
        fields.update(pressure_force=balance['perturbation_force'], pair_force=balance['pair_force'],
                      frame_pos=balance['frame_pos'], frame_quat=balance['frame_quat'])
    new_pos, new_vel, _ = sph_particle_step(pos, vel, mass, total, acceleration, dt, valid)
    if viscosity == 'implicit':
        volume = np.divide(mass, fields['density'], out=np.zeros_like(mass), where=active & (fields['density'] > 0))
        weight = config.viscosity * _pair_volumes(pair, pair_valid, volume) * fields['viscosity_weight']
        solved = sph_implicit_viscosity(new_vel, mass, active, pair, pair_valid, weight,
                                        np.full(mass.shape, -1, np.int32), 0, dt, variants['viscosity_iterations'])
        new_vel = solved['vel']
        span = dt[:, None, None]
        viscous_force = np.divide(solved['impulse'], span, out=np.zeros_like(pos), where=span > 0)
        viscous_pair = np.zeros_like(fields['viscous_pair'])
        np.divide(solved['pair_impulse'], span, out=viscous_pair[:, :, 0], where=span > 0)
        viscous_pair[:, :, 1] = -viscous_pair[:, :, 0]
        fields.update(viscous_force=viscous_force, viscous_pair=viscous_pair)
        new_pos, new_vel, _ = sph_particle_step(pos, new_vel, mass, np.zeros_like(pos), 0, dt, valid)
    if pressure == 'dual':
        env, slot = np.nonzero(pair_valid)
        grad_i = np.zeros((*pair_valid.shape, 3), pos.dtype)
        grad_i[env, slot] = _poly6(pos, mass, active, np.asarray(radius, pos.dtype), env, pair[env, slot])[1]
        divergence, density = variants['pressure_iterations']
        projected = sph_dual_pressure(pos, new_vel, mass, fields['density'], rest, active, fixed, pair, pair_valid,
                                      grad_i, dt, divergence, density)
        new_pos, new_vel = projected['pos'], projected['vel']
    if variants.get('advection') == 'transport':
        moved = sph_transport_velocity(pos, new_vel, mass, fields['density'], radius, variants['transport_epsilon'],
                                       dt, valid, fixed, pair, pair_valid)
        new_pos = moved['pos']
    fields.update(force=force, total_force=total, pos=new_pos, vel=new_vel)
    return fields


def _rotating_advance(entry, rows, radius, frame):
    """The advance of ``sph_rotating_domain`` in the moving frame; positions and velocities are local."""
    pos, vel, mass, valid = (getattr(entry, name)[rows] for name in ('pos', 'vel', 'mass', 'valid'))
    params = entry.material_params[rows]
    result = sph_rotating_domain(pos, vel, mass, valid, frame['frame_pos'], frame['frame_quat'], frame['frame_vel'],
                                 frame['frame_acc'], frame['frame_omega'], frame['frame_alpha'], radius,
                                 params[..., 0], params[..., 1], entry.external_force[rows], entry.dt[rows],
                                 eos='linear')
    fields = {name: result[name] for name in ('density', 'pressure', 'grad_i', 'pair_force', 'force', 'total_force',
                                              'pos', 'vel', 'bad_mass', 'frame_pos', 'frame_quat', 'frame_vel')}
    fields.update(degree=result['count'], frame_omega=result['omega'])
    return fields


def _periodic_advance(config, entry, rows, radius, variants):
    """The advance of ``sph_periodic_step`` (``sph_periodic_multires`` with per-particle support) in the box."""
    pos, vel, mass, valid = (getattr(entry, name)[rows] for name in ('pos', 'vel', 'mass', 'valid'))
    params = entry.material_params[rows]
    box = (config.origin, config.box_size, config.periodic)
    if variants.get('support') == 'particle':
        result = sph_periodic_multires(pos, vel, mass, valid, *box, entry.smoothing_length[rows], params[..., 0],
                                       params[..., 1], entry.external_force[rows], entry.dt[rows],
                                       entry.crossings[rows], eos='linear')
    else:
        result = sph_periodic_step(pos, vel, mass, valid, *box, radius, params[..., 0], params[..., 1],
                                   entry.external_force[rows], entry.dt[rows], eos='linear',
                                   crossings=entry.crossings[rows])
    fields = {name: result[name] for name in ('wrapped_pos', 'displacement', 'density', 'pressure', 'pair_force',
                                              'force', 'total_force', 'pos', 'vel', 'crossings', 'bad_mass')}
    fields.update({target: result[name] for name, target in step.PERIODIC_NAMES.items()})
    if 'grad_i' in result:
        fields['grad_i'] = result['grad_i']
    return fields


def _batch_advance(config, entry, rows, radius):
    """``_advance`` with the internal forces of ``sph_batch_state`` evaluated on the skin cache at the entry."""
    pos, vel, mass, valid = (getattr(entry, name)[rows] for name in ('pos', 'vel', 'mass', 'valid'))
    params = entry.material_params[rows]
    rest, stiffness = params[..., 0], params[..., 1]
    external, dt = entry.external_force[rows], entry.dt[rows]
    layout = BatchLayout(int(rows.sum()), config.nparticle, config.nparam, pos.dtype)
    batch = layout.empty().replace(**{name: getattr(entry, step.BATCH_NAMES.get(name, name))[rows]
                                      for name in BATCH_BINDING.writes})
    evaluated, _ = layout.step(batch, radius, entry.skin[rows], 0, viscosity=config.viscosity)
    fields = dict(density=evaluated.density, pressure=evaluated.pressure, force=evaluated.force)
    active = valid & np.isfinite(mass) & (mass > 0)
    applied = external
    if config.nboundary:
        boundary = sph_boundary(pos, vel, mass, fields['density'], active, entry.boundary_pos[rows],
                                entry.boundary_mass[rows], entry.boundary_valid[rows], entry.wall_id[rows],
                                entry.wall_center[rows], entry.wall_vel[rows], entry.wall_omega[rows],
                                entry.boundary_pair[rows], entry.boundary_pair_valid[rows], radius,
                                rest, stiffness, config.viscosity)
        fields.update(zip(step.BOUNDARY_OUTPUTS, boundary, strict=True))
        applied = external + fields['boundary_pressure_force'] + fields['boundary_viscous_force']
    fields['total_force'] = fields['force'] + np.where(active[..., None], applied, 0)
    fields['pos'], fields['vel'], fields['bad_mass'] = sph_particle_step(pos, vel, mass, fields['total_force'], 0, dt,
                                                                         valid)
    return fields


def run(model, data):
    config = step_sph._config(model)
    entry = step_sph._snapshot(data)
    state, outputs = {}, {}
    for spec in step_sph._SPECS:
        value = getattr(entry, spec.name)
        if spec.name in step.SCRATCH:
            outputs[spec.name] = np.full_like(value, spec.zero)
        elif spec.name in step.STATE and spec.name not in ('next_id', 'crossings', 'valid'):
            state[spec.name] = value.copy()
            state[spec.name][~entry.valid] = spec.zero
    entry = entry.replace(**state)
    stray, work = _park_stray(config, entry)
    outputs.update(_candidates(work), pos=np.empty_like(entry.pos), vel=np.empty_like(entry.vel))
    variants = step_sph._variants(model)
    advance = variants.get('advance', 'cartesian')
    normal = getattr(data, 'sph_boundary_normal', None)
    frame = {name: getattr(data, 'sph_' + name) for name in _FRAME if hasattr(data, 'sph_' + name)}
    moved = {}
    if advance == 'periodic':
        outputs['crossings'] = entry.crossings.copy()
    for radius in np.unique(entry.support):
        rows = entry.support == radius
        local = {name: value[rows] for name, value in frame.items()}
        if advance == 'rotating':
            fields = _rotating_advance(work, rows, radius, local)
        elif advance == 'periodic':
            fields = _periodic_advance(config, work, rows, radius, variants)
        elif advance == 'batch':
            fields = _batch_advance(config, work, rows, radius)
        elif variants:
            fields = _variant_advance(config, work, rows, radius, variants, None if normal is None else normal[rows],
                                      local)
        else:
            fields = _advance(config, work, rows, radius)
        for name in _FRAME:
            if name in fields:
                moved.setdefault(name, frame[name].copy())[rows] = fields.pop(name)
        for name, value in fields.items():
            outputs[step.FLUID_NAMES.get(name, name)][rows] = value
    if stray.any():
        # A particle with a non-finite position keeps its state; bad_mass still reports its mass alone.
        kept = dict(pos=entry.pos, vel=entry.vel)
        if advance == 'periodic':
            kept.update(crossings=entry.crossings, wrapped_pos=entry.pos)
        for name, value in kept.items():
            outputs[name][stray] = value[stray]
        outputs['bad_mass'] = np.where(stray, ~(np.isfinite(entry.mass) & (entry.mass > 0)), outputs['bad_mass'])
    result = step_sph._commit(data, entry.replace(**outputs))
    return result.replace(**{'sph_' + name: value for name, value in moved.items()}) if moved else result
