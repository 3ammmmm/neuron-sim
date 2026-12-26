"""Reference model of the cell-sorted SPH step: today's Cartesian step with boundary walls (``step_sph.reference``,
``_advance``) on padded neighbour lists, with one fixed summation order.

The contract is in ``static``. The model works on the slots of ``static.merge`` (fluid particles, then the boundary
samples as boundary particles) in cell order, vectorised over environments, particles and list slots:

1. ``build`` sorts the slots by cell (``static.keys`` / ``sort`` / ``starts``) and lists for each active fluid
   particle the other active slots closer than the list radius ``support + skin`` (``static.ranges``), in
   ascending sorted position. ``rebuild_mask`` keeps a list while no slot has moved more than half the skin and
   the active set, support and skin are unchanged (the rule of ``sph_step_state.rebuild_mask``, boundary
   particles included); a kept list keeps its order, so the order is the one of the last sort.
2. ``density_terms``: per fluid particle, its own Poly6 term, then one term per list slot (zero for a slot that
   is padding, a boundary particle or not closer than ``support``); boundary particles give the boundary
   increment, one term per list slot. ``fold`` adds terms left to right, from zero.
3. ``forces``: per list slot, the pressure and viscous force on the particle from that neighbour, a fluid pair as
   in ``sph_pair_pressure_force`` and ``sph_viscosity``, a boundary pair as in ``sph_boundary``, each term in the
   same arithmetic as those functions. The particle sums fold over its list slots.
4. ``evaluate``: densities, pressures, forces and the semi-implicit Euler step of ``sph_particle_step``. Boundary
   particles do not move.

Summation order (the contract the kernels follow):

- density and boundary increment: own term first (density only), then the list in ascending sorted position;
- each force sum: the list in ascending sorted position;
- reaction and torque of a wall: per particle over its list, then over the particles in ascending sorted position.

What differs from today's reference, and why the comparison is to a tolerance:

- Density: today adds a particle's terms in ascending order of value (``sph_fluid_step._poly6``). The terms are
  the same bits; sorting each row of ``density_terms`` ascending and folding it gives today's density bit for bit.
- Pressure and viscous forces: today adds them in pair-list order, which for one particle is ascending slot of the
  other end; here ascending sorted position. From the same densities each pair term is the same bits, so folding
  the pair terms in slot order gives today's forces bit for bit.
- Boundary increment and forces: today in ascending sample index, here in ascending sorted position; the same
  terms. Reaction and torque: today one sum over all pairs in pair order.
- Overflow: today keeps the first ``capacity`` pairs of an environment's list; here each particle keeps its first
  ``neighbors`` neighbours, so a truncated pair can act on one end only. Either way ``overflow`` says so.
- Boundary pairs: today an input list; here every active boundary particle closer than ``support`` acts once.
  The two agree when the list holds every (particle, sample) pair once, as ``build_sph`` writes it.
- A boundary pair whose total density is not positive and finite: today raises; here it gives no force.

A valid fluid particle with a non-finite position is inactive and keeps its position and velocity, as in today's
``run``. Arithmetic is in the dtype of the positions.
"""

from typing import NamedTuple

import numpy as np

from neuron_sim.sph.core.sph_particle_step import sph_particle_step
from neuron_sim.sph.core.sph_pressure.reference import sph_pressure
from neuron_sim.sph.core.sph_sorted_step import static

_CHUNK = 4096                          # target particles per chunk of the list search
_POLY6 = 315 / (64 * np.pi)
_LAPLACIAN = 45 / np.pi


class Cache(NamedTuple):
    """The sort and the lists of the last build, per environment, in cell order."""

    order: np.ndarray       # (E, S) int32: the slot at each sorted position
    key: np.ndarray         # (E, S) int32: sorted cell keys, ncell for inactive slots
    start: np.ndarray       # (E, nstart) int32: first sorted position of each cell, the active count last
    neighbor: np.ndarray    # (E, S, K) int32: sorted positions, ascending, NONE padding
    count: np.ndarray       # (E, S) int32: untruncated list lengths
    pos: np.ndarray         # (E, S, 3): positions at the build
    active: np.ndarray      # (E, S) bool: active slots at the build
    support: np.ndarray     # (E,)
    skin: np.ndarray        # (E,)


def _take(values, index):
    """``values`` ``(E, S, ...)`` at sorted positions ``index`` ``(E, ...)`` along the slot axis."""
    values = np.asarray(values)
    index = np.asarray(index, np.int64)
    tail = values.shape[2:]
    flat = index.reshape(len(index), -1, *(1,) * len(tail))
    return np.take_along_axis(values, flat, axis=1).reshape(*index.shape, *tail)


def _untake(values, order):
    """Values in cell order back to slot order."""
    values = np.asarray(values)
    result = np.empty_like(values)
    index = np.asarray(order, np.int64).reshape(*order.shape, *(1,) * (values.ndim - 2))
    np.put_along_axis(result, index, values, axis=1)
    return result


def _per_env(value, nenv, dtype):
    array = np.broadcast_to(np.asarray(value, dtype), (nenv,)).copy()
    if not np.isfinite(array).all():
        raise ValueError('support and skin must be finite')
    return array


def active(slots):
    """``(E, S)`` bool: valid slots with a finite position and a finite mass, positive for a fluid particle."""
    pos, mass = np.asarray(slots['pos']), np.asarray(slots['mass'])
    with np.errstate(invalid='ignore'):
        mass_ok = np.isfinite(mass) & ((mass > 0) | slots['boundary'])
    return np.asarray(slots['valid'], bool) & np.isfinite(pos).all(axis=-1) & mass_ok


def _lists(pos, act, target, runs, radius, width):
    """Padded lists of the ``target`` particles: the active slots of their runs closer than ``radius``."""
    nenv, count = act.shape
    span = runs.shape[2]
    neighbor = np.full((nenv * count, width), static.NONE, np.int32)
    found_all = np.zeros(nenv * count, np.int32)
    first = runs[..., 0].reshape(nenv * count, span)
    length = np.where(target.reshape(-1, 1), runs[..., 1].reshape(nenv * count, span) - first, 0)
    limit = radius * radius
    flat_pos = pos.reshape(nenv * count, 3)
    flat_act = act.reshape(nenv * count)
    for low in range(0, nenv * count, _CHUNK):
        high = min(low + _CHUNK, nenv * count)
        sizes = length[low:high].ravel()
        total = int(sizes.sum())
        if not total:
            continue
        run = np.repeat(np.arange(sizes.size), sizes)
        offset = np.arange(total) - np.repeat(np.cumsum(sizes) - sizes, sizes)
        target_index = low + run // span
        env = target_index // count
        other = first[low:high].ravel()[run] + offset
        delta = flat_pos[target_index] - flat_pos[env * count + other]
        squared = np.sum(delta * delta, axis=-1)
        keep = (other != target_index - env * count) & flat_act[env * count + other] & (squared < limit[env])
        target_index, other = target_index[keep], other[keep]
        found = np.bincount(target_index - low, minlength=high - low)
        place = np.arange(target_index.size) - np.repeat(np.cumsum(found) - found, found)
        found_all[low:high] = found
        fits = place < width
        neighbor[target_index[fits], place[fits]] = other[fits]
    return neighbor.reshape(nenv, count, width), found_all.reshape(nenv, count)


def build(slots, act, support, skin, dims):
    """Sort the slots by cell and list the neighbours of every active fluid particle: a ``Cache``.

    ``slots`` is ``static.merge``'s dict, ``act`` its ``active`` mask, ``support`` and ``skin`` scalars or
    ``(E,)``. Raises ValueError when the list radius is above ``static.list_radius_limit(dims)``, the widest
    the cells hold with float32 rounding of the cell coordinates.
    """
    pos = np.asarray(slots['pos'])
    nenv = len(pos)
    support, skin = (_per_env(value, nenv, pos.dtype) for value in (support, skin))
    radius = support + skin
    if (radius > static.list_radius_limit(dims)).any() or (support <= 0).any() or (skin < 0).any():
        raise ValueError(f'support + skin {radius.tolist()} must be positive and fit the cell {dims.cell_size}')
    order, key = static.sort(static.keys(pos, act, dims))
    start = static.starts(key, dims)
    cell_pos = _take(pos, order)
    cell_active = _take(act, order)
    target = cell_active & ~_take(slots['boundary'], order)
    runs = static.ranges(static.cells(cell_pos, dims), start, dims)
    neighbor, count = _lists(cell_pos, cell_active, target, runs, radius, dims.neighbors)
    return Cache(order, key.astype(np.int32), start, neighbor, count, cell_pos, cell_active, support, skin)


def rebuild_mask(cache, slots, act, support, skin):
    """``(E,)`` bool: environments whose lists must be built again before this step.

    A list stays valid while the active set, support and skin are those of the build and no active slot, fluid or
    boundary, has moved more than half the skin since the build.
    """
    pos = np.asarray(slots['pos'])
    nenv = len(pos)
    support, skin = (_per_env(value, nenv, pos.dtype) for value in (support, skin))
    cell_active = _take(act, cache.order)
    changed = (cell_active != cache.active).any(axis=1) | (support != cache.support) | (skin != cache.skin)
    with np.errstate(invalid='ignore'):
        delta = np.where(cell_active[..., None], _take(pos, cache.order) - cache.pos, 0)
    distance = np.max(np.linalg.norm(delta, axis=-1), axis=1, initial=0)
    return changed | (2 * distance > skin)


def fold(terms, axis=-1):
    """Sum ``terms`` along ``axis`` left to right, from zero: the summation order of the contract."""
    terms = np.moveaxis(np.asarray(terms), axis, -1)
    total = np.zeros(terms.shape[:-1], terms.dtype)
    for slot in range(terms.shape[-1]):
        total = total + terms[..., slot]
    return total


def _pairs(state, neighbor, support):
    """Per list slot: gathered neighbour index, mask and the shared geometry, ``h`` shaped ``(E, 1, 1)``."""
    pos = np.asarray(state['pos'])
    present = neighbor >= 0
    other = np.where(present, neighbor, 0)
    target = state['active'] & ~state['boundary']
    listed = present & target[..., None] & _take(state['active'], other)
    radius = np.asarray(support, pos.dtype).reshape(-1, 1, 1)
    radius2 = radius * radius
    with np.errstate(invalid='ignore', over='ignore'):         # rows and slots that list nothing hold any value
        delta = pos[:, :, None, :] - _take(pos, other)
        squared = np.sum(delta * delta, axis=-1)
        inside = listed & (squared < radius2)
    is_boundary = _take(state['boundary'], other)
    return other, target, inside & ~is_boundary, inside & is_boundary, delta, squared, radius, radius2


def density_terms(state, neighbor, support):
    """``(fluid, boundary)`` density terms of every particle in cell order.

    ``state`` holds ``pos``, ``mass``, ``active`` and ``boundary`` in cell order, ``neighbor`` the lists,
    ``support`` a scalar or ``(E,)``. ``fluid`` ``(E, S, 1 + K)`` is the particle's own term, then one term per list
    slot; ``boundary`` ``(E, S, K)`` the boundary increment per list slot. Zero where nothing contributes.
    """
    pos, mass = np.asarray(state['pos']), np.asarray(state['mass'])
    other, target, fluid, boundary, _, squared, radius, radius2 = _pairs(state, neighbor, support)
    scale = pos.dtype.type(_POLY6) / (radius2 * radius)
    with np.errstate(invalid='ignore', over='ignore', under='ignore'):
        base = 1 - squared / radius2
        weight = scale * (base * base * base)
    neighbor_mass = _take(mass, other)
    own = np.where(target, scale[..., 0] * mass, 0)
    fluid_terms = np.where(fluid, weight * neighbor_mass, 0)
    boundary_terms = np.where(boundary, neighbor_mass * weight, 0)
    return np.concatenate([own[..., None], fluid_terms], axis=-1).astype(pos.dtype), boundary_terms.astype(pos.dtype)


def forces(state, neighbor, support, viscosity, density, pressure, boundary_density, boundary_pressure):
    """Pair forces per list slot and their sums, in cell order.

    ``state`` holds ``pos``, ``vel``, ``mass``, ``active``, ``boundary``, ``wall`` and the wall fields
    ``wall_center``, ``wall_vel``, ``wall_omega`` ``(E, W, 3)``. ``density`` / ``pressure`` are the fluid density
    and its pressure, ``boundary_density`` / ``boundary_pressure`` the total density and its pressure.

    Returns a dict: ``pressure_pair`` / ``viscous_pair`` ``(E, S, K, 3)`` and ``viscosity_weight`` ``(E, S, K)``,
    the force on the particle from each list slot (a fluid or a boundary neighbour); ``pressure_force``,
    ``viscous_force``, ``boundary_pressure_force``, ``boundary_viscous_force`` ``(E, S, 3)``; ``degree`` ``(E, S)``
    int32, the fluid neighbours closer than ``support``; ``reaction`` and ``torque`` ``(E, W, 3)``.
    """
    pos, vel, mass = (np.asarray(state[name]) for name in ('pos', 'vel', 'mass'))
    dtype = pos.dtype
    other, target, fluid, boundary, delta, squared, radius, radius2 = _pairs(state, neighbor, support)
    mu = np.asarray(viscosity, dtype)
    scale = dtype.type(_POLY6) / (radius2 * radius)
    with np.errstate(invalid='ignore', over='ignore'):
        base = 1 - squared / radius2
    mass_i, mass_j = mass[..., None], _take(mass, other)
    vel_i, vel_j = vel[:, :, None, :], _take(vel, other)
    rho_i, rho_j = density[..., None], _take(density, other)
    press_i, press_j = pressure[..., None], _take(pressure, other)
    with np.errstate(divide='ignore', invalid='ignore', over='ignore', under='ignore'):
        distance = np.sqrt(squared)
        # Fluid pressure pairs: sph_pair_pressure_force on the pair (i, j).
        gradient = ((-6 * scale / radius2) * (base * base))[..., None] * delta
        good = fluid & (gradient != 0).any(axis=-1)
        good &= (rho_i > 0) & np.isfinite(rho_i) & (rho_j > 0) & np.isfinite(rho_j)
        square_i, square_j = np.broadcast_to(np.square(rho_i), squared.shape), np.square(rho_j)
        good &= (square_i > 0) & np.isfinite(square_i) & (square_j > 0) & np.isfinite(square_j)
        term_i = np.divide(press_i, square_i, out=np.zeros_like(squared), where=good)
        term_j = np.divide(press_j, square_j, out=np.zeros_like(squared), where=good)
        strength = -mass_i * mass_j * (term_i + term_j)
        fluid_pressure = np.where(good[..., None], strength[..., None] * gradient, 0)

        # Fluid viscous pairs: sph_viscosity.
        usable = state['active'] & ~state['boundary'] & (mass > 0) & np.isfinite(mass)
        usable &= (density > 0) & np.isfinite(density) & np.isfinite(pos).all(-1) & np.isfinite(vel).all(-1)
        viscous_ok = fluid & usable[..., None] & _take(usable, other) & (distance < radius)
        fluid_weight = np.where(viscous_ok, (dtype.type(_LAPLACIAN) / radius ** 6) * (radius - distance), 0)
        volumes = (mass_i / rho_i) * (mass_j / rho_j)
        drag = mu * volumes * fluid_weight
        fluid_viscous = np.where(viscous_ok[..., None], drag[..., None] * (vel_j - vel_i), 0)

        # Boundary pairs: sph_boundary with the total density and its pressure.
        rho_b, press_b = boundary_density[..., None], boundary_pressure[..., None]
        bound_ok = boundary & (rho_b > 0) & np.isfinite(rho_b)
        wall_j = np.clip(_take(state['wall'], other), 0, None)
        centers, wall_vel, wall_omega = (np.asarray(state[name], dtype) for name in
                                         ('wall_center', 'wall_vel', 'wall_omega'))
        if centers.shape[1]:
            arm = _take(pos, other) - _take(centers, wall_j)
            point_vel = _take(wall_vel, wall_j) + np.cross(_take(wall_omega, wall_j), arm)
        else:
            arm = point_vel = np.zeros_like(delta)
        bound_gradient = (-6 * scale / radius2 * base * base)[..., None] * delta
        bound_strength = -mass_i * mass_j * (2 * press_b / (rho_b * rho_b))
        normal = np.where(bound_ok[..., None], bound_strength[..., None] * bound_gradient, 0)
        laplacian = dtype.type(_LAPLACIAN) / radius ** 6 * (radius - distance)
        bound_drag = mu * ((mass_i / rho_b) * (mass_j / rho_b)) * laplacian
        bound_viscous = np.where(bound_ok[..., None], bound_drag[..., None] * (point_vel - vel_i), 0)
        opposite = np.where(bound_ok[..., None], -(normal + bound_viscous), 0)
        twist = np.where(bound_ok[..., None], np.cross(arm, opposite), 0)

    walls = centers.shape[1]
    reaction = np.zeros((len(pos), walls, 3), dtype)
    torque = np.zeros_like(reaction)
    wall_of = np.where(bound_ok, wall_j, -1)
    for wall in range(walls):
        mine = (wall_of == wall)[..., None]
        reaction[:, wall] = fold(fold(np.where(mine, opposite, 0), axis=-2), axis=1)
        torque[:, wall] = fold(fold(np.where(mine, twist, 0), axis=-2), axis=1)
    return dict(pressure_pair=(fluid_pressure + normal).astype(dtype),
                viscous_pair=(fluid_viscous + bound_viscous).astype(dtype),
                viscosity_weight=np.where(fluid, fluid_weight, np.where(bound_ok, laplacian, 0)).astype(dtype),
                pressure_force=fold(fluid_pressure, axis=-2).astype(dtype),
                viscous_force=fold(fluid_viscous, axis=-2).astype(dtype),
                boundary_pressure_force=fold(normal, axis=-2).astype(dtype),
                boundary_viscous_force=fold(bound_viscous, axis=-2).astype(dtype),
                degree=fluid.sum(axis=-1).astype(np.int32), reaction=reaction, torque=torque)


def evaluate(state, neighbor, support, viscosity, dt, nboundary, density=None):
    """One step of the slots in cell order on the lists ``neighbor``: a dict of entry diagnostics and exit state.

    ``state`` holds, in cell order, ``pos``, ``vel``, ``mass``, ``valid``, ``active``, ``boundary``, ``wall``,
    ``rest`` and ``stiffness`` (the material parameters, 0 for boundary particles), ``external_force``, and the
    wall fields ``(E, W, 3)``. ``dt`` is a scalar or ``(E,)``. ``nboundary`` 0 leaves the boundary outputs zero,
    as today's step does without samples. ``density`` replaces the folded fluid density (for stage tests).
    """
    pos, vel, mass = (np.asarray(state[name]) for name in ('pos', 'vel', 'mass'))
    target = state['active'] & ~state['boundary']
    fluid_terms, boundary_terms = density_terms(state, neighbor, support)
    density = fold(fluid_terms) if density is None else np.asarray(density, pos.dtype)
    pressure = sph_pressure(density, state['rest'], state['stiffness'], target, eos='linear')
    if nboundary:
        increment = fold(boundary_terms)
        total_density = np.where(target, density, 0) + increment
        total_pressure = sph_pressure(total_density, state['rest'], state['stiffness'], target, eos='linear')
    else:
        increment, total_density, total_pressure = (np.zeros_like(density) for _ in range(3))
    result = forces(state, neighbor, support, viscosity, density, pressure, total_density, total_pressure)
    force = result['pressure_force'] + result['viscous_force']
    applied = np.asarray(state['external_force'], pos.dtype)
    if nboundary:
        applied = applied + result['boundary_pressure_force'] + result['boundary_viscous_force']
    else:
        result['boundary_pressure_force'] = np.zeros_like(pos)
        result['boundary_viscous_force'] = np.zeros_like(pos)
    total = force + np.where(target[..., None], applied, 0)
    valid = np.asarray(state['valid'], bool)
    moving = valid & ~state['boundary'] & np.isfinite(pos).all(axis=-1)
    new_pos, new_vel, _ = sph_particle_step(pos, vel, mass, total, 0, dt, moving)
    with np.errstate(invalid='ignore'):
        bad_mass = valid & ~state['boundary'] & ~(np.isfinite(mass) & (mass > 0))
    result.update(density=density, pressure=pressure, density_increment=increment, boundary_density=total_density,
                  boundary_pressure=total_pressure, force=force, total_force=total, pos=new_pos, vel=new_vel,
                  bad_mass=bad_mass)
    return result


_SLOT_OUTPUTS = ('density', 'pressure', 'degree', 'pressure_force', 'viscous_force', 'force', 'total_force',
                 'density_increment', 'boundary_density', 'boundary_pressure', 'boundary_pressure_force',
                 'boundary_viscous_force', 'pos', 'vel', 'bad_mass')
_PAIR_OUTPUTS = ('pressure_pair', 'viscous_pair', 'viscosity_weight')


def run(dims, state, support, skin=0, viscosity=0, cache=None):
    """One step of today's Cartesian SPH state on the cell-sorted path.

    ``state`` has today's step-state fields (attributes or keys): ``pos``, ``vel``, ``mass``, ``valid``,
    ``material_params`` ``(E, n, nparam)``, ``external_force``, ``dt``, and with ``dims.nboundary`` the samples
    ``boundary_pos``, ``boundary_mass``, ``boundary_valid``, ``wall_id`` and walls ``wall_center``, ``wall_vel``,
    ``wall_omega``. ``support`` and ``skin`` are scalars or ``(E,)``, ``viscosity`` a scalar. ``cache`` is the
    ``Cache`` of the previous call, or None to build one.

    Returns a dict: today's diagnostics and exit ``pos`` / ``vel`` of the fluid slots, in slot order
    (``_SLOT_OUTPUTS``); ``reaction`` and ``torque`` ``(E, W, 3)``; ``overflow`` and ``rebuild`` ``(E,)``;
    ``cache``; ``state``, the entry slots in cell order as ``evaluate`` takes them; and with ``dims.pair_outputs``
    the pair forces ``(E, nslot, K, ...)`` in cell order.
    """
    def get(name):
        return state[name] if isinstance(state, dict) else getattr(state, name)

    pos = np.asarray(get('pos'))
    nenv, count = pos.shape[:2]
    if count != dims.nparticle:
        raise ValueError(f'expected {dims.nparticle} fluid slots, got {count}')
    samples = (() if not dims.nboundary else
               tuple(get(name) for name in ('boundary_pos', 'boundary_mass', 'boundary_valid', 'wall_id')))
    slots = static.merge(pos, get('vel'), get('mass'), get('valid'), *samples)
    if slots['pos'].shape[1] != dims.nslot:
        raise ValueError(f'expected {dims.nboundary} boundary samples, got {slots["pos"].shape[1] - count}')
    act = active(slots)
    if cache is None:
        rebuild = np.ones(nenv, bool)
    else:
        rebuild = rebuild_mask(cache, slots, act, support, skin)
    if rebuild.any():
        fresh = build(slots, act, support, skin, dims)
        cache = fresh if cache is None else Cache(*(
            np.where(rebuild.reshape(-1, *(1,) * (np.ndim(new) - 1)), new, old) for new, old in zip(fresh, cache,
                                                                                                strict=True)))
    order = cache.order
    params = np.asarray(get('material_params'), pos.dtype)
    extra = np.zeros((nenv, dims.nboundary), pos.dtype)
    walls = dims.nwall if dims.nboundary else 0
    wall_fields = {name: (np.asarray(get(name), pos.dtype) if walls else np.zeros((nenv, 0, 3), pos.dtype))
                   for name in ('wall_center', 'wall_vel', 'wall_omega')}
    cell = {name: _take(value, order) for name, value in slots.items()}
    cell.update(active=_take(act, order),
                rest=_take(np.concatenate([params[..., 0], extra], axis=1), order),
                stiffness=_take(np.concatenate([params[..., 1], extra], axis=1), order),
                external_force=_take(np.concatenate([np.broadcast_to(np.asarray(get('external_force'), pos.dtype),
                                                                     pos.shape),
                                                     np.zeros((nenv, dims.nboundary, 3), pos.dtype)], axis=1), order),
                **wall_fields)
    dt = np.broadcast_to(np.asarray(get('dt'), pos.dtype), (nenv,))
    support_env = _per_env(support, nenv, pos.dtype)
    out = evaluate(cell, cache.neighbor, support_env, viscosity, dt, dims.nboundary)
    result = {name: _untake(out[name], order)[:, :count] for name in _SLOT_OUTPUTS}
    result.update(reaction=out['reaction'], torque=out['torque'], overflow=(cache.count > dims.neighbors).any(axis=1),
                  rebuild=rebuild, cache=cache, state=cell)
    if dims.pair_outputs:
        result.update({name: out[name] for name in _PAIR_OUTPUTS})
    return result
