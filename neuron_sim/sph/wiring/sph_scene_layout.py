"""Tool glue of ``sph_scene_layout``: ``sim.tool('sph_scene_layout', points=..., particle_id=..., ...)``.

Packs decoded scene points with ``load_sph_scene`` (fluid prefix, boundary suffix) and writes them
into the SPH state of every environment through ``sim.solver('sph').write``:

- the fluid points fill the first particle slots: ``pos``, ``vel``, ``mass``, ``smoothing_length``,
  ``particle_id``, ``material_id``, ``valid``, and ``generation`` 0; the remaining slots become
  vacant (invalid, zero fields, id, material and generation -1); ``crossings`` is zero in every
  slot, so a periodic box count starts fresh for the new points;
- the wall points fill the first boundary samples: ``boundary_pos``, ``boundary_mass`` (the
  effective sample mass), ``boundary_valid`` and ``wall_id``; the remaining samples are disabled;
- ``next_id`` moves past the largest fluid id; the boundary links are cleared (regenerate them for
  the new points before the next step).

Temperatures, material parameters and wall motion keep their values. Returns ``(layout, data)``
of ``load_sph_scene``. More fluid points than particle slots, or more wall points than boundary
samples, raise ``ValueError``.

Declared per-particle term state is written in the same call (``wiring._carry``): ``terms`` maps a
field name to one value per input point, ``(P, ...)`` or ``(E, P, ...)`` in the order of
``points`` (the rows of wall points are ignored). ``concentration``, ``component_mass``, ``enthalpy``, ``principal`` and
``rotation`` must be given when declared; the ledgers ``cumulative_heat`` and
``cumulative_exchange`` start at zero, ``conformation`` at the identity and ``history_material``
at -1 unless given. Vacant slots hold zero (``history_material`` -1). A ``terms`` name that is not
a declared per-particle field raises ``ValueError``.
"""

import numpy as np

from neuron_sim.sph.core.sph_scene_layout import load_sph_scene
from neuron_sim.sph.wiring import _carry

__all__ = ['entry']

_FIELDS = ('pos', 'vel', 'mass', 'smoothing_length', 'particle_id', 'material_id', 'generation', 'valid', 'next_id',
           'crossings', 'boundary_pos', 'boundary_mass', 'boundary_valid', 'wall_id', 'boundary_pair',
           'boundary_pair_valid')


def _terms(solver, terms, layout, npoint, nenv):
    """The declared per-particle term fields for the fluid points of ``layout`` in the first slots, the rest vacant."""
    fluid = layout.nfluid
    rows = np.asarray(layout.source_index)[:fluid]
    names = _carry.declared(solver)
    terms = dict(terms or {})
    unknown = sorted(set(terms) - set(names))
    if unknown:
        raise ValueError(f'sph_scene_layout: terms {", ".join(unknown)} are not declared per-particle term state')
    missing = [name for name in _carry.required(names) if name not in terms]
    if missing:
        raise ValueError(f'sph_scene_layout: the declared term state needs terms values for {", ".join(missing)}')
    if not names:
        return {}
    current = solver.read(*names)
    born = np.zeros(current[names[0]].shape[:2], bool)
    born[:, :fluid] = True
    defaults = _carry.renew(_carry.vacate({name: current[name] for name in names if name not in terms}, ~born), born)
    updates = {}
    for name in names:
        if name in defaults:
            updates[name] = defaults[name]
            continue
        value = _carry.vacate({name: np.zeros_like(current[name])}, ~born)[name]
        shape = (nenv, npoint, *value.shape[2:])
        try:
            given = np.broadcast_to(np.asarray(terms[name], value.dtype), shape)
        except ValueError:
            raise ValueError(f'sph_scene_layout: terms {name} must be {shape[1:]} or {shape}') from None
        value[:, :fluid] = given[:, rows]
        updates[name] = value
    return updates


def entry(sim, points, particle_id, material_id, wall_id, mass, smoothing_length, velocities=None, terms=None):
    """Pack ``points`` and write them into the SPH state; returns ``(layout, data)``."""
    solver = sim.solver('sph')
    config = solver.options.config
    state = solver.read(*_FIELDS)
    nenv = len(state['pos'])
    layout, data = load_sph_scene(points, particle_id=particle_id, material_id=material_id, wall_id=wall_id,
                                  mass=mass, smoothing_length=smoothing_length, velocities=velocities,
                                  nenv=nenv)
    fluid = layout.nfluid
    walls = len(layout.source_index) - fluid
    if fluid > config.nparticle or walls > config.nboundary:
        raise ValueError(f'sph_scene_layout: {fluid} fluid and {walls} wall points; the SPH state has '
                         f'{config.nparticle} particle slots and {config.nboundary} boundary samples')
    updates = {}
    for name, values in (('pos', data.pos), ('vel', data.vel)):
        updates[name] = np.zeros_like(state[name])
        updates[name][:, :fluid] = values[:, :fluid]
    for name in ('mass', 'smoothing_length', 'particle_id', 'material_id'):
        vacant = 0 if state[name].dtype.kind == 'f' else -1
        updates[name] = np.full_like(state[name], vacant)
        updates[name][:, :fluid] = getattr(layout, name)[:fluid]
    updates['generation'] = np.full_like(state['generation'], -1)
    updates['generation'][:, :fluid] = 0
    updates['crossings'] = np.zeros_like(state['crossings'])
    updates['valid'] = np.broadcast_to(np.arange(config.nparticle) < fluid, state['valid'].shape).copy()
    largest = layout.particle_id[:fluid].max(initial=-1)
    updates['next_id'] = np.maximum(state['next_id'], largest + 1)
    updates['boundary_pos'] = np.zeros_like(state['boundary_pos'])
    updates['boundary_pos'][:, :walls] = data.pos[:, fluid:]
    updates['boundary_mass'] = np.zeros_like(state['boundary_mass'])
    updates['boundary_mass'][:, :walls] = layout.mass[fluid:]
    updates['boundary_valid'] = np.broadcast_to(np.arange(config.nboundary) < walls,
                                                state['boundary_valid'].shape).copy()
    updates['wall_id'] = np.full_like(state['wall_id'], -1)
    updates['wall_id'][:, :walls] = layout.wall_id[fluid:]
    updates['boundary_pair'] = np.full_like(state['boundary_pair'], -1)
    updates['boundary_pair_valid'] = np.zeros_like(state['boundary_pair_valid'])
    updates = {name: value.astype(state[name].dtype, copy=False) for name, value in updates.items()}
    updates.update(_terms(solver, terms, layout, len(np.asarray(points)), nenv))
    solver.write(**updates)
    return layout, data
