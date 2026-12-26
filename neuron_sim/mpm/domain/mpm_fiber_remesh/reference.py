"""Fiber-aware refinement or coarsening of one fiber-batch frame."""

from typing import NamedTuple

import numpy as np

from neuron_sim.mpm.core.mpm_batch_state import static as batch
from neuron_sim.mpm.domain.mpm_fiber_remesh.static import BASE, GROUP, MATERIAL_CONFLICT, MISSING_GROUP
from neuron_sim.mpm.domain.mpm_fiber_remesh.static import BINDING as BINDING
from neuron_sim.mpm.domain.mpm_cell_resample.reference import Particles
from neuron_sim.mpm.domain.mpm_material_coarsen.reference import mpm_material_coarsen
from neuron_sim.mpm.domain.mpm_particle_refine.reference import mpm_particle_refine


class Result(NamedTuple):
    data: object
    material: np.ndarray
    particle_fraction: np.ndarray
    child_slot: np.ndarray
    unhandled: np.ndarray
    target_slot: np.ndarray
    retired: np.ndarray
    reason: np.ndarray


def _split(particles, values, species, request):
    parent, count, fraction, offset = request
    output, children, failed = mpm_particle_refine(particles, parent, count, fraction, offset)
    ids = values['particle_id']
    for env in range(len(ids)):
        largest = int(ids[env, particles.particle_valid[env]].max(initial=-1))
        if largest + np.count_nonzero(children[env, :, 1:] >= 0) > np.iinfo(ids.dtype).max:
            failed[env] = True
            children[env] = -1
            for field, original in zip(output, particles, strict=True):
                field[env] = original[env]
        for index, child in zip(*np.nonzero(children[env, :, 1:] >= 0), strict=True):
            dest = env, children[env, index, child + 1]
            source = env, parent[env, index]
            largest += 1
            ids[dest] = largest
            species[dest] = species[source]
            for name in GROUP:
                values[name][dest] = values[name][source]
    return output, children, failed


def _blend(values, mass, env, target, sources):
    labels = values['group_id'][env]
    active = np.flatnonzero(labels[target] >= 0)
    slots = []
    for source in sources:
        lookup = {label: slot for slot, label in enumerate(labels[source]) if label >= 0}
        if lookup.keys() != set(labels[target, active]):
            return MISSING_GROUP
        slots.append([lookup[label] for label in labels[target, active]])
    aligned = env, sources[:, None], np.asarray(slots, dtype=np.intp)
    rows = values['material_slot'][aligned]
    if np.any(rows != rows[0]):
        return MATERIAL_CONFLICT
    axes = values['reference_direction'][aligned]
    axes /= np.linalg.norm(axes, axis=-1, keepdims=True)
    projection = (axes * axes[0]).sum(axis=-1)
    pivot = np.take_along_axis(axes, abs(axes).argmax(axis=-1, keepdims=True), axis=-1)[..., 0]
    flip = (projection < 0) | ((projection == 0) & (pivot * pivot[0] < 0))
    axes[flip] *= -1
    weights = mass[env, sources, None]
    weights = weights / weights.sum()
    mean = (weights[..., None] * axes).sum(axis=0)
    history = (weights * values['activation'][aligned]).sum(axis=0)
    return active, mean / np.linalg.norm(mean, axis=-1, keepdims=True), np.minimum(history, 1)


def _merge(particles, values, species, request, origin, spacing):
    cell, material, count = request
    ids = values['particle_id']
    output, new_ids, fractions, mapping, retired, reason = mpm_material_coarsen(
        particles, ids, species, cell, material, count, origin, spacing)
    dtype = particles.particle_mass.dtype
    origin = np.asarray(origin, dtype=dtype)
    spacing = np.asarray(spacing, dtype=dtype)
    for env, index in zip(*np.nonzero(reason == 0), strict=True):
        live = np.flatnonzero(particles.particle_valid[env] & (particles.material[env] == material[env, index]))
        address = np.floor((particles.particle_position[env, live] - origin) / spacing)
        bucket = live[(address == cell[env, index]).all(axis=1)]
        updates = {}
        for target in np.unique(mapping[env, bucket[retired[env, bucket]]]):
            sources = bucket[mapping[env, bucket] == target]
            sources = sources[np.argsort(ids[env, sources])]
            blend = _blend(values, particles.particle_mass, env, target, sources)
            if isinstance(blend, int):
                reason[env, index] = blend
                for field, original in zip((*output, new_ids, fractions), (*particles, ids, species), strict=True):
                    field[env, bucket] = original[env, bucket]
                mapping[env, bucket] = bucket
                retired[env, bucket] = False
                break
            updates[target] = blend
        else:
            for target, (active, direction, activation) in updates.items():
                values['reference_direction'][env, target, active] = direction
                values['activation'][env, target, active] = activation
    values['particle_id'] = new_ids
    for name in GROUP:
        values[name][retired] = -1 if name in ('group_id', 'material_slot') else 0
    return output, fractions, mapping, retired, reason


def mpm_fiber_remesh(plan, data, material, particle_fraction, *, split=None, merge=None, origin=(0, 0, 0), spacing=1):
    """Pass split=(parent_slot, count, fraction, offset) or merge=(cell, material, count).

    First child retains identity, others follow the largest live ID. Merge
    unit directors in the survivor's hemisphere, breaking perpendicular ties
    by dominant component sign. Both direction and activation use mass weights.
    Rebuild neighbors before scattering forces; stresses need no stencil.
    """
    if (split is None) == (merge is None):
        raise ValueError('expected exactly one remeshing operation')
    plan._check_batch(data)
    plan._validate(data)
    valid = data.particle_valid
    if particle_fraction.shape[:2] != valid.shape or particle_fraction.dtype != data.particle_mass.dtype:
        raise ValueError('invalid particle fraction axes or precision')
    values = {name: getattr(data, name).copy() for name in ('env_id', 'particle_id', *GROUP, *batch.READ_ONLY)}
    particles = Particles(data.particle_position, data.particle_velocity, data.particle_mass, data.reference_volume,
                          material, valid, data.deformation_gradient, data.affine,
                          np.stack([getattr(data, name) for name in BASE], axis=-1))
    if split is not None:
        species = particle_fraction.copy()
        output, children, failed = _split(particles, values, species, split)
        mapping = np.where(valid, np.arange(valid.shape[1]), -1)
        retired = np.zeros_like(valid)
        reason = np.empty((len(valid), 0), np.int32)
    else:
        output, species, mapping, retired, reason = _merge(particles, values, particle_fraction, merge, origin, spacing)
        children = np.empty((len(valid), 0, 0), np.intp)
        failed = np.zeros(len(valid), bool)
    for name in ('particle_position', 'particle_velocity', 'particle_mass', 'particle_valid',
                 'deformation_gradient', 'affine'):
        values[name] = getattr(output, name)
    values['reference_volume'] = output.volume
    for channel, name in enumerate(BASE):
        values[name] = output.history[..., channel]
    frame = plan.load(values)
    response = plan.response(frame)
    frame = frame.replace(current_direction=response.current_direction, stretch=response.stretch,
                          fiber_energy=response.fiber_energy, piola=response.first_piola, tau=response.kirchhoff,
                          material_valid=response.valid, slot_force=response.slot_force, grid_force=response.grid_force)
    return Result(frame, output.material, species, children, failed, mapping, retired, reason)
