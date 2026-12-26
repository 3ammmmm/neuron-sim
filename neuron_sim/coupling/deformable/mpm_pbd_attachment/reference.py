"""Vector XPBD coincidence constraints on already predicted MPM and PBD states."""

import numpy as np

from neuron_sim.coupling.deformable.mpm_pbd_attachment.static import BINDING as BINDING
from neuron_sim.coupling.deformable.mpm_pbd_attachment.static import History, Result


def _slots(ids, mask):
    if ids.shape != mask.shape or ids.dtype.kind not in 'iu' or mask.dtype != np.bool_:
        raise ValueError('expected integer IDs and matching boolean mask')
    rows = []
    for keys, active in zip(ids, mask, strict=True):
        indices = np.flatnonzero(active)
        row = {int(keys[index]): index for index in indices}
        if len(row) != len(indices):
            raise ValueError('duplicate active ID')
        rows.append(row)
    return rows


def _inherit(old, current, claimed, initial):
    shape = old.valid.shape
    dtype = initial.dtype
    if (len(shape) != 2 or shape[0] != len(claimed) or old.target_id.shape != shape
            or old.target_id.dtype.kind not in 'iu' or old.node_id.dtype.kind not in 'iu'
            or old.node_id.ndim != 3 or old.node_id.shape[:2] != shape
            or np.ndim(old.timestep) or not np.isfinite(old.timestep) or old.timestep <= 0):
        raise ValueError('invalid history layout or timestep')
    previous = _slots(old.constraint_id, old.valid)
    for field, layout in ((old.weights, old.node_id.shape), (old.compliance, shape), (old.multiplier, (*shape, 3))):
        if field.shape != layout or field.dtype != dtype or not np.isfinite(field[old.valid]).all():
            raise ValueError('invalid history field')
    scale = current.timestep / dtype.type(old.timestep)
    for env, link in zip(*np.nonzero(current.valid), strict=True):
        slot = previous[env].get(int(current.constraint_id[env, link]))
        if slot is None:
            continue
        if all(np.array_equal(before[env, slot], after[env, link]) for before, after in (
            (old.target_id, current.target_id), (old.node_id, current.node_id),
            (old.weights, current.weights), (old.compliance, current.compliance),
        )):
            claimed[env, link] = slot
            initial[env, link] = old.multiplier[env, slot] * (scale * scale)


def run(timestep, particle_position, particle_velocity, particle_inv_mass, particle_valid, material_id,
        node_position, node_velocity, node_inv_mass, node_valid, node_id, constraint_id, target_id,
        bindings, weights, compliance, constraint_valid, iterations, history=None, warm_start=False) -> Result:
    """Project in link order. All arrays are environment-first except shared (C,K) node slots.

    IDs are stable per environment; target_id selects a material_id, not a slot.
    Anchors report pre-projection positions. Fixed and absent slots pass through.
    Only solved links publish history; pass only the immediately preceding snapshot.
    """
    dtype = particle_position.dtype
    if dtype not in (np.float32, np.float64):
        raise TypeError('expected float32 or float64')
    step = np.asarray(timestep, dtype=dtype)
    if step.ndim or not np.isfinite(step) or step <= 0:
        raise ValueError('expected positive finite timestep')
    step = step[()]
    if not isinstance(iterations, (int, np.integer)) or isinstance(iterations, bool) or iterations < 0:
        raise ValueError('expected nonnegative integer iterations')
    if bindings.ndim != 2 or not bindings.shape[1] or bindings.dtype.kind not in 'iu':
        raise ValueError('expected integer (C,K) bindings with K positive')
    nenv, count = constraint_valid.shape
    links = (nenv, count)
    if (bindings.shape[0] != count or target_id.shape != links or target_id.dtype.kind not in 'iu'
            or particle_valid.ndim != 2 or node_valid.ndim != 2
            or len(particle_valid) != nenv or len(node_valid) != nenv):
        raise ValueError('incompatible batch dimensions')
    particles = _slots(material_id, particle_valid)
    _slots(node_id, node_valid)
    _slots(constraint_id, constraint_valid)
    if (np.any(bindings < 0) or np.any(bindings >= node_valid.shape[1])
            or np.any(np.diff(np.sort(bindings, axis=1), axis=1) == 0)):
        raise ValueError('expected distinct in-range node slots')

    def check(field, shape, mask):
        if field.dtype != dtype:
            raise TypeError('expected matching floating dtypes')
        if field.shape != shape or not np.isfinite(field[mask]).all():
            raise ValueError('invalid field shape or nonfinite active value')

    for position, velocity, mobility, mask in (
        (particle_position, particle_velocity, particle_inv_mass, particle_valid),
        (node_position, node_velocity, node_inv_mass, node_valid),
    ):
        check(position, (*mask.shape, 3), mask)
        check(velocity, (*mask.shape, 3), mask)
        check(mobility, mask.shape, mask)
        if np.any(mobility[mask] < 0):
            raise ValueError('negative inverse mass')

    slots = np.full(links, -1, np.int32)
    for env, link in zip(*np.nonzero(constraint_valid), strict=True):
        slots[env, link] = particles[env].get(int(target_id[env, link]), -1)
    active = (slots >= 0) & node_valid[:, bindings].all(axis=2)
    check(compliance, links, active)
    check(weights, (nenv, *bindings.shape), active)
    bary = weights[active]
    if (np.any(compliance[active] < 0) or np.any(bary < 0) or np.any(bary > 1)
            or np.any(abs(bary.sum(axis=1) - 1) > bindings.shape[1] * np.finfo(dtype).eps)):
        raise ValueError('expected nonnegative compliance and normalized barycentric weights')

    particle_anchor = np.zeros((*links, 3), dtype)
    node_anchor = np.zeros_like(particle_anchor)
    particle_response = np.zeros(links, dtype)
    node_response = np.zeros_like(particle_response)
    env, link = np.nonzero(active)
    particle_keys = (env, slots[active])
    node_keys = (env[:, None], bindings[link])
    particle_anchor[active] = particle_position[particle_keys]
    node_anchor[active] = (bary[..., None] * node_position[node_keys]).sum(axis=1)
    particle_response[active] = particle_inv_mass[particle_keys]
    node_response[active] = (bary * bary * node_inv_mass[node_keys]).sum(axis=1)
    response = particle_response + node_response
    valid = (response > 0) & (iterations > 0)
    group = node_id[:, bindings]
    order = group.argsort(axis=2)
    multiplier = np.zeros_like(particle_anchor)
    snapshot = History(step, constraint_id.copy(), target_id.copy(), np.take_along_axis(group, order, axis=2),
                       np.take_along_axis(weights, order, axis=2), compliance.copy(), multiplier, valid)
    claimed = np.full_like(slots, -1)
    initial = np.zeros_like(multiplier)
    if warm_start and history is not None:
        _inherit(history, snapshot, claimed, initial)
    particle = particle_position.copy()
    node = node_position.copy()
    multiplier[:] = initial
    def project(preapply):
        for link, indices in enumerate(bindings):
            env = np.flatnonzero(claimed[:, link] >= 0 if preapply else valid[:, link])
            if not env.size:
                continue
            key = (env, link)
            particle_keys = (env, slots[key])
            node_keys = (env[:, None], indices)
            weight = weights[key][..., None]
            if preapply:
                delta = initial[key]
            else:
                gap = particle[particle_keys] - (weight * node[node_keys]).sum(axis=1)
                alpha = compliance[key][:, None] / (step * step)
                delta = -(gap + alpha * multiplier[key]) / (response[key][:, None] + alpha)
                multiplier[key] += delta
            mobility = particle_response[key][:, None]
            particle[particle_keys] = np.where(mobility > 0, particle[particle_keys] + mobility * delta,
                                               particle[particle_keys])
            mobility = node_inv_mass[node_keys][..., None] * weight
            node[node_keys] = np.where(mobility > 0, node[node_keys] - mobility * delta[:, None, :], node[node_keys])

    if np.any(claimed >= 0):
        project(preapply=True)
    for _ in range(iterations):
        project(preapply=False)

    def recover(before, after, velocity, mask):
        correction = np.zeros_like(before)
        correction[mask] = after[mask] - before[mask]
        updated = velocity.copy()
        np.add(updated, correction / step, out=updated, where=correction != 0)
        return correction, updated

    particle_dx, particle_v = recover(particle_position, particle, particle_velocity, particle_valid)
    node_dx, node_v = recover(node_position, node, node_velocity, node_valid)
    return Result(slots, particle_anchor, node_anchor, particle_response, node_response, claimed, initial,
                  multiplier, valid, particle_dx, node_dx, particle, particle_v, node, node_v, snapshot)
