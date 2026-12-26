"""Conservative SPH thermal and species transfer on fixed particle slots."""

import numpy as np

from neuron_sim.sph.core.sph_split_merge.reference import APPLIED, sph_split_merge


def _reconstruct(pos, fields, parent, neighbors, children):
    center = fields[parent]
    if len(neighbors) < 3:
        return center
    offsets = pos[neighbors] - pos[parent]
    moment = offsets.T @ offsets
    singular = np.linalg.svd(moment, compute_uv=False)
    if singular[-1] <= 3 * np.finfo(pos.dtype).eps * singular[0]:
        return center
    samples = fields[neighbors]
    gradient = np.linalg.solve(moment, offsets.T @ (samples - center))
    lower = np.minimum(center, samples.min(axis=0))
    upper = np.maximum(center, samples.max(axis=0))
    radius = np.minimum(center - lower, upper - center)
    half = len(children) // 2
    displacement = (children[:half] - children[::-1][:half]) / 2
    change = np.clip(displacement @ gradient, -radius, radius)
    return np.clip(np.vstack((center + change, center - change[::-1])), lower, upper)


def sph_thermal_resample(pos, vel, mass, temperature, smoothing_length, material_id, material_params,
                         particle_id, valid, next_id, request, request_valid, heat_capacity,
                         concentration, pair, pair_valid, *, split_count=2):
    """Apply sph_split_merge requests and transfer old thermal and species fields.

    heat_capacity (E,N) is total J/K, concentration (E,N,C) holds independent
    mass fractions. Enabled undirected pair (E,P,2) entries index old slots,
    not particle IDs. Fit unweighted differences over active neighbors, with
    constant fallback for deficient rank. Opposite equal-mass children receive
    opposite limited increments, preserving each parent mean even at extrema.
    Return sph_split_merge outputs plus heat_capacity and concentration.
    """
    result = sph_split_merge(pos, vel, mass, temperature, smoothing_length, material_id, material_params,
                             particle_id, valid, next_id, request, request_valid, split_count=split_count)
    pos = np.asarray(pos)
    valid = np.asarray(valid, bool)
    mass = np.asarray(mass, pos.dtype)
    temperature = np.asarray(temperature, pos.dtype)
    capacity = np.asarray(heat_capacity, pos.dtype)
    fractions = np.asarray(concentration, pos.dtype)
    if capacity.shape != valid.shape or not np.all(np.isfinite(capacity[valid]) & (capacity[valid] > 0)):
        raise ValueError('expected positive finite heat_capacity (E,N)')
    if fractions.ndim != 3 or fractions.shape[:2] != valid.shape or not fractions.shape[2]:
        raise ValueError('expected concentration (E,N,C)')
    active = fractions[valid]
    if not np.all((active >= 0) & (active <= 1)):
        raise ValueError('expected concentration in [0,1]')
    pair = np.asarray(pair)
    enabled = np.asarray(pair_valid, bool)
    if (enabled.ndim != 2 or len(enabled) != len(pos) or pair.shape != (*enabled.shape, 2)
            or pair.dtype.kind not in 'iu'):
        raise ValueError('expected integer pair (E,P,2) and pair_valid (E,P)')
    edges = pair[enabled]
    if np.any((edges < 0) | (edges >= valid.shape[1])) or np.any(edges[:, 0] == edges[:, 1]):
        raise ValueError('invalid enabled neighbor pair')

    fields = np.concatenate((temperature[..., None], fractions), axis=-1)
    new_capacity = result['heat_capacity'] = np.where(valid, capacity, 0)
    new_fractions = result['concentration'] = np.where(valid[..., None], fractions, 0)
    request = np.asarray(request)
    particle_id = np.asarray(particle_id)
    for env in range(len(pos)):
        slots = {particle_id[env, slot]: slot for slot in np.flatnonzero(valid[env])}
        parents = []
        for first, second in request[env, result['status'][env] == APPLIED]:
            if second == -1:
                parents.append(first)
                continue
            left, right = (env, slots[min(first, second)]), (env, slots[max(first, second)])
            new_capacity[left] = capacity[left] + capacity[right]
            heat = capacity[left] * temperature[left] + capacity[right] * temperature[right]
            result['temperature'][left] = heat / new_capacity[left]
            amounts = mass[left] * fractions[left] + mass[right] * fractions[right]
            new_fractions[left] = np.clip(amounts / result['mass'][left], 0, 1)
            new_capacity[right] = 0
            new_fractions[right] = 0

        if not parents:
            continue
        neighbors = {slots[parent]: [] for parent in parents}
        for start, end in pair[env, enabled[env]]:
            if valid[env, start] and valid[env, end]:
                if start in neighbors:
                    neighbors[start].append(end)
                if end in neighbors:
                    neighbors[end].append(start)
        fresh = np.flatnonzero(result['particle_id'][env] >= next_id[env])
        groups = fresh.reshape(len(parents), split_count - 1)
        for parent, group in zip(sorted(parents), groups, strict=True):
            source = slots[parent]
            children = env, np.append(source, group)
            values = _reconstruct(pos[env], fields[env], source, neighbors[source], result['pos'][children])
            new_capacity[children] = capacity[env, source] / split_count
            result['temperature'][children] = values[..., 0]
            new_fractions[children] = values[..., 1:]
    return result
