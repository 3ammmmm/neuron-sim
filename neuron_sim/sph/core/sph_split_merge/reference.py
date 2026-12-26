"""Conservative local SPH refinement and coarsening on fixed slots."""

import numpy as np

DISABLED, APPLIED, INVALID, MATERIAL_MISMATCH, CONFLICT, NO_SPACE = range(6)


def _integers(values):
    values = np.asarray(values)
    if not np.issubdtype(values.dtype, np.signedinteger):
        raise ValueError('expected signed integer IDs')
    return values.astype(np.int64, copy=True)


def sph_split_merge(pos, vel, mass, temperature, smoothing_length, material_id, material_params,
                    particle_id, valid, next_id, request, request_valid, *, split_count=2):
    """Apply one batch of identity-based requests without modifying the inputs.

    Particle fields are (E,N), except pos/vel (E,N,3) and material_params
    (E,N,P). Carry next_id (E,) forward as a monotone fresh-ID cursor.
    Masked by request_valid (E,R), request (E,R,2) holds (id,-1) for a
    split or two distinct entry IDs for a merge. Process canonical merge
    pairs first, then parents, in ascending ID order; ties use request slot.
    Only successful operations claim entry IDs. Lower ID survives a merge.

    Conserve sum(h³), mass and mass moments (constant specific heat per
    material). Use equal children at ±h/4 along x or all eight cube corners.
    Return state plus status and kinetic_delta (after minus before) per
    request, and overflow and neighbors_dirty per environment.
    """
    pos = np.asarray(pos)
    if pos.ndim != 3 or pos.shape[-1] != 3 or pos.dtype not in (np.float32, np.float64):
        raise ValueError('expected float32 or float64 pos (E,N,3)')
    if split_count not in (2, 8) or not isinstance(split_count, (int, np.integer)):
        raise ValueError('split_count must be 2 or 8')
    split_count = int(split_count)
    shape = pos.shape[:2]
    dtype = pos.dtype
    valid = np.array(valid, bool, copy=True)
    particle_id, material_id, next_id, request = map(_integers, (particle_id, material_id, next_id, request))
    request_valid = np.asarray(request_valid, bool)
    if not (valid.shape == particle_id.shape == material_id.shape == shape and next_id.shape == shape[:1]):
        raise ValueError('inconsistent particle or cursor shape')
    if request_valid.ndim != 2 or len(request_valid) != len(pos) or request.shape != (*request_valid.shape, 2):
        raise ValueError('inconsistent request shapes')
    fields = dict(pos=pos, vel=vel, mass=mass, temperature=temperature,
                  smoothing_length=smoothing_length, material_params=material_params)
    for name, values in fields.items():
        array = np.array(values, dtype=dtype, copy=True)
        expected = pos.shape if name in ('pos', 'vel') else shape
        if name == 'material_params':
            if array.ndim != 3:
                raise ValueError('expected material_params (E,N,P)')
            expected = (*shape, array.shape[-1])
        if array.shape != expected or not np.isfinite(array[valid]).all():
            raise ValueError(f'invalid {name}')
        fields[name] = array
    mass, length = fields['mass'], fields['smoothing_length']
    if np.any(mass[valid] <= 0) or np.any(length[valid] <= 0) or np.any(material_id[valid] < 0):
        raise ValueError('expected positive mass and length and nonnegative material ID')

    offsets = np.array([[-1, 0, 0], [1, 0, 0]], dtype=dtype)
    if split_count == 8:
        offsets = 2 * np.indices((2, 2, 2), dtype=dtype).reshape(3, -1).T - 1
    status = np.full(request_valid.shape, DISABLED, np.int32)
    kinetic_delta = np.zeros(request_valid.shape, dtype)
    for env in range(len(pos)):
        active = np.flatnonzero(valid[env])
        slots = {int(particle_id[env, slot]): slot for slot in active}
        cursor = int(next_id[env])
        if len(slots) != len(active) or min(slots, default=0) < 0 or cursor <= max(slots, default=-1):
            raise ValueError('expected unique nonnegative particle IDs below next_id')
        claimed = set()
        merges, splits = [], []
        for index in np.flatnonzero(request_valid[env]):
            first, second = request[env, index]
            if second == -1:
                splits.append((first, index))
            else:
                merges.append((min(first, second), max(first, second), index))

        for first, second, index in sorted(merges):
            record = env, index
            if first == second or first not in slots or second not in slots:
                status[record] = INVALID
                continue
            left, right = (env, slots[first]), (env, slots[second])
            if material_id[left] != material_id[right]:
                status[record] = MATERIAL_MISMATCH
                continue
            if first in claimed or second in claimed:
                status[record] = CONFLICT
                continue
            claimed.update((first, second))
            total = mass[left] + mass[right]
            relative = fields['vel'][left] - fields['vel'][right]
            kinetic_delta[record] = -0.5 * (mass[left] * mass[right] / total) * np.sum(relative * relative)
            for name in ('pos', 'vel', 'temperature', 'material_params'):
                values = fields[name]
                values[left] = (mass[left] * values[left] + mass[right] * values[right]) / total
            mass[left] = total
            length[left] = np.cbrt(length[left] ** 3 + length[right] ** 3)
            valid[right] = False
            status[record] = APPLIED

        free = np.flatnonzero(~valid[env])
        for parent, index in sorted(splits):
            record = env, index
            if parent not in slots:
                status[record] = INVALID
            elif parent in claimed:
                status[record] = CONFLICT
            elif len(free) < split_count - 1:
                status[record] = NO_SPACE
            else:
                end = cursor + split_count - 1
                if end > np.iinfo(np.int64).max:
                    raise ValueError('next_id exhausted')
                claimed.add(parent)
                source = env, slots[parent]
                fresh, free = free[:split_count - 1], free[split_count - 1:]
                children = env, np.append(slots[parent], fresh)
                for values in fields.values():
                    values[children] = values[source]
                fields['pos'][children] += offsets * (length[source] / 4)
                mass[children] /= split_count
                length[children] /= np.cbrt(dtype.type(split_count))
                material_id[children] = material_id[source]
                particle_id[env, fresh] = np.arange(cursor, end, dtype=np.int64)
                valid[children] = True
                cursor = end
                status[record] = APPLIED
        next_id[env] = cursor

    for values in fields.values():
        values[~valid] = 0
    particle_id[~valid] = material_id[~valid] = -1
    return dict(**fields, particle_id=particle_id, valid=valid, material_id=material_id, next_id=next_id,
                status=status, kinetic_delta=kinetic_delta, overflow=np.any(status == NO_SPACE, axis=1),
                neighbors_dirty=np.any(status == APPLIED, axis=1))
