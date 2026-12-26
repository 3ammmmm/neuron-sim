"""Grouped per-environment perturbations of shared geom materials."""

import numpy as np


def _ids(values):
    ids = np.asarray(values)
    if (ids.ndim != 1 or (ids.size and ids.dtype.kind not in 'iu')
            or np.any(ids < 0) or np.any(ids > 0xffffffff)):
        raise ValueError('expected a vector of uint32 environment IDs')
    return ids.astype(np.uint32, copy=False)


def _mask(env_ids, requested):
    ids = _ids(requested)
    if not np.isin(ids, env_ids).all():
        raise ValueError('unknown environment ID')
    return np.isin(env_ids, ids)


def randomize_contact_material(geom_friction, geom_solref, geom_solimp, *, group, samples, ranges,
                               env_ids, selected, restore=(), current=None, min_timeconst=0):
    """Return independent geom arrays with an added leading environment axis.

    Baselines are (G,3), (G,2), (G,5) in MuJoCo order. Integer group[G]
    indexes slots in samples[E,S,10] and additive ranges[S,10,2]. Each slot
    shares offsets, not baseline values. Unit samples include both endpoints.
    Real arrays share float32 or float64. Set min_timeconst to 2*timestep
    for standard references when integrator safety applies.

    Unique env_ids[E] identify rows. selected and restore contain these IDs;
    repeats are idempotent and restore wins, copying raw baselines. All other
    rows retain current (previous output dict) or start at the baseline.
    """
    dtype = geom_friction.dtype
    if dtype not in (np.float32, np.float64):
        raise TypeError('expected float32 or float64')
    ids = _ids(env_ids)
    nenv, ngeom = len(ids), len(geom_friction)
    if np.unique(ids).size != nenv:
        raise ValueError('duplicate row identity')
    reset = _mask(ids, restore)
    rows = np.flatnonzero(_mask(ids, selected) & ~reset)

    def check(array, shape):
        if array.shape != shape or array.dtype != dtype:
            raise ValueError(f'expected {dtype} array of shape {shape}')

    check(geom_friction, (ngeom, 3))
    check(geom_solref, (ngeom, 2))
    check(geom_solimp, (ngeom, 5))
    if samples.ndim != 3:
        raise ValueError('expected environment, slot and component axes')
    slots = samples.shape[1]
    check(samples, (nenv, slots, 10))
    check(ranges, (slots, 10, 2))
    group = np.asarray(group)
    if (group.shape != (ngeom,) or group.dtype.kind not in 'iu'
            or np.any(group < 0) or np.any(group >= slots)):
        raise ValueError('invalid geom group')
    low, high = ranges[..., 0], ranges[..., 1]
    if not np.isfinite(ranges).all() or np.any(low > high):
        raise ValueError('expected finite ordered bounds')
    floor = np.asarray(min_timeconst, dtype=dtype)
    if floor.ndim or not np.isfinite(floor) or floor < 0:
        raise ValueError('invalid minimum time constant')
    base = np.concatenate((geom_friction, geom_solref, geom_solimp), axis=1)
    if not np.isfinite(base).all():
        raise ValueError('nonfinite baseline')
    used, index = np.unique(group, return_inverse=True)
    unit = samples[rows[:, None], used]
    if not ((unit >= 0) & (unit <= 1)).all():
        raise ValueError('expected active samples in [0,1]')
    with np.errstate(over='raise', invalid='raise'):
        lower, upper = low[used], high[used]
        offset = (1 - unit) * lower + unit * upper
        raw = base + np.where(lower == upper, lower, offset)[:, index]
    friction, ref, imp = np.split(raw, (3, 5), axis=-1)
    np.maximum(friction, 0, out=friction)
    mixed = (ref[..., 0] > 0) != (ref[..., 1] > 0)
    ref[mixed] = (.02, 1)
    timeconst = ref[..., 0]
    np.maximum(timeconst, floor, out=timeconst, where=timeconst > 0)
    imp[..., [0, 1, 3]] = np.clip(imp[..., [0, 1, 3]], .0001, .9999)
    imp[..., 2] = np.maximum(imp[..., 2], 0)
    imp[..., 4] = np.maximum(imp[..., 4], 1)

    result = {}
    for name, shared, update in (('geom_friction', geom_friction, friction), ('geom_solref', geom_solref, ref),
                                 ('geom_solimp', geom_solimp, imp)):
        shape = (nenv, *shared.shape)
        source = np.broadcast_to(shared, shape) if current is None else current[name]
        check(source, shape)
        result[name] = source.copy()
        result[name][reset] = shared
        result[name][rows] = update
    return result
