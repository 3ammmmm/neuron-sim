"""Atomic sampling of shared contact materials for a fixed geom pair list."""

import numpy as np

from neuron_sim.contact.core.contact_params import MIN_MU
from neuron_sim.contact.material.restitution_mix.reference import restitution_mix


def _physical(values):
    return np.isfinite(values).all(axis=-1) & (values >= 0).all(axis=-1) & (values[..., -2] <= 1)


def _mix(geom, pair_geom, priority, fricmix, rule):
    first, second = pair_geom.T
    left, right = geom[:, first], geom[:, second]
    friction1, friction2 = left[..., :3], right[..., :3]
    if fricmix == 0:
        friction = np.maximum(friction1, friction2)
    elif fricmix == 1:
        friction = np.sqrt(friction1 * friction2)
    elif fricmix == 2:
        friction = np.minimum(friction1, friction2)
    else:
        raise ValueError('unknown fricmix')
    restitution = restitution_mix(left[..., 3], right[..., 3], np.ones(left.shape[:2], bool), rule)
    threshold = np.maximum(left[..., 4], right[..., 4])
    mixed = np.concatenate((friction, restitution[..., None], threshold[..., None]), axis=-1)
    mixed[:, priority[first] > priority[second]] = left[:, priority[first] > priority[second]]
    mixed[:, priority[first] < priority[second]] = right[:, priority[first] < priority[second]]
    return mixed[..., [0, 0, 1, 2, 2, 3, 4]]


def contact_material_randomization(current, *, group, pair_geom, ranges, samples, selected,
                                   restitution_rule, fricmix=0, geom_priority=None, explicit=None, override=None):
    """Return (new tables, committed[E]) without modifying any input.

    current has group[E,M,5], geom[E,G,5], pair[E,P,7]. Columns are friction
    (slide, spin, roll; five MuJoCo axes for pairs), restitution and minimum
    bounce speed. group[G] maps geoms to materials; pair_geom[P,2] indexes geoms.
    samples[E,M,5] are unit draws into absolute ranges[M,5,2] or [E,M,5,2].
    selected[E,M] selects whole groups. Empty selections and rows with any
    invalid active draw, range or resulting table retain all previous bytes.

    Higher geom_priority[G] wins; ties use fricmix (0=max, 1=geometric,
    2=min), restitution_rule (min/max/mean/product) and the larger speed
    threshold, requiring both materials to permit bounce. explicit[P] replaces
    entire pairs from override[P,7] or [E,P,7] before the final friction floor.
    All floating arrays use the same float32 or float64 dtype.
    """
    dtype = samples.dtype
    if dtype not in (np.float32, np.float64) or samples.ndim != 3 or samples.shape[-1] != 5:
        raise ValueError('expected float32/64 samples[E,M,5]')
    nenv, nmat, _ = samples.shape
    group, pair_geom = np.asarray(group), np.asarray(pair_geom)
    if group.ndim != 1 or group.dtype.kind not in 'iu' or np.any(group < 0) or np.any(group >= nmat):
        raise ValueError('invalid material identity')
    ngeom = group.size
    if (pair_geom.ndim != 2 or pair_geom.shape[1] != 2 or pair_geom.dtype.kind not in 'iu'
            or np.any(pair_geom < 0) or np.any(pair_geom >= ngeom)):
        raise ValueError('invalid geom pair')
    npair = len(pair_geom)
    if geom_priority is None:
        geom_priority = np.zeros(ngeom, np.int32)
    if geom_priority.shape != (ngeom,) or geom_priority.dtype.kind not in 'iu':
        raise ValueError('invalid priority')
    shapes = dict(group=samples.shape, geom=(nenv, ngeom, 5), pair=(nenv, npair, 7))
    if current.keys() != shapes.keys() or any(current[key].shape != shape or current[key].dtype != dtype
                                               for key, shape in shapes.items()):
        raise ValueError('invalid current tables')
    if selected.dtype != bool or selected.shape != (nenv, nmat):
        raise ValueError('invalid group selection')
    if ranges.dtype != dtype or ranges.shape not in ((nmat, 5, 2), (*samples.shape, 2)):
        raise ValueError('invalid ranges layout')
    if (explicit is None) != (override is None):
        raise ValueError('supply explicit and override together')
    if explicit is not None and (explicit.shape != (npair,) or explicit.dtype != bool or override.dtype != dtype
                                 or override.shape not in ((npair, 7), shapes['pair'])):
        raise ValueError('invalid explicit pairs')

    low, high = ranges[..., 0], ranges[..., 1]
    valid = _physical(low) & _physical(high) & (low <= high).all(axis=-1)
    valid = valid & ((samples >= 0) & (samples <= 1)).all(axis=-1)
    committed = selected.any(axis=1) & (~selected | valid).all(axis=1)
    with np.errstate(over='ignore', invalid='ignore'):
        draw = (1 - samples) * low + samples * high
        draw = np.where((samples == 0) | (low == high), low, np.where(samples == 1, high, draw))
        materials = np.where(selected[..., None], draw, current['group'])
        geom = materials[:, group]
        pair = _mix(geom, pair_geom, geom_priority, fricmix, restitution_rule)
    if explicit is not None:
        pair = np.where(explicit[:, None], override, pair)
    committed &= _physical(materials).all(axis=1) & _physical(pair).all(axis=1)
    np.maximum(pair[..., :5], MIN_MU, out=pair[..., :5])
    candidate = dict(group=materials, geom=geom, pair=pair)
    return {key: np.where(committed[:, None, None], value, current[key])
            for key, value in candidate.items()}, committed
