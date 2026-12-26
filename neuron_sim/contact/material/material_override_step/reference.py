"""Install committed geometry parameters without drawing or mixing materials."""

import numpy as np

from neuron_sim.contact.material.material_override_step.static import BINDING as BINDING
from neuron_sim.contact.material.material_override_step.static import TABLES


def _ids(ids):
    ids = np.asarray(ids)
    if (ids.ndim != 1 or ids.dtype.kind not in 'iu' or np.any(ids < 0) or np.any(ids > 0xffffffff)
            or np.unique(ids).size != ids.size):
        raise ValueError('expected unique uint32 environment identities')
    return ids.astype(np.uint32, copy=False)


def _rows(ids, target):
    ids = _ids(ids)
    order = np.argsort(ids)
    indices = np.searchsorted(ids[order], target)
    if np.any(indices == ids.size) or not np.array_equal(ids[order[indices]], target):
        raise ValueError('missing environment identity')
    return order[indices]


def _mask(value, shape, default):
    if value is None:
        return np.full(shape, default, bool)
    value = np.asarray(value)
    if value.shape != shape or value.dtype != bool:
        raise ValueError(f'expected boolean mask of shape {shape}')
    return value


def run(model, record, *, env_ids, geom_source, group, geom_material, slot_material=None,
        slot_selected=None, current=None, restore=None):
    """Return fresh tables in env_ids order for a fixed model and mapping.

    geom_source[G] names a committed record geom or -1 for model-only.
    group[source] is its randomization draw slot: shared offsets need not imply
    identical geom baselines. Optional slot_material[E,S,2] supplies committed
    restitution and threshold separately; otherwise keep geom_material[G,2].
    slot_selected[E,S] further restricts applied rows, both in record order.
    Pass the previous result as current to retain unselected values (initially
    model defaults). restore[E] in destination order resets whole rows first
    and suppresses their updates. Contacts index these tables by geom, not pair.
    """
    ids = _ids(env_ids)
    rows = _rows(record['env_ids'], ids)
    previous = None if current is None else _rows(current['env_ids'], ids)
    nenv, ngeom = len(ids), model.ngeom
    nrecord = len(record['env_ids'])
    offsets = record['material_offset']
    if offsets.ndim != 3 or offsets.shape[0] != nrecord or offsets.shape[2] != 10:
        raise ValueError('invalid material slot layout')
    nslot = offsets.shape[1]
    group, source = np.asarray(group), np.asarray(geom_source)
    if (group.ndim != 1 or group.dtype.kind not in 'iu' or np.any(group < 0) or np.any(group >= nslot)
            or source.shape != (ngeom,) or source.dtype.kind not in 'iu'
            or np.any(source < -1) or np.any(source >= len(group))):
        raise ValueError('invalid geometry or slot identity')
    managed = source >= 0
    slots = np.full(ngeom, -1, np.int32)
    slots[managed] = group[source[managed]]
    reset = _mask(restore, (nenv,), False)
    applied = _mask(np.asarray(record['applied']), (nrecord,), False)[rows] & ~reset
    chosen = _mask(slot_selected, (nrecord, nslot), True)
    selected = np.zeros((nenv, ngeom), bool)
    selected[:, managed] = applied[:, None] & chosen[rows[:, None], slots[managed]]
    env, geom = np.nonzero(selected)
    retained, target = np.nonzero(~reset[:, None] & managed & ~selected)
    result = dict(env_ids=ids.copy(), geom_source=np.tile(source.astype(np.int32), (nenv, 1)),
                  material_slot=np.tile(slots, (nenv, 1)), selected=selected, restore=reset.copy())
    dtype = record['geom_friction'].dtype
    if dtype not in (np.float32, np.float64):
        raise TypeError('expected float32 or float64')
    for name, width in zip(TABLES, (3, 2, 5, 2), strict=True):
        bounce = name == 'geom_material'
        base = np.asarray(geom_material if bounce else getattr(model, name), dtype=dtype)
        if base.shape != (ngeom, width):
            raise ValueError(f'invalid model {name}')
        table = np.broadcast_to(base, (nenv, ngeom, width)).copy()
        result[name] = table
        if previous is not None:
            old = current[name]
            if old.shape != (len(current['env_ids']), ngeom, width) or old.dtype != dtype:
                raise ValueError(f'invalid previous {name}')
            table[retained, target] = old[previous[retained], target]
        if bounce and slot_material is None:
            continue
        values = slot_material if bounce else record[name]
        count = nslot if bounce else len(group)
        if values.shape != (nrecord, count, width) or values.dtype != dtype:
            raise ValueError(f'invalid source {name}')
        index = slots if bounce else source
        table[env, geom] = values[rows[env], index[geom]]
    return result
