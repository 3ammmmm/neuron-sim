"""Host-side version stamps for mixed materials, not frame-dependent targets."""

import numpy as np

from neuron_sim.io.randomization.randomize_step.static import MATERIAL


def _ids(values, limit):
    values = np.asarray(values)
    if (values.ndim != 1 or values.dtype.kind not in 'iu' or np.any(values < 0)
            or np.any(values >= limit) or np.unique(values).size != values.size):
        raise ValueError('expected unique in-range identities')
    return values.astype(np.int64)


def _table(material, geom_material, shape):
    fields = [np.asarray(material[name]) for name in MATERIAL]
    if geom_material is not None:
        fields.append(np.asarray(geom_material))
    columns = []
    for field, width in zip(fields, (3, 2, 5, 2), strict=False):
        if field.dtype not in (np.float32, np.float64) or field.shape not in ((*shape, width), (shape[1], width)):
            raise ValueError('invalid geom material layout')
        columns.append(np.broadcast_to(field, (*shape, width)))
    return np.concatenate(columns, axis=-1)


class MaterialResponseEpoch:
    """One model and fixed mixing policy per instance. Discard stamps on replacement."""

    def __init__(self, env_ids, material, *, geom_material=None):
        self._ids = _ids(env_ids, 2**32)
        self._rows = {identity: row for row, identity in enumerate(self._ids)}
        friction = np.asarray(material['geom_friction'])
        if friction.ndim not in (2, 3):
            raise ValueError('invalid geom_friction')
        shape = (len(self._ids), friction.shape[-2])
        self._base = _table(material, geom_material, shape)
        if not np.isfinite(self._base).all():
            raise ValueError('nonfinite baseline')
        self._current = self._base.copy()
        self._epoch = np.zeros(shape, np.int64)

    def _indices(self, env_ids):
        ids = _ids(env_ids, 2**32)
        if any(identity not in self._rows for identity in ids):
            raise ValueError('unknown environment')
        return np.array([self._rows[identity] for identity in ids], np.intp)

    def reset(self, env_ids):
        """Restore baseline and retire every previous stamp, even at equal values."""
        rows = self._indices(env_ids)
        self._current[rows] = self._base[rows]
        self._epoch[rows] += 1

    def update(self, record, *, geom_ids=None, geom_material=None):
        """Commit applied randomize_step rows; geom_ids maps local columns to model IDs.

        Optional restitution/threshold columns share the same commit mask. Omitting
        them leaves those columns unchanged. Replaying equal values is idempotent.
        """
        rows = self._indices(record['env_ids'])
        applied = np.asarray(record['applied'])
        if applied.dtype != bool or applied.shape != rows.shape:
            raise ValueError('invalid applied mask')
        count = self._epoch.shape[1]
        geoms = np.arange(count) if geom_ids is None else _ids(geom_ids, count)
        table = _table(record, geom_material, (len(rows), len(geoms)))[applied]
        width = table.shape[-1]
        if (width > self._current.shape[-1] or not np.can_cast(table.dtype, self._current.dtype)
                or not np.isfinite(table).all()):
            raise ValueError('invalid committed material')
        index = np.ix_(rows[applied], geoms)
        columns = (*index, slice(0, width))
        changed = np.any(self._current[columns] != table, axis=-1)
        self._current[columns] = table
        self._epoch[index] += changed

    def select(self, contact_geom, cached=None, *, env_ids=None, pair_id=None):
        """Return refresh mask and proposed stamps for shared (S,2) or batched pairs.

        Use active contact identities (-1,-1 for empty). Align cached stamps with
        their responses and install new stamps only after successful mixing.
        Stamps contain env, explicit pair ID, sorted geom IDs and their epochs.
        """
        rows = np.arange(len(self._ids)) if env_ids is None else self._indices(env_ids)
        geom = np.asarray(contact_geom)
        if geom.ndim == 2:
            geom = np.broadcast_to(geom, (len(rows), *geom.shape))
        if (geom.ndim != 3 or geom.shape[0] != len(rows) or geom.shape[-1] != 2
                or geom.dtype.kind not in 'iu' or np.any(geom >= self._epoch.shape[1])
                or np.any(geom < -1) or np.any((geom[..., 0] == -1) != (geom[..., 1] == -1))):
            raise ValueError('invalid contact_geom')
        active = geom[..., 0] != -1
        stamp = np.full((*active.shape, 6), -1, np.int64)
        stamp[..., 0] = self._ids[rows, None]
        if pair_id is not None:
            pair = np.asarray(pair_id)
            if (pair.dtype.kind not in 'iu' or pair.shape not in (active.shape, active.shape[1:])
                    or np.any(pair < -1) or np.any(pair > np.iinfo(np.int32).max)):
                raise ValueError('invalid pair_id')
            stamp[..., 1] = pair
        stamp[..., 2:4] = np.sort(geom, axis=-1)
        env, slot = np.nonzero(active)
        stamp[env, slot, 4:] = self._epoch[rows[env, None], stamp[env, slot, 2:4]]
        stamp[~active] = -1
        if cached is None:
            return active, stamp
        if cached.shape != stamp.shape or cached.dtype != stamp.dtype:
            raise ValueError('invalid cached stamps')
        return active & np.any(stamp != cached, axis=-1), stamp
