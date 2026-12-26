"""Single-writer checkpoint of episode boundaries, indexed by stable environment ID."""

import numpy as np

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="archive_episode_boundary",
    summary="Commit, reset, claim and checkpoint episode boundaries by stable environment ID.",
    reference=(),
    kernel=(),
    static=(),
    host=("EpisodeBoundary",),
    device_entry=None,
    status="reference",
    internal=True,
)


def _vector(values, size, kind):
    values = np.asarray(values)
    if values.shape != (size,) or (size and values.dtype.kind not in kind):
        raise ValueError(f"expected {size} values of kind {kind}")
    if kind == 'iu':
        if np.any(values < 0) or np.any(values > np.iinfo(np.int64).max):
            raise ValueError("expected nonnegative int64 values")
        return values.astype(np.int64)
    return values.astype(bool)


class EpisodeBoundary:
    """Commit ordered step results and retain each final until claimed.

    The observation of a pending row is its frozen final. Reset moves unclaimed
    finals to the backlog; a claim never changes the current observation.
    """

    def __init__(self, observation):
        if not observation.ndim or observation.dtype not in (np.float32, np.float64):
            raise ValueError("expected a float32 or float64 observation batch")
        self._rows = np.zeros(len(observation), dtype=[
            ('env_id', 'i8'), ('generation', 'i8'), ('step', 'i8'),
            ('terminated', '?'), ('truncated', '?'), ('pending_reset', '?'), ('delivered', '?'),
            ('observation', observation.dtype, observation.shape[1:]),
        ])
        self._rows['env_id'] = np.arange(len(observation))
        self._rows['observation'] = observation
        self._backlog = {}

    def _ids(self, env_ids):
        if env_ids is None:
            return self._rows['env_id'].copy()
        ids = _vector(env_ids, len(env_ids), 'iu')
        if np.any(ids >= len(self._rows)) or len(np.unique(ids)) != len(ids):
            raise ValueError("expected distinct in-range environment IDs")
        return ids

    def _select(self, env_ids, generation, observation, pending):
        ids = self._ids(env_ids)
        owners = _vector(generation, len(ids), 'iu')
        target = self._rows['observation']
        if observation.shape != (len(ids), *target.shape[1:]) or observation.dtype != target.dtype:
            raise ValueError("observations must match selected rows")
        rows = self._rows[ids]
        accepted = (rows['generation'] == owners) & (rows['pending_reset'] == pending)
        return accepted, rows[accepted]

    def commit(self, env_ids, generation, observation, terminated, truncated):
        """Apply a step to live owners only; return acceptance in input order."""
        accepted, rows = self._select(env_ids, generation, observation, False)
        if np.any(rows['step'] == np.iinfo(np.int64).max):
            raise OverflowError("step exhausted")
        rows['step'] += 1
        rows['observation'] = observation[accepted]
        rows['terminated'] = _vector(terminated, len(accepted), 'b')[accepted]
        rows['truncated'] = _vector(truncated, len(accepted), 'b')[accepted]
        rows['pending_reset'] = rows['terminated'] | rows['truncated']
        self._rows[rows['env_id']] = rows
        return accepted

    def reset(self, env_ids, generation, observation):
        """Reset only ended owners, whether or not delivery has occurred."""
        accepted, rows = self._select(env_ids, generation, observation, True)
        if np.any(rows['generation'] == np.iinfo(np.int64).max):
            raise OverflowError("generation exhausted")
        for row in rows[~rows['delivered']]:
            self._backlog[row['env_id'], row['generation']] = row
        rows['generation'] += 1
        rows['step'] = 0
        rows['observation'] = observation[accepted]
        rows['terminated'] = rows['truncated'] = rows['pending_reset'] = rows['delivered'] = False
        self._rows[rows['env_id']] = rows
        return accepted

    def claim_final(self, env_id, generation):
        """Return a detached final record exactly once for this identity, else None."""
        env_id = self._ids([env_id])[0]
        generation = _vector([generation], 1, 'iu')[0]
        row = self._rows[env_id]
        if generation != row['generation']:
            row = self._backlog.pop((env_id, generation), None)
        if row is None or not row['pending_reset'] or row['delivered']:
            return None
        row['delivered'] = True
        return row.copy()

    def save(self):
        """Return independent arrays suitable for np.savez(file, **state)."""
        backlog = np.array(list(self._backlog.values()), dtype=self._rows.dtype)
        return {'current': self._rows.copy(), 'backlog': backlog}

    def restore(self, state, env_ids=None):
        """Resume selected IDs from save() or np.load, without rewinding live rows.

        Checkpoints must belong to the same ordered event stream. Use a fresh
        instance for replay. A live recipient retains any later local claims.
        """
        ids = self._ids(env_ids)
        current, backlog = state['current'], state['backlog']
        if current.shape != self._rows.shape or backlog.ndim != 1:
            raise ValueError("incompatible checkpoint shape")
        for records in (current, backlog):
            if records.dtype != self._rows.dtype:
                raise ValueError("incompatible checkpoint layout")
            ended = records['terminated'] | records['truncated']
            if (np.any(records['generation'] < 0) or np.any(records['step'] < 0)
                    or np.any(ended != records['pending_reset']) or np.any(ended & (records['step'] == 0))
                    or np.any(records['delivered'] & ~ended)):
                raise ValueError("invalid boundary state")
        if not np.array_equal(current['env_id'], self._rows['env_id']):
            raise ValueError("invalid environment order")
        incoming = {}
        for record in backlog:
            owner, generation = record['env_id'], record['generation']
            if (not 0 <= owner < len(current) or generation >= current[owner]['generation']
                    or not record['pending_reset'] or record['delivered'] or (owner, generation) in incoming):
                raise ValueError("invalid outstanding final")
            incoming[owner, generation] = record.copy()

        live, saved = self._rows[ids], current[ids]
        same = saved['generation'] == live['generation']
        newer = saved['generation'] > live['generation']
        accepted = newer | (same & (saved['step'] >= live['step']))
        saved['delivered'] |= same & live['delivered']
        selected = set(ids[accepted])
        retained = {key: row for key, row in self._backlog.items() if key[0] not in selected}
        for key, record in incoming.items():
            owner, generation = key
            row = self._rows[owner]
            if owner in selected and (generation > row['generation'] or key in self._backlog
                                      or (generation == row['generation'] and not row['delivered'])):
                retained[key] = record
        self._rows[ids[accepted]] = saved[accepted]
        self._backlog = retained
        return accepted
