"""Per-episode control timelines with independently editable suffixes."""

from typing import NamedTuple

import numpy as np


class ActionView(NamedTuple):
    ctrl: np.ndarray
    valid: np.ndarray
    index: np.ndarray
    completed: np.ndarray
    remaining: np.ndarray
    progress: np.ndarray


class ActionChunks:
    """Fixed storage for (nenv, capacity, nu) controls, including executed history.

    Time starts at zero. Only [time, infinity) is editable. Treat the state
    arrays as read-only; edits, undo and reset act on selected rows in place.
    """

    def __init__(self, nenv, capacity, nu, dtype=np.float32):
        dtype = np.dtype(dtype)
        if dtype not in (np.dtype(np.float32), np.dtype(np.float64)):
            raise ValueError("expected float32 or float64")
        self.ctrl = np.zeros((nenv, capacity, nu), dtype)
        self.start = np.zeros((nenv, capacity), dtype)
        self.end = np.zeros_like(self.start)
        self.length = np.zeros(nenv, np.intp)
        self.time = np.zeros(nenv, dtype)
        self._undo = [None] * nenv

    def _ids(self, env_ids):
        ids = np.asarray(env_ids)
        if ids.ndim != 1 or (ids.size and ids.dtype.kind not in "iu") or np.unique(ids).size != ids.size:
            raise ValueError("expected distinct integer environment IDs")
        if np.any(ids < 0) or np.any(ids >= self.time.size):
            raise IndexError("environment ID outside batch")
        return ids.astype(np.intp, copy=False)

    def reset(self, env_ids):
        """Discard the entire episode and its undo record for these rows."""
        ids = self._ids(env_ids)
        self.time[ids] = self.length[ids] = 0
        self.start[ids] = self.end[ids] = self.ctrl[ids] = 0
        for env in ids:
            self._undo[env] = None

    def replace(self, env_ids, start, ctrl, durations):
        """Splice (rows, steps, nu) controls at absolute start times (rows,).

        Positive durations (rows, steps) form contiguous half-open intervals.
        Split a straddling interval at the cut; allow gaps after the old end.
        Zero steps cancels the suffix. Validate the entire edit before writing.
        """
        ids = self._ids(env_ids)
        cut = np.asarray(start, dtype=self.time.dtype)
        spans = np.asarray(durations, dtype=self.time.dtype)
        values = np.asarray(ctrl)
        if cut.shape != ids.shape or not np.isfinite(cut).all() or np.any(cut < self.time[ids]):
            raise ValueError("start must be finite and not precede execution")
        if spans.ndim != 2 or spans.shape[0] != ids.size or np.any(spans <= 0):
            raise ValueError("expected positive durations per row and step")
        if values.shape != (*spans.shape, self.ctrl.shape[2]) or values.dtype != self.ctrl.dtype:
            raise ValueError("ctrl shape or precision mismatch")
        if not np.isfinite(values).all():
            raise ValueError("nonfinite control")
        with np.errstate(over="ignore"):
            edges = np.cumsum(np.column_stack((cut, spans)), axis=1)
        if not np.isfinite(edges).all() or np.any(edges[:, 1:] <= edges[:, :-1]):
            raise ValueError("interval endpoints must be finite and strictly increasing")

        capacity = self.start.shape[1]
        used = np.arange(capacity) < self.length[ids, None]
        keep = np.sum(used & (self.start[ids] < cut[:, None]), axis=1)
        lengths = keep + spans.shape[1]
        if np.any(lengths > capacity):
            raise ValueError("episode timeline exceeds capacity")
        values = values.copy()
        for row, env in enumerate(ids):
            first, stop = keep[row], lengths[row]
            self._undo[env] = (
                edges[row, 0], self.length[env], self.start[env].copy(), self.end[env].copy(), self.ctrl[env].copy()
            )
            if first:
                self.end[env, first - 1] = min(self.end[env, first - 1], edges[row, 0])
            self.start[env, first:stop] = edges[row, :-1]
            self.end[env, first:stop] = edges[row, 1:]
            self.ctrl[env, first:stop] = values[row]
            self.start[env, stop:] = self.end[env, stop:] = self.ctrl[env, stop:] = 0
            self.length[env] = stop

    def cancel(self, env_ids):
        """Remove all unexecuted controls, including the rest of the current one."""
        ids = self._ids(env_ids)
        self.replace(ids, self.time[ids], self.ctrl[ids, :0], self.start[ids, :0])

    def undo(self, env_ids):
        """Undo the last edit per row only while its cut has not been passed."""
        ids = self._ids(env_ids)
        for env in ids:
            record = self._undo[env]
            if record is None or record[0] < self.time[env]:
                raise ValueError("no unexecuted edit to undo")
        for env in ids:
            _, self.length[env], self.start[env], self.end[env], self.ctrl[env] = self._undo[env]
            self._undo[env] = None


def view_action_chunks(chunks, time) -> ActionView:
    """Advance each clock to an absolute time and return independent snapshots.

    completed counts intervals ending at or before time. Outside an interval
    index is -1 and ctrl, remaining and fractional segment progress are zero.
    """
    now = np.asarray(time, dtype=chunks.time.dtype)
    if now.shape != chunks.time.shape or not np.isfinite(now).all() or np.any(now < chunks.time):
        raise ValueError("expected one finite nondecreasing time per environment")
    used = np.arange(chunks.start.shape[1]) < chunks.length[:, None]
    completed = np.sum(used & (chunks.end <= now[:, None]), axis=1)
    rows = np.flatnonzero(completed < chunks.length)
    rows = rows[chunks.start[rows, completed[rows]] <= now[rows]]
    slots = completed[rows]
    index = np.full(now.shape, -1, np.intp)
    index[rows] = slots
    ctrl = np.zeros((now.size, chunks.ctrl.shape[2]), chunks.ctrl.dtype)
    ctrl[rows] = chunks.ctrl[rows, slots]
    remaining = np.zeros_like(now)
    progress = np.zeros_like(now)
    begin, end = chunks.start[rows, slots], chunks.end[rows, slots]
    remaining[rows] = end - now[rows]
    progress[rows] = (now[rows] - begin) / (end - begin)
    chunks.time[:] = now
    return ActionView(ctrl, index >= 0, index, completed, remaining, progress)
