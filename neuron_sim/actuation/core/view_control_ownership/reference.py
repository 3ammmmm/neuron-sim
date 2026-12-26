"""Batched control leases with sparse, simultaneous command delivery."""

from typing import NamedTuple

import numpy as np


class ControlCommand(NamedTuple):
    env_id: int
    group: int
    source: int
    generation: int
    sequence: int
    priority: int
    expires: int
    ctrl: np.ndarray


class OwnershipResult(NamedTuple):
    ctrl: np.ndarray
    source: np.ndarray
    priority: np.ndarray
    expires: np.ndarray
    generation: np.ndarray
    reason: tuple[str, ...]


def _integer(value):
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)):
        raise TypeError("expected an integer")
    if not -(1 << 63) <= int(value) < (1 << 63):
        raise ValueError("expected int64 range")
    return int(value)


class ControlOwnership:
    """One lease per (environment, group), with fixed source IDs in [0, nsource).

    safe_ctrl is a float32/64 (nenv, ngroup, ...) batch. A command supplies
    one matching group payload. Idle groups return safe_ctrl, source -1 and
    zero priority and expiry. Generation starts at zero.
    """

    def __init__(self, safe_ctrl, nsource):
        if safe_ctrl.ndim < 2 or safe_ctrl.dtype not in (np.float32, np.float64):
            raise ValueError("expected a float32 or float64 batch of control groups")
        if not np.isfinite(safe_ctrl).all() or _integer(nsource) < 1:
            raise ValueError("expected finite safe controls and positive source count")
        shape = safe_ctrl.shape[:2]
        self._safe = safe_ctrl.copy()
        self._ctrl = safe_ctrl.copy()
        self._source = np.full(shape, -1, np.int64)
        self._priority = np.zeros(shape, np.int64)
        self._expires = np.zeros(shape, np.int64)
        self._sequence = np.full((*shape, nsource), -1, np.int64)
        self._generation = np.zeros(shape[0], np.int64)
        self._now = np.zeros(shape[0], np.int64)

    def _command(self, command):
        env, group, source, generation, sequence, priority, expires = map(_integer, command[:-1])
        if any(not 0 <= idx < size for idx, size in zip((env, group, source), self._sequence.shape, strict=True)):
            raise IndexError("command address out of range")
        if min(generation, sequence, expires) < 0:
            raise ValueError("negative generation, sequence or expiry")
        ctrl = np.asarray(command[-1])
        if ctrl.shape != self._safe.shape[2:] or ctrl.dtype != self._safe.dtype or not np.isfinite(ctrl).all():
            raise ValueError("expected a finite group control matching safe_ctrl")
        return ControlCommand(env, group, source, generation, sequence, priority, expires, ctrl)

    def step(self, now, commands=(), *, reset_ids=()):
        """Advance nonnegative integer ticks (scalar or per environment).

        Reset first: increment generation, forget sequences and leases, allow
        clock restart. Expiry is exclusive. Wrong-generation and expired
        packets never advance history. Only the greatest strictly new sequence
        per source competes (first copy wins); even losing bids consume their
        sequence. Losing or displaced commands are never queued.

        A fresh owner bid replaces its terms. Highest priority wins, then the
        live owner, then lowest source ID. Return snapshots and one reason per
        input in order: generation, expired, stale, lower_priority, tie or accepted.
        """
        ids = np.asarray(reset_ids)
        if ids.ndim != 1 or (ids.size and ids.dtype.kind not in 'iu') or np.unique(ids).size != ids.size:
            raise ValueError("expected distinct integer reset IDs")
        if np.any(ids < 0) or np.any(ids >= self._now.size):
            raise IndexError("reset ID out of range")
        ids = ids.astype(np.intp)
        now = np.asarray(now)
        if now.shape not in ((), self._now.shape) or now.dtype.kind != 'i' or np.any(now < 0):
            raise ValueError("expected nonnegative signed integer ticks")
        now = np.broadcast_to(now, self._now.shape)
        backward = now < self._now
        backward[ids] = False
        if backward.any():
            raise ValueError("time moved backwards within an episode")
        if np.any(self._generation[ids] == np.iinfo(np.int64).max):
            raise OverflowError("generation exhausted")
        batch = [self._command(command) for command in commands]

        self._now[:] = now
        self._generation[ids] += 1
        self._sequence[ids] = -1
        release = self._expires <= now[:, None]
        release[ids] = True
        self._ctrl[release] = self._safe[release]
        self._source[release] = -1
        self._priority[release] = self._expires[release] = 0

        reasons = ['stale'] * len(batch)
        bids = {}
        for pos, cmd in enumerate(batch):
            key = cmd[:3]
            if cmd.generation != self._generation[cmd.env_id]:
                reasons[pos] = 'generation'
            elif cmd.expires <= now[cmd.env_id]:
                reasons[pos] = 'expired'
            elif cmd.sequence > self._sequence[key]:
                self._sequence[key] = cmd.sequence
                bids.setdefault(cmd[:2], {})[cmd.source] = pos

        for cell, entries in bids.items():
            owner = self._source[cell]
            priorities = {src: batch[pos].priority for src, pos in entries.items()}
            if owner != -1:
                priorities.setdefault(owner, int(self._priority[cell]))
            winner = max(priorities, key=lambda src: (priorities[src], src == owner, -src))
            for src, pos in entries.items():
                if src != winner:
                    reasons[pos] = 'tie' if priorities[src] == priorities[winner] else 'lower_priority'
                    continue
                reasons[pos] = 'accepted'
                self._source[cell] = src
                self._priority[cell] = batch[pos].priority
                self._expires[cell] = batch[pos].expires
                self._ctrl[cell] = batch[pos].ctrl

        return OwnershipResult(self._ctrl.copy(), self._source.copy(), self._priority.copy(),
                               self._expires.copy(), self._generation.copy(), tuple(reasons))
