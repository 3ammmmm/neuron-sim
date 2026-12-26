"""Weighted reset from a shared bank of complete initial states."""

from typing import NamedTuple

import numpy as np


class BankResetResult(NamedTuple):
    qpos: np.ndarray
    qvel: np.ndarray
    act: np.ndarray
    ring: np.ndarray
    cursor: np.ndarray
    length: np.ndarray
    episode_reward: np.ndarray
    episode_length: np.ndarray
    source: np.ndarray
    slot: np.ndarray
    committed: np.ndarray


class StateBankResult(NamedTuple):
    qpos: np.ndarray
    qvel: np.ndarray
    act: np.ndarray
    valid: np.ndarray
    record_id: np.ndarray
    source: np.ndarray
    committed: np.ndarray


def _requested_rows(nenv, env_ids):
    if env_ids is None:
        return np.arange(nenv)
    rows = np.asarray(env_ids)
    if rows.ndim != 1 or (rows.size and rows.dtype.kind not in "iu"):
        raise TypeError("env_ids must be a one-dimensional integer sequence")
    if np.any(rows < 0) or np.any(rows >= nenv):
        raise IndexError("env_ids outside batch")
    return np.unique(rows.astype(np.intp))


def _draw(mass, samples):
    if not np.all((samples >= 0) & (samples <= 1)):
        raise ValueError("unit samples must be in [0, 1]")
    if not mass.shape[1]:
        return np.full(len(samples), -1, dtype=np.intp)
    with np.errstate(over="ignore"):
        cumulative = np.cumsum(mass, axis=1)
    total = cumulative[:, -1]
    if not np.isfinite(total).all():
        raise ValueError("weight sum overflow")
    target = samples * total
    choice = np.sum(cumulative <= target[:, None], axis=1)
    end = target == total
    choice[end] = np.max(np.where(mass[end] > 0, np.arange(mass.shape[1]), -1), axis=1)
    return choice


def _select(candidates, weights, unit, rows, size):
    ids, mass = candidates[rows], weights[rows]
    if np.any(ids < -1) or np.any(ids >= size):
        raise IndexError("candidate outside bank")
    if not np.isfinite(mass).all() or np.any(mass < 0) or np.any(mass[ids == -1] != 0):
        raise ValueError("expected finite nonnegative weights and zero padding weights")
    slot = np.full(len(unit), -1, dtype=np.intp)
    slot[rows] = _draw(mass, unit[rows])
    committed = slot >= 0
    source = np.full_like(slot, -1)
    source[committed] = candidates[committed, slot[committed]]
    return source, slot, committed


def _state_layout(states, banks):
    qpos, bank_qpos = states[0], banks[0]
    if qpos.ndim != 2 or bank_qpos.ndim != 2 or qpos.dtype not in (np.float32, np.float64):
        raise ValueError("expected float32 or float64 state matrices")
    nenv, size = len(qpos), len(bank_qpos)
    for state, bank in zip(states, banks, strict=True):
        if state.ndim != 2 or len(state) != nenv or bank.shape != (size, state.shape[1]):
            raise ValueError("incompatible state and bank shapes")
        if state.dtype != qpos.dtype or bank.dtype != qpos.dtype:
            raise ValueError("all real arrays must share precision")
    return nenv, size


def _restore(states, banks, source, committed):
    updated = [state.copy() for state in states]
    selected = source[committed]
    for state, bank in zip(updated, banks, strict=True):
        state[committed] = bank[selected]
    return updated


def reset_state_bank(
    qpos, qvel, act, valid, *, bank_qpos, bank_qvel, bank_act, bank_valid,
    record_ids, weights, bank_tags, env_tags, unit, available=None, env_ids=None,
) -> StateBankResult:
    """Draw independently in ascending stable ID order, regardless of bank storage order.

    Integer tags (E,) and (B,) must match exactly. Optional availability (B,)
    gates records; boolean validity (E,...) is payload, not a selection mask.
    Shared weights (B,) and samples (E,) use the state precision. Pass column
    zero of env_random_stream; the closed upper endpoint takes the last positive
    weight. None requests all rows. Missing draws have ID and source row -1.
    """
    states = (qpos, qvel, act)
    banks = (bank_qpos, bank_qvel, bank_act)
    nenv, size = _state_layout(states, banks)
    if (valid.dtype != np.bool_ or bank_valid.dtype != np.bool_ or valid.shape[:1] != (nenv,)
            or bank_valid.shape != (size, *valid.shape[1:])):
        raise ValueError("expected matching boolean validity fields")
    if (record_ids.shape != (size,) or record_ids.dtype.kind not in "iu" or np.any(record_ids < 0)
            or np.any(record_ids > np.iinfo(np.int64).max)):
        raise ValueError("expected nonnegative record IDs fitting int64")
    order = np.argsort(record_ids)
    ordered_ids = record_ids[order]
    if np.any(ordered_ids[1:] == ordered_ids[:-1]):
        raise ValueError("duplicate record ID")
    if (bank_tags.shape != (size,) or env_tags.shape != (nenv,) or bank_tags.dtype.kind not in "iu"
            or env_tags.dtype != bank_tags.dtype):
        raise ValueError("expected matching integer tag vectors")
    if weights.shape != (size,) or unit.shape != (nenv,) or weights.dtype != qpos.dtype or unit.dtype != qpos.dtype:
        raise ValueError("expected weights (B,) and unit (E,) in state precision")
    if not np.isfinite(weights).all() or np.any(weights < 0):
        raise ValueError("expected finite nonnegative weights")
    if available is not None:
        if available.shape != (size,) or available.dtype != np.bool_:
            raise ValueError("expected boolean availability (B,)")
        weights = np.where(available, weights, 0)

    rows = _requested_rows(nenv, env_ids)
    compatible = env_tags[rows, None] == bank_tags[order]
    mass = np.where(compatible, weights[order], 0)
    slots = _draw(mass, unit[rows])
    chosen = slots >= 0
    source = np.full(nenv, -1, dtype=np.intp)
    source[rows[chosen]] = order[slots[chosen]]
    committed = source >= 0
    record_id = np.full(nenv, -1, dtype=np.int64)
    record_id[committed] = record_ids[source[committed]]
    updated = _restore((*states, valid), (*banks, bank_valid), source, committed)
    return StateBankResult(*updated, record_id, source, committed)


def reset_from_bank(
    qpos, qvel, act, *, bank_qpos, bank_qvel, bank_act, candidates, weights, unit,
    ring, cursor, length, episode_reward, episode_length, env_ids=None,
) -> BankResetResult:
    """Return independent state and history copies, with per-environment selection metadata.

    State matrices have E rows and matching bank matrices B rows. All real arrays
    share float32 or float64 precision. Each (E,K) candidate row lists bank IDs
    in draw order, with optional -1 padding of weight zero. Repeats keep separate
    intervals. For unit[E] in [0,1], take the first prefix strictly above unit
    times total in input precision, or the last positive slot at the upper end.

    None requests all environments; repeated env_ids request a row once. Empty
    or zero-mass rows do not commit. Both source and slot are -1 unless committed.
    Only commits clear the (E,capacity,width) ring, next cursor, valid length and
    episode totals. Unrequested candidate, weight and sample values are ignored.
    """
    states = (qpos, qvel, act)
    banks = (bank_qpos, bank_qvel, bank_act)
    nenv, size = _state_layout(states, banks)
    if any(array.dtype != qpos.dtype for array in (ring, episode_reward, weights, unit)):
        raise ValueError("all real arrays must share precision")
    if candidates.ndim != 2 or len(candidates) != nenv or candidates.dtype.kind not in "iu":
        raise ValueError("expected integer candidates of shape (E,K)")
    if weights.shape != candidates.shape or unit.shape != (nenv,) or episode_reward.shape != (nenv,):
        raise ValueError("expected weights (E,K), unit and episode_reward (E,)")
    if ring.ndim != 3 or len(ring) != nenv or not ring.shape[1]:
        raise ValueError("expected ring (E,capacity,width) with positive capacity")
    for values in (cursor, length, episode_length):
        if values.shape != (nenv,) or values.dtype.kind not in "iu" or np.any(values < 0):
            raise ValueError("expected nonnegative integer history vectors")
    if np.any(cursor >= ring.shape[1]) or np.any(length > ring.shape[1]):
        raise ValueError("history outside ring bounds")

    rows = _requested_rows(nenv, env_ids)
    source, slot, committed = _select(candidates, weights, unit, rows, size)
    updated = _restore(states, banks, source, committed)
    history = [array.copy() for array in (ring, cursor, length, episode_reward, episode_length)]
    for array in history:
        array[committed] = 0
    return BankResetResult(*updated, *history, source, slot, committed)
