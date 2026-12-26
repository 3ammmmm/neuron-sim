"""Reduce probe loads, never private body updates or previously committed history."""

from itertools import pairwise

import numpy as np

from neuron_sim.coupling.exchange.coupling_wrench_merge.static import BINDING, Merge, Source

__all__ = ['BINDING', 'from_exchange', 'run']


def from_exchange(family, exchange, source_id, body_id, active, start, end, *, point=None):
    """Select just the per-sample/link path. IDs and target slots are explicit.

    Supply the SPH boundary_valid or MPM enabled mask, or a link selection
    intersected here with solved connectivity. For PBD supply world anchors
    immediately before each projection (E,rounds,S,3), not final rigid_anchor.
    """
    moment = None
    if family == 'sph':
        point, reaction = exchange.boundary_pos, exchange.reaction
    elif family == 'mpm':
        active = active & exchange.enabled
        point, reaction = exchange.point, exchange.reaction
    elif family in ('fem', 'cloth'):
        active = active & (exchange.active_id >= 0)
        point = exchange.anchor_position if family == 'fem' else exchange.target_position
        reaction = -exchange.point_force
    elif family == 'cable':
        active = active & exchange.active
        point, reaction = exchange.anchor_position, -exchange.point_force
    elif family == 'pbd':
        delta = exchange.delta_multiplier
        if point is None or point.shape != delta.shape or point.dtype != delta.dtype:
            raise ValueError('expected pre-projection points matching delta_multiplier')
        solved = ~exchange.no_response & (active & exchange.active)[:, None, :]
        active = solved.any(axis=1)
        change = np.where(solved[..., None], -delta, 0)
        anchors = np.where(solved[..., None], point, 0)
        point = np.zeros_like(exchange.multiplier)
        if delta.shape[1]:
            env, slot = np.nonzero(active)
            point[env, slot] = anchors[env, solved.argmax(axis=1)[env, slot], slot]
        reaction = change.sum(axis=1)
        moment = np.cross(anchors - point[:, None], change).sum(axis=1)
    else:
        raise ValueError('unknown exchange family')
    return Source(family, source_id, body_id, active, start, end, point, reaction, moment)


def _time(value, dtype, shape):
    time = np.asarray(value, dtype=dtype)
    if time.ndim == 1 and len(shape) == 2:
        time = time[:, None]
    return np.broadcast_to(time, shape)


def run(xipos, fixed, step_start, step_end, sources) -> Merge:
    """Merge half-open subintervals within one step; return fresh loads, not state.

    xipos (E,B,3) is the common world COM snapshot, fixed is (E,B).
    Times are scalar, (E,) or, for sources, (E,S). The same family and ID
    may recur in an environment only on disjoint intervals. Inactive padding
    is ignored. source_valid concatenates blocks in input order. Apply either
    xfrc_applied (force then torque) or the separate loads once, never both.
    Fixed loads are retained with opposite support diagnostics.
    """
    nenv, nbody, width = xipos.shape
    dtype = xipos.dtype
    if width != 3 or dtype not in (np.float32, np.float64) or fixed.shape != (nenv, nbody) or fixed.dtype != bool:
        raise ValueError('expected real COM vectors and boolean fixed mask')
    begin = _time(step_start, dtype, (nenv,))
    finish = _time(step_end, dtype, (nenv,))
    dt = finish - begin
    if not np.all(np.isfinite(dt) & (dt > 0)):
        raise ValueError('invalid step interval')
    linear = np.zeros_like(xipos)
    angular = np.zeros_like(xipos)
    intervals = {}
    masks = []
    for source in sources:
        family, ids, bodies, active, start, end, point, reaction, moment = source
        if family not in ('sph', 'mpm', 'fem', 'cloth', 'cable', 'pbd'):
            raise ValueError('unknown exchange family')
        if active.ndim != 2 or len(active) != nenv or active.dtype != bool:
            raise ValueError('invalid source mask')
        if any(field.shape != active.shape or field.dtype.kind not in 'iu' for field in (ids, bodies)):
            raise ValueError('expected integer source and target slots')
        vectors = (point, reaction) if moment is None else (point, reaction, moment)
        if any(field.shape != (*active.shape, 3) or field.dtype != dtype for field in vectors):
            raise ValueError('invalid source vector layout')
        masks.append(active)
        env, slot = np.nonzero(active)
        target = bodies[env, slot]
        if np.any((target < 0) | (target >= nbody)) or np.any(ids[active] < 0):
            raise ValueError('invalid active identity or target')
        left = _time(start, dtype, active.shape)[active]
        right = _time(end, dtype, active.shape)[active]
        if not np.all((begin[env] <= left) & (left < right) & (right <= finish[env])):
            raise ValueError('invalid source interval')
        if not np.isfinite(xipos[env, target]).all() or not all(np.isfinite(field[active]).all() for field in vectors):
            raise ValueError('nonfinite active wrench')
        for row, identity, lo, hi in zip(env, ids[active], left, right, strict=True):
            intervals.setdefault((row, family, int(identity)), []).append((lo, hi))
        duration = (right - left)[:, None]
        scale = duration
        if family == 'mpm':
            scale = 1
        elif family == 'pbd':
            scale = 1 / duration
        impulse = reaction[active] * scale
        spin = np.cross(point[active] - xipos[env, target], impulse)
        if moment is not None:
            spin += moment[active] * scale
        np.add.at(linear, (env, target), impulse)
        np.add.at(angular, (env, target), spin)
    for spans in intervals.values():
        if len(spans) > 1 and any(previous[1] > current[0] for previous, current in pairwise(sorted(spans))):
            raise ValueError('overlapping contributions from one source')
    force = linear / dt[:, None, None]
    torque = angular / dt[:, None, None]
    valid = np.concatenate(masks, axis=1) if masks else np.zeros((nenv, 0), bool)
    return Merge(linear, angular, np.where(fixed[..., None], -linear, 0), np.where(fixed[..., None], -angular, 0),
                 force, torque, np.concatenate((force, torque), axis=-1), valid)
