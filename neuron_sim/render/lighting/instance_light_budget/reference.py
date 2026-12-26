"""Budgeted direct lights for world-space draw instances."""

from typing import NamedTuple

import numpy as np

from neuron_sim.primitives.vector_math.reference import norm


class LightHistory(NamedTuple):
    instance_id: np.ndarray
    light_id: np.ndarray


class InstanceLightBudget(NamedTuple):
    source: np.ndarray
    light_id: np.ndarray
    strength: np.ndarray
    retained: np.ndarray
    count: np.ndarray
    overflow: np.ndarray
    history: LightHistory


def _cone(delta, extent, direction, angle):
    length = norm(direction)
    axis = direction / np.where(length > 0, length, 1)[..., None]
    axial = np.sum(delta * axis, axis=-1)
    radial = norm(np.cross(delta, axis))
    radians = np.deg2rad(angle)
    sine = np.sin(radians)
    cosine = np.where(angle == 90, 0, np.cos(radians))
    forward = axial * cosine + radial * sine >= 0
    distance = np.where(forward, radial * cosine - axial * sine, norm(delta))
    return (length > 0) & (distance <= norm(extent))


def _ids(values, shape):
    ids = np.broadcast_to(np.asarray(values, np.int32), shape)
    if np.any(ids < 0) or np.any(np.diff(np.sort(ids, axis=-1), axis=-1) == 0):
        raise ValueError('expected unique nonnegative IDs per environment')
    return ids


def _match(instances, lights, previous, reset):
    matched = np.zeros((*instances.shape, lights.shape[1]), bool)
    if previous is None:
        return matched
    old = previous.instance_id
    if (old.ndim != 2 or old.shape[0] != len(instances) or previous.light_id.ndim != 3
            or previous.light_id.shape[:2] != old.shape):
        raise ValueError('incompatible light history')
    for env in np.flatnonzero(~np.broadcast_to(np.asarray(reset, bool), (len(instances),))):
        rows = {identity: row for row, identity in enumerate(instances[env])}
        columns = {identity: col for col, identity in enumerate(lights[env])}
        for identity, selected in zip(old[env], previous.light_id[env], strict=True):
            if identity in rows:
                for light in selected:
                    if light in columns:
                        matched[env, rows[identity], columns[light]] = True
    return matched


def instance_light_budget(world_aabb, instance_id, receive_mask, budget, *, light_id, light_type,
                          light_xpos, light_range, light_intensity, light_mask, light_active=True,
                          light_xdir=None, outer_angle=90, previous=None, retention=0., reset=False):
    """Select lights independently for each (environment, instance) in source order.

    world_aabb (E,I,6) contains center and half sizes in render_visibility
    order. IDs, uint64 receive masks and nonnegative integer budgets broadcast
    to (E,I). Positions and emitted directions are (E,L,3); light attributes
    broadcast to (E,L). Both ID tables use unique nonnegative int32 keys per
    environment. Zero masks disable reception. Precision follows world_aabb.

    Directional lights (1) contribute intensity. Points (2) and spots (0)
    use intensity/(1+d²) within inclusive range, d the nearest box distance.
    Spots additionally test the box's enclosing sphere against the closed
    cone (outer half-angle in degrees); this is conservative, not shading.
    Only active, linked, positive contributions consume budget.

    Pass the last result's history to multiply surviving scores by 1+retention
    for ranking only. Reset (E,) invalidates individual environments. Rank
    descending, then by ascending light ID. Slots (E,I,max(budget)) carry
    current source offsets, IDs, raw strengths and previous membership; tails
    are -1, -1, 0 and False. Overflow counts eligible lights not selected.
    """
    bounds = np.asarray(world_aabb)
    dtype = bounds.dtype
    if bounds.ndim != 3 or bounds.shape[-1] != 6 or dtype not in (np.float32, np.float64):
        raise ValueError('expected floating world_aabb (E,I,6)')
    shape = bounds.shape[:2]
    position = np.asarray(light_xpos, dtype)
    if position.ndim != 3 or position.shape[0] != shape[0] or position.shape[-1] != 3:
        raise ValueError('expected light_xpos (E,L,3)')
    instances = _ids(instance_id, shape)
    lights = _ids(light_id, position.shape[:2])
    limits = np.broadcast_to(budget, shape)
    if limits.dtype.kind not in 'iu' or np.any(limits < 0):
        raise ValueError('expected nonnegative integer budgets')
    if np.any(bounds[..., 3:] < 0) or not np.isfinite(retention) or retention < 0:
        raise ValueError('expected nonnegative extents and retention')

    def field(value, precision=dtype):
        return np.broadcast_to(np.asarray(value, precision), lights.shape)[:, None, :]

    kind = field(light_type, np.int32)
    active = field(light_active, bool)
    radius = field(light_range)
    intensity = field(light_intensity)
    if np.any(active & ~np.isin(kind, (0, 1, 2))):
        raise ValueError('unknown light type')
    if np.any(active & (kind != 1) & ~((radius >= 0) & np.isfinite(radius))):
        raise ValueError('expected finite nonnegative local ranges')
    receive = np.broadcast_to(np.asarray(receive_mask, np.uint64), shape)
    linked = active & ((receive[..., None] & field(light_mask, np.uint64)) != 0)
    delta = bounds[:, :, None, :3] - position[:, None]
    extent = bounds[:, :, None, 3:]
    squared = np.sum(np.maximum(np.abs(delta) - extent, 0) ** 2, axis=-1)
    local = squared <= radius ** 2
    spot = active & (kind == 0)
    if np.any(spot):
        direction = np.asarray(light_xdir, dtype)
        angle = field(outer_angle)
        if direction.shape != position.shape or np.any(spot & ~((0 <= angle) & (angle <= 90))):
            raise ValueError('expected spot directions and half angles in [0,90]')
        local &= ~spot | _cone(delta, extent, direction[:, None], angle)
    raw = np.where(kind == 1, intensity, intensity / (1 + squared))
    eligible = linked & ((kind == 1) | local) & (raw > 0)
    matched = _match(instances, lights, previous, reset)
    score = np.where(eligible, raw, 0) * (1 + matched * dtype.type(retention))
    order = np.lexsort((np.broadcast_to(lights[:, None], score.shape), -score), axis=-1)
    total = eligible.sum(axis=-1, dtype=np.int32)
    count = np.minimum(total, limits).astype(np.int32)
    slots = (*shape, int(limits.max(initial=0)))
    source = np.full(slots, -1, np.int32)
    selected = np.full_like(source, -1)
    strength = np.zeros(slots, dtype)
    retained = np.zeros(slots, bool)
    env, row, slot = np.nonzero(np.arange(slots[-1]) < count[..., None])
    column = order[env, row, slot]
    source[env, row, slot] = column
    selected[env, row, slot] = lights[env, column]
    strength[env, row, slot] = raw[env, row, column]
    retained[env, row, slot] = matched[env, row, column]
    history = LightHistory(instances.copy(), selected.copy())
    return InstanceLightBudget(source, selected, strength, retained, count, total - count, history)
