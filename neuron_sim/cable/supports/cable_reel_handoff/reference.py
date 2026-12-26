"""Material-coordinate sweep and inelastic slider transfer to a moving support."""

from typing import NamedTuple

import numpy as np

from neuron_sim.cable.supports.cable_reel_handoff.static import BINDING as BINDING


class CableReelHandoff(NamedTuple):
    mass_id: np.ndarray
    end: np.ndarray
    held: np.ndarray
    arc_length: np.ndarray
    position: np.ndarray
    velocity: np.ndarray
    interval: np.ndarray
    captured: np.ndarray
    active_time: np.ndarray
    remaining: np.ndarray
    unused_travel: np.ndarray
    cable_reaction: np.ndarray
    received_impulse: np.ndarray
    release_impulse: np.ndarray
    holding_impulse: np.ndarray
    support_reaction: np.ndarray


def run(mass_id, end, held, arc_length, position, velocity, interval, mass, relative_speed, actual_change,
        endpoint_position, endpoint_velocity, cable_force, external_force, dt, release=False, release_arc=None,
        release_position=None, release_velocity=None) -> CableReelHandoff:
    """Advance one uniform sweep. Feed the first seven outputs back as state.

    Unique nonnegative mass_id (env, slider); end 0/1 owns the low/high
    absolute material boundary. interval and signed, already limited length
    changes (positive payout) have shape (env, 2). Split at reversals or
    drive stops. dt is scalar or (env,). The upstream slider supplies a
    constant signed material speed independently of world-space motion.
    A slider may only exit via its assigned end. A closing sweep includes
    equality; a stationary boundary alone does not latch a resting slider.

    World vectors append xyz. Endpoint states (env, 2, 3) give exit position
    and constant velocity. On release from held at entry, explicitly seed
    arc, world position and velocity; payout alone never releases. The two
    forces on the mass are constant while free; external load persists when
    held. Reactions are frame-average loads ON the cable (per slider) and
    supports (per end). Impulses are per slider, on the support, already
    included in support_reaction. remaining is the exit gap; unused_travel
    is inward reel travel while held, not a carry-over drive command.
    """
    arc = np.asarray(arc_length)
    if arc.ndim != 2 or arc.dtype not in (np.float32, np.float64):
        raise ValueError('expected float32 or float64 arc_length (env, slider)')
    shape = arc.shape
    vectors = (*shape, 3)
    ends = (len(arc), 2)

    def field(value, size=shape):
        array = np.broadcast_to(np.asarray(value, dtype=arc.dtype), size)
        if not np.isfinite(array).all():
            raise ValueError('expected finite handoff data')
        return array

    mass_id, end, held, release = (np.broadcast_to(value, shape) for value in (mass_id, end, held, release))
    if mass_id.dtype.kind not in 'iu' or np.any(mass_id < 0) or np.any(np.diff(np.sort(mass_id)) == 0):
        raise ValueError('expected unique nonnegative integer mass IDs per environment')
    if end.dtype.kind not in 'iu' or np.any((end != 0) & (end != 1)):
        raise ValueError('expected end 0 or 1')
    if held.dtype != bool or release.dtype != bool or np.any(release & ~held):
        raise ValueError('expected boolean masks and release only from held')
    mass = field(mass)
    dt = field(dt, (len(arc),))[:, None]
    interval = field(interval, ends)
    change = field(actual_change, ends)
    final = interval + change * np.array([-1, 1], dtype=arc.dtype)
    if np.any(mass <= 0) or np.any(dt < 0) or np.any((dt == 0) & (change != 0)):
        raise ValueError('expected positive mass, nonnegative dt and no travel at zero dt')
    if np.any(interval[:, 0] > interval[:, 1]) or np.any(final[:, 0] > final[:, 1]):
        raise ValueError('crossed material boundaries')
    env = np.arange(len(arc))[:, None]
    support = field(endpoint_position, (*ends, 3))[env, end]
    speed = field(endpoint_velocity, (*ends, 3))[env, end]
    position, velocity, force, external = (field(value, vectors) for value in
                                           (position, velocity, cable_force, external_force))
    entry_velocity = velocity
    if release.any():
        missing = any(value is None for value in (release_arc, release_position, release_velocity))
        if missing or np.any(release & (dt == 0)):
            raise ValueError('release requires arc, position, velocity and positive dt')
        arc = np.where(release, field(release_arc), arc)
        position = np.where(release[..., None], field(release_position, vectors), position)
        velocity = np.where(release[..., None], field(release_velocity, vectors), velocity)

    free = ~held | release
    sign = np.where(end == 0, arc.dtype.type(1), arc.dtype.type(-1))
    gap = sign * (arc - interval[env, end])
    if not np.isfinite(arc).all() or np.any(free & ((arc < interval[:, :1]) | (arc > interval[:, 1:]))):
        raise ValueError('free slider outside material interval')
    drift = field(relative_speed) * dt
    closing = -change[env, end] - sign * drift
    captured = free & (closing > 0) & (closing >= gap)
    held = ~free | captured
    fraction = np.divide(gap, closing, out=(free & (dt > 0)).astype(arc.dtype), where=captured)
    active_time = fraction * dt
    arc = np.where(held, final[env, end], arc + drift)
    if np.any((arc < final[:, :1]) | (arc > final[:, 1:])):
        raise ValueError('slider crossed the unassigned end')
    remaining = sign * (arc - final[env, end])
    unused = (1 - fraction) * np.maximum(-change[env, end], 0)

    duration = active_time[..., None]
    weight = mass[..., None]
    acceleration = (force + external) / weight
    before = velocity + duration * acceleration
    point = position + duration * (velocity + 0.5 * duration * acceleration)
    received = np.where(captured[..., None], weight * (before - speed), 0)
    outgoing = np.where(release[..., None], weight * (entry_velocity - velocity), 0)
    holding = (dt - active_time)[..., None] * external
    holding += np.where((~free & (dt > 0))[..., None], weight * (entry_velocity - speed), 0)
    reaction = np.zeros((*ends, 3), dtype=arc.dtype)
    np.add.at(reaction, (env, end), received + outgoing + holding)
    np.divide(reaction, dt[..., None], out=reaction, where=dt[..., None] > 0)
    fixed = (held & (dt > 0))[..., None]
    return CableReelHandoff(mass_id, end, held, arc, np.where(fixed, support, point), np.where(fixed, speed, before),
                            final, captured, active_time, remaining, unused, -force * fraction[..., None],
                            received, outgoing, holding, reaction)
