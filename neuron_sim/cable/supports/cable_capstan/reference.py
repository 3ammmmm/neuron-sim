"""Quasistatic capstan with two tension-only linear springs."""

from typing import NamedTuple

import numpy as np

from neuron_sim.cable.core.cable_bending_geometry.reference import _normalize


class CableCapstan(NamedTuple):
    valid: np.ndarray
    angle: np.ndarray
    arc_length: np.ndarray
    ratio_limit: np.ndarray
    sliding: np.ndarray
    transfer: np.ndarray
    rest_length: np.ndarray
    slip: np.ndarray
    tension: np.ndarray
    force: np.ndarray
    reaction: np.ndarray


def run(direction, axis, radius, winding, friction, length, rest_length, stiffness, slip=0) -> CableCapstan:
    """Advance a prescribed wrap, passing rest_length and signed slip to the next call.

    direction (nenv, ..., 2, 3) follows the cable into and out of the guide.
    Winding ±1 selects the right/left-handed sweep about axis, with no extra
    turns. Projected tangents determine angle; full tangents carry force.
    Side pairs length (current elastic path, already including any arc share),
    rest_length and stiffness broadcast to (nenv, ..., 2). Guide scalars and
    slip broadcast to (nenv, ...). Positive transfer feeds side 1 from side 0.
    force acts on the remote endpoints; reaction balances the load on the guide.
    Degenerate geometry freezes history and transmits no load.
    """
    if direction.ndim < 3 or direction.shape[-2:] != (2, 3) or direction.dtype not in (np.float32, np.float64):
        raise ValueError('expected float32 or float64 directions (nenv, ..., 2, 3)')
    dtype = direction.dtype
    shape = direction.shape[:-2]

    def field(value, tail=()):
        array = np.broadcast_to(np.asarray(value, dtype=dtype), shape + tail)
        if not np.isfinite(array).all():
            raise ValueError('expected finite capstan inputs')
        return array

    radius, winding, friction, slip = map(field, (radius, winding, friction, slip))
    length, rest, stiffness = (field(value, (2,)) for value in (length, rest_length, stiffness))
    if np.any((radius <= 0) | (abs(winding) != 1) | (friction < 0)):
        raise ValueError('expected positive radius, winding ±1 and nonnegative friction')
    if np.any((length < 0) | (rest < 0) | (stiffness <= 0)) or not np.isfinite(direction).all():
        raise ValueError('expected nonnegative lengths, positive stiffness and finite directions')

    _, normal = _normalize(field(axis, (3,)))
    _, tangent = _normalize(direction)
    magnitude, radial = _normalize(np.cross(normal[..., None, :], tangent))
    cutoff = 4 * np.finfo(dtype).eps
    valid = (magnitude > cutoff).all(axis=-1)
    start, end = radial[..., 0, :], radial[..., 1, :]
    sine = winding * np.sum(normal * np.cross(start, end), axis=-1)
    cosine = np.sum(start * end, axis=-1)
    turn = np.arctan2(np.where(abs(sine) <= cutoff, 0, sine), cosine)
    angle = np.where(valid, np.where(turn < 0, turn + 2 * np.pi, turn), 0)
    with np.errstate(over='ignore'):
        limit = np.exp(friction * angle)

    extension = np.where(valid[..., None], length - rest, 0)
    trial = stiffness * np.maximum(extension, 0)
    tight = trial[..., 1] > trial[..., 0]
    high = trial.max(axis=-1)
    low = trial.min(axis=-1)
    sliding = (high / limit > low) | ((high > 0) & (low == 0))
    first, second = stiffness[..., 0], stiffness[..., 1]
    stiff_high = np.where(tight, second, first)
    stiff_low = np.where(tight, first, second)
    total = np.maximum(extension.sum(axis=-1), 0)
    high_extension = total / (1 + (stiff_high / stiff_low) / limit)
    feed = np.where(tight, extension[..., 1], extension[..., 0]) - high_extension
    transfer = np.where(sliding, np.where(tight, feed, -feed), 0)
    updated = rest + np.stack((-transfer, transfer), axis=-1)
    if np.any(updated < 0):
        raise ValueError('insufficient material on the paying side for capstan equilibrium')

    loaded = stiff_high * high_extension
    boundary = np.stack((np.where(tight, loaded / limit, loaded), np.where(tight, loaded, loaded / limit)), axis=-1)
    tension = np.where(sliding[..., None], boundary, trial)
    force = tangent * (tension * np.array([1, -1], dtype=dtype))[..., None]
    return CableCapstan(valid, angle, radius * angle, limit, sliding, transfer, updated,
                        slip + transfer, tension, force, force.sum(axis=-2))
