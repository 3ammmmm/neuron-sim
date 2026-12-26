"""One-dimensional unilateral cable projection with a sliding support."""

from typing import NamedTuple

import numpy as np

from neuron_sim.cable.supports.cable_reel_buffer.static import BINDING as BINDING


class CableReelBuffer(NamedTuple):
    length: np.ndarray
    actual_change: np.ndarray
    unexecuted: np.ndarray
    displacement: np.ndarray
    buffer_speed: np.ndarray
    effective_length: np.ndarray
    effective_change: np.ndarray
    tension: np.ndarray
    work: np.ndarray
    energy_change: np.ndarray
    stop_force: np.ndarray
    support_reaction: np.ndarray
    support_work: np.ndarray
    limit: np.ndarray
    released: np.ndarray
    no_response: np.ndarray


def run(predicted_length, inv_mass, length, speed, min_length, max_length,
        displacement, buffer_speed, mass, stiffness, damping, lower, upper, dt) -> CableReelBuffer:
    """Advance independent spans. Inputs broadcast to predicted_length (nenv, ...).

    predicted_length is the free span before projection, measured from the
    support origin. inv_mass sums the axial inverse masses excluding the slider.
    Positive drum speed pays out. Carry length (not effective_length), displacement
    and buffer_speed forward. Equal stops lock the slider; use both zero to omit it.

    Tension shortens the span by dt² inv_mass T and adds dt² T/m to the
    unconstrained slider prediction before clipping. With fixed span and an
    unreachable target there is no finite projection: report no_response and
    advance the support unloaded. Support reaction acts on the slider; its work
    uses the committed displacement, including on a step that hits a stop.
    unexecuted is signed drum travel, not the change in effective length.
    """
    if predicted_length.ndim < 1 or predicted_length.dtype not in (np.float32, np.float64):
        raise ValueError('expected float32 or float64 predicted_length (nenv, ...)')
    dtype = predicted_length.dtype

    def parameter(value):
        array = np.broadcast_to(np.asarray(value, dtype=dtype), predicted_length.shape)
        if not np.isfinite(array).all():
            raise ValueError('expected finite inputs')
        return array

    (span, inv_mass, length, speed, min_length, max_length, displacement, buffer_speed,
     mass, stiffness, damping, lower, upper, dt) = map(parameter, (
         predicted_length, inv_mass, length, speed, min_length, max_length, displacement,
         buffer_speed, mass, stiffness, damping, lower, upper, dt))
    if np.any((span < 0) | (inv_mass < 0) | (mass <= 0) | (dt <= 0) | (stiffness < 0) | (damping < 0)):
        raise ValueError('expected positive mass and dt, nonnegative lengths, inverse masses and coefficients')
    if np.any((min_length < 0) | (min_length + lower < 0) | (length < min_length) | (length > max_length)):
        raise ValueError('invalid reel length or negative minimum effective length')
    if np.any((displacement < lower) | (displacement > upper)):
        raise ValueError('displacement outside buffer travel')

    command = speed * dt
    reel = np.clip(length + command, min_length, max_length)
    actual = reel - length
    restoring = -stiffness * displacement - damping * buffer_speed
    free = displacement + dt * (buffer_speed + dt * restoring / mass)
    gap = span - reel
    dt2 = dt * dt
    unloaded = np.clip(free, lower, upper)
    no_response = (inv_mass == 0) & ((lower == upper) | (span > reel + upper))
    loaded = (span > reel + unloaded) & ~no_response
    tension = np.maximum(0, gap - free) / (dt2 * (inv_mass + 1 / mass))
    trial = np.where(inv_mass == 0, gap, free + dt2 * tension / mass)
    offset = np.clip(trial, lower, upper)
    limited = (trial <= lower) | (trial >= upper)
    fixed_force = np.divide(np.maximum(0, span - (reel + offset)), dt2 * inv_mass,
                            out=np.zeros_like(span), where=inv_mass > 0)
    tension = np.where(loaded, np.where(limited & (inv_mass > 0), fixed_force, tension), 0)
    offset = np.where(loaded, offset, unloaded)

    drive = tension + restoring
    rate = buffer_speed + dt * drive / mass
    at_lower, at_upper = offset == lower, offset == upper
    stopped = (at_lower & (rate < 0)) | (at_upper & (rate > 0))
    arrest = -mass * buffer_speed / dt
    stop_force = np.where(stopped, arrest - drive, 0)
    reaction = np.where(stopped, arrest - tension, restoring)
    limit = at_upper.astype(np.int8) - at_lower.astype(np.int8)
    released = ((displacement == lower) & ~at_lower) | ((displacement == upper) & ~at_upper)
    travel = offset - displacement
    energy = 0.5 * stiffness * (offset**2 - displacement**2)
    return CableReelBuffer(reel, actual, command - actual, offset, np.where(stopped, 0, rate),
                           reel + offset, actual + travel, tension, -tension * actual, energy,
                           stop_force, reaction, reaction * travel, limit, released, no_response)
