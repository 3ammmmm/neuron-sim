"""Batched sensor outages and priority routing with replayable random draws."""

from typing import NamedTuple

import numpy as np

from neuron_sim.io.randomization.env_random_stream.reference import env_random_stream

AVAILABLE, FAILED, RECOVERING = range(3)


class AvailabilityState(NamedTuple):
    phase: np.ndarray
    remaining: np.ndarray
    counts: np.ndarray
    source: np.ndarray


class AvailabilityResult(NamedTuple):
    observation: np.ndarray
    source: np.ndarray
    valid: np.ndarray
    switched: np.ndarray
    duration: np.ndarray
    state: AvailabilityState


def sensor_availability(observation, groups, priority, probability, bounds, recovery, *,
                        seed, env_ids, episodes, channel, state=None, reset=None):
    """Advance one frame without mutating inputs. Pass result.state back next frame.

    groups[C] maps observation[E,C] to G groups. Each priority[O,K] row
    lists physical channels, primary first. First available finite reading
    wins; no source gives -1, false and zero. switched compares to the last
    source (primary initially). Reset rows restart before sampling; supply
    their new episode IDs to change streams.

    Each frame consumes two random-stream words per group in index order, even
    during outages. Unit draw < probability[G] starts a failure; map the
    second word into inclusive integer bounds[G,2]. duration[E,G] records
    new failures only. Phase and remaining[E,G] include the current frame:
    failure lasts duration frames, followed by recovery[G] unavailable
    frames and one guaranteed available frame before another trial.
    """
    if observation.ndim != 2 or observation.dtype not in (np.float32, np.float64):
        raise ValueError("expected float32 or float64 observation matrix")
    nenv, width = observation.shape
    groups, priority, bounds, recovery = map(np.asarray, (groups, priority, bounds, recovery))
    probability = np.asarray(probability, dtype=observation.dtype)
    size = probability.size
    if probability.ndim != 1 or not np.all((0 <= probability) & (probability <= 1)):
        raise ValueError("expected one probability in [0,1] per group")
    if any(field.dtype.kind not in 'iu' for field in (groups, priority, bounds, recovery)):
        raise ValueError("expected integer indices and frame lengths")
    if groups.shape != (width,) or np.any(groups < 0) or np.any(groups >= size):
        raise ValueError("expected a valid group per channel")
    if priority.ndim != 2 or not priority.shape[1] or np.any(priority < 0) or np.any(priority >= width):
        raise ValueError("expected ordered channel indices per output")
    if (bounds.shape != (size, 2) or np.any(bounds < 1) or np.any(bounds > 2**32)
            or np.any(bounds[:, 0] > bounds[:, 1])):
        raise ValueError("expected ordered failure bounds in [1, 2**32]")
    if recovery.shape != (size,) or np.any(recovery < 0) or np.any(recovery > 2**32):
        raise ValueError("expected recovery lengths in [0, 2**32]")
    reset = np.zeros(nenv, bool) if reset is None else np.asarray(reset)
    if reset.shape != (nenv,) or reset.dtype != np.bool_ or np.shape(env_ids) != (nenv,):
        raise ValueError("expected one reset bit and ID per environment")

    shape = (nenv, size)
    primary = np.broadcast_to(priority[:, 0].astype(np.intp), (nenv, len(priority)))
    if state is None:
        state = AvailabilityState(np.zeros(shape, np.int8), np.zeros(shape, np.int64),
                                  np.zeros(nenv, np.uint64), primary)
    if any(field.shape != expected or field.dtype != dtype for field, expected, dtype in (
        (state.phase, shape, np.int8), (state.remaining, shape, np.int64),
        (state.counts, (nenv,), np.uint64), (state.source, primary.shape, np.intp),
    )):
        raise ValueError("incompatible availability state")
    phase, remaining, counts, previous = (field.copy() for field in state)
    phase[reset] = AVAILABLE
    remaining[reset] = 0
    counts[reset] = 0
    previous[reset] = primary[reset]
    words, unit, counts = env_random_stream(seed, env_ids, episodes, channel, counts,
                                            size=2 * size, dtype=observation.dtype)
    start = (phase == AVAILABLE) & (unit[:, ::2] < probability)
    low, high = bounds.astype(np.uint64).T
    offset = (words[:, 1::2].astype(np.uint64) * (high - low + 1)) >> 32
    duration = np.where(start, low + offset, 0).astype(np.int64)

    remaining[phase != AVAILABLE] -= 1
    waiting = (phase == FAILED) & (remaining == 0) & (recovery > 0)
    phase[waiting] = RECOVERING
    np.copyto(remaining, recovery.astype(np.int64), where=waiting)
    phase[remaining == 0] = AVAILABLE
    phase[start] = FAILED
    remaining[start] = duration[start]

    usable = (phase[:, groups] == AVAILABLE) & np.isfinite(observation)
    candidates = usable[:, priority]
    valid = candidates.any(axis=2)
    source = np.full(primary.shape, -1, np.intp)
    rows, outputs = np.nonzero(valid)
    source[rows, outputs] = priority[outputs, candidates.argmax(axis=2)[rows, outputs]]
    reading = np.zeros(primary.shape, observation.dtype)
    reading[rows, outputs] = observation[rows, source[rows, outputs]]
    next_state = AvailabilityState(phase, remaining, counts, source)
    return AvailabilityResult(reading, source, valid, source != previous, duration, next_state)
