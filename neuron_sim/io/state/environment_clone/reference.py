"""Atomic cloning within a host Data batch."""

from typing import NamedTuple

import numpy as np

from neuron_sim.io.randomization.env_random_stream.reference import _unsigned
from neuron_sim.io.state.state_branch.reference import _ids
from neuron_sim.types import Data


class CloneResult(NamedTuple):
    data: Data
    env_ids: np.ndarray
    generation: np.ndarray
    counts: np.ndarray
    written: np.ndarray


def _arrays(data):
    if not isinstance(data, Data):
        raise TypeError("expected Data")
    return {name: value for name, value in vars(data).items() if name not in ("nenv", "dtype")}


def environment_clone(data, src_ids, dst_ids, *, env_ids, generation, counts, inherit=(), template=None, reset=()):
    """Return private state and a destination mask, leaving both input batches intact.

    Map row indices in parallel. Inherit named fields from old sources, reset
    named fields from the corresponding destination rows of a layout-matched
    template, and preserve all others. A one-row template is shared.
    Stable stream IDs stay with rows. Each destination (even a self-copy)
    starts its next generation at count zero, for use with env_random_stream.
    """
    old = _arrays(data)
    src = _ids(src_ids, data.nenv)
    dst = _ids(dst_ids, data.nenv)
    if src.size != dst.size or np.unique(dst).size != dst.size:
        raise ValueError("each source requires one distinct destination")
    if isinstance(inherit, str) or isinstance(reset, str):
        raise ValueError("expected collections of field names")
    inherit, reset = tuple(inherit), tuple(reset)
    names = inherit + reset
    if any(not isinstance(name, str) or name not in old for name in names) or len(set(names)) != len(names):
        raise ValueError("field policies require distinct known fields")
    if reset and template is None:
        raise ValueError("reset requires a template")
    if template is not None:
        initial = _arrays(template)
        if template.nenv not in (1, data.nenv) or template.dtype != data.dtype or initial.keys() != old.keys():
            raise ValueError("incompatible template layout")
        for name, value in old.items():
            other = initial[name]
            if value.dtype != other.dtype or value.shape[1:] != other.shape[1:]:
                raise ValueError(f"incompatible template field: {name}")

    shape = (data.nenv,)
    identities = _unsigned(env_ids, shape, np.uint32, "env_ids")
    episodes = _unsigned(generation, shape, np.uint32, "generation")
    positions = _unsigned(counts, shape, np.uint64, "counts")
    if np.unique(identities).size != data.nenv:
        raise ValueError("stable environment IDs must be unique")
    if np.any(episodes[dst] == np.iinfo(np.uint32).max):
        raise OverflowError("generation would reuse a stream address")

    arrays = {name: value.copy() for name, value in old.items()}
    for name in inherit:
        arrays[name][dst] = old[name][src]
    for name in reset:
        arrays[name][dst] = initial[name][0 if template.nenv == 1 else dst]
    written = np.zeros(shape, dtype=bool)
    written[dst] = True
    episodes = episodes.copy()
    positions = positions.copy()
    episodes[dst] += 1
    positions[dst] = 0
    return CloneResult(data.replace(**arrays), identities.copy(), episodes, positions, written)
