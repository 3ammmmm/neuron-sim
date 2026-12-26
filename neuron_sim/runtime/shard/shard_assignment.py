"""Static placement of logical environment batches, independent of device discovery.

Reach it by name: ``ns.ops.locate("shard_assignment", "host")`` holds ``Shard`` and ``assign_shards``.
``assign_shards`` builds the ``shards`` argument of ``sim.tool("render_extension_shard_layout", shards=...)``::

    shards = ns.ops.locate("shard_assignment", "host").assign_shards(sim.nenv, core_ids, batch_widths)
"""

from bisect import bisect_left
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from numbers import Integral

import numpy as np

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="shard_assignment",
    summary="Assign the rows of a logical environment batch to launches on ascending cores.",
    reference=(),
    kernel=(),
    static=(),
    host=("Shard", "assign_shards"),
    device_entry=None,
    status="reference",
    internal=False,
)


@dataclass(frozen=True, slots=True)
class Shard:
    """One launch. Only env_ids are valid; batch_width includes any padding."""

    core_id: int
    batch_width: int
    env_ids: tuple[int, ...]


def _integer(value, name):
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, Integral):
        raise TypeError(f"{name} must be an integer")
    if value < 0:
        raise ValueError(f"{name} must be nonnegative")
    return int(value)


def _unique(values, name):
    if isinstance(values, (str, bytes)) or (isinstance(values, np.ndarray) and values.ndim != 1):
        raise TypeError(f"{name} must be a one-dimensional collection of integers")
    result = tuple(_integer(value, name) for value in values)
    if len(set(result)) != len(result):
        raise ValueError(f"duplicate entry in {name}")
    return result


def assign_shards(
    nenv: int,
    core_ids: Iterable[int],
    batch_widths: Iterable[int],
    *,
    env_ids: Sequence[int] | np.ndarray | None = None,
) -> tuple[Shard, ...]:
    """Assign all rows of a batch or an ordered, distinct subset of its rows.

    Use the largest legal width for full batches and the smallest fitting width
    for the tail. Widths count physical rows, not groups of 128. Cycle through
    ascending logical core IDs; cores without work receive no placeholder.
    """
    nenv = _integer(nenv, "nenv")
    if env_ids is None:
        requested = range(nenv)
    else:
        if not isinstance(env_ids, (Sequence, np.ndarray)):
            raise TypeError("env_ids must be an ordered sequence")
        requested = _unique(env_ids, "env_ids")
        if any(identity >= nenv for identity in requested):
            raise IndexError("env_ids out of range")

    cores = sorted(_unique(core_ids, "core_ids"))
    widths = sorted(_unique(batch_widths, "batch_widths"))
    if widths and widths[0] == 0:
        raise ValueError("batch_widths must be positive")
    if not requested:
        return ()
    if not cores or not widths:
        raise ValueError("nonempty request requires both core_ids and batch_widths")

    shards = []
    capacity = widths[-1]
    for ordinal, start in enumerate(range(0, len(requested), capacity)):
        rows = tuple(requested[start:start + capacity])
        width = capacity if len(rows) == capacity else widths[bisect_left(widths, len(rows))]
        shards.append(Shard(cores[ordinal % len(cores)], width, rows))
    return tuple(shards)
