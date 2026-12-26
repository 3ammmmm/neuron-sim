"""Plan same-model resharding from metadata, without accessing resident data."""

from collections.abc import Iterable
from dataclasses import dataclass
from operator import index
from typing import Literal

import numpy as np

from neuron_sim.ops.operator import Operator
from neuron_sim.runtime import layout

OPERATOR = Operator(
    name="shard_state_migration",
    summary="Plan which environment state rows are kept, migrated, initialized or released when shards change.",
    reference=(),
    kernel=(),
    static=(),
    host=("Shard", "Slot", "Transfer", "MigrationPlan", "plan_migration"),
    device_entry=None,
    status="reference",
    internal=False,
)


@dataclass(frozen=True)
class Shard:
    """Explicit (global env_id, local row) pairs for the unpadded prefix of a core."""

    core: int
    nenv: int
    rows: Iterable[tuple[int, int]]


@dataclass(frozen=True)
class Slot:
    core: int
    local: int


@dataclass(frozen=True)
class Transfer:
    env_id: int
    action: Literal["keep", "migrate", "initialize", "release"]
    source: Slot | None
    target: Slot | None


@dataclass(frozen=True)
class MigrationPlan:
    """All transfers cover every field. Sources and targets are separate snapshots.

    This is not an in-place execution order: preserve old rows until all reads
    finish, including cycles and slots reused by new or reset environments.
    """

    fields: tuple[str, ...]
    transfers: tuple[Transfer, ...]


def _number(value, name):
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
        raise TypeError(f"{name} must be an integer")
    value = index(value)
    if value < 0:
        raise ValueError(f"negative {name}")
    return value


def _locations(shards):
    locations = {}
    cores = set()
    for shard in shards:
        core = _number(shard.core, "core")
        if core in cores:
            raise ValueError(f"duplicate core {core}")
        cores.add(core)
        count = _number(shard.nenv, "nenv")
        occupied = set()
        for env_id, local in shard.rows:
            env_id = _number(env_id, "env_id")
            local = _number(local, "local")
            if local >= count:
                raise ValueError(f"padding or out-of-range slot {core}:{local}")
            if local in occupied:
                raise ValueError(f"duplicate slot {core}:{local}")
            if env_id in locations:
                raise ValueError(f"duplicate env_id {env_id}")
            occupied.add(local)
            locations[env_id] = Slot(core, local)
        if len(occupied) != count:
            raise ValueError(f"missing live rows on core {core}")
    return locations


def _ids(values, name):
    result = set()
    for value in values:
        env_id = _number(value, name)
        if env_id in result:
            raise ValueError(f"duplicate {name} {env_id}")
        result.add(env_id)
    return result


def plan_migration(
    before: Iterable[Shard], after: Iterable[Shard], *, new_ids: Iterable[int] = (), reset_ids: Iterable[int] = ()
) -> MigrationPlan:
    """Require explicit births; resets discard existing history and use model initialization.

    Removed and reset identities release their old rows. Only layout stage
    'state' persists, not step diagnostics or derived workspace.
    """
    sources = _locations(before)
    targets = _locations(after)
    new = _ids(new_ids, "new_id")
    reset = _ids(reset_ids, "reset_id")
    births = targets.keys() - sources.keys()
    if births - new:
        raise ValueError(f"missing source for env_id {min(births - new)}")
    if new - births:
        raise ValueError("new_ids must name only target-only environments")
    if not reset <= sources.keys() or not reset <= targets.keys():
        raise ValueError("reset_ids must exist in both layouts")

    transfers = []
    for env_id, target in targets.items():
        if env_id in new or env_id in reset:
            transfers.append(Transfer(env_id, "initialize", None, target))
        else:
            source = sources[env_id]
            action = "keep" if source == target else "migrate"
            transfers.append(Transfer(env_id, action, source, target))
    for env_id, source in sources.items():
        if env_id not in targets or env_id in reset:
            transfers.append(Transfer(env_id, "release", source, None))

    fields = tuple(name for name, spec in layout.table(None).items() if spec.stage == "state")
    return MigrationPlan(fields, tuple(transfers))
