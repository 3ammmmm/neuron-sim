"""Snapshot transfers for the independent maximal-coordinate sleep advance."""

from collections.abc import Iterable
from dataclasses import dataclass

from neuron_sim.ops.operator import Operator
from neuron_sim.runtime import layout, plan
from neuron_sim.solver.sleep import step_sleep
from neuron_sim.runtime.shard.shard_state_migration import Shard, Transfer, plan_migration

OPERATOR = Operator(
    name="sleep_shard_layout",
    summary="Plans snapshot transfers of sleep state fields between environment shards.",
    reference=(),
    kernel=(),
    static=(),
    host=("SleepShardLayout", "plan_sleep_migration"),
    device_entry=None,
    status="reference",
    internal=False,
)


@dataclass(frozen=True)
class SleepShardLayout:
    """Field shapes exclude the environment axis. Body and edge indices stay local."""

    history: tuple[layout.FieldSpec, ...]
    inputs: tuple[layout.FieldSpec, ...]
    events: tuple[layout.FieldSpec, ...]
    masks: tuple[layout.FieldSpec, ...]
    scratch: tuple[layout.FieldSpec, ...]
    transfers: tuple[Transfer, ...]

    @property
    def fields(self):
        return self.history + self.inputs + self.events + self.masks


def plan_sleep_migration(model, before: Iterable[Shard], after: Iterable[Shard]) -> SleepShardLayout:
    """Gather selected environments into a separate, same-model target snapshot.

    The live target rows are the selection; omitted sources are untouched.
    Copy each transfer's fields as one row, including pending reset and wrench.
    Extra state of a Sleep variant is history: it is carried from frame to frame.
    Only the next physical advance consumes events and writes a fresh solver seed.
    """
    # Render chains have no single binding; only step extensions can be the sleep advance.
    advances = [item for item in plan.declarations(model)
                if isinstance(item, plan.StepExtension) and item.binding.segment == step_sleep.BINDING.segment]
    if len(advances) != 1 or advances[0].phase != 'advance':
        raise ValueError('expected one step_sleep advance')
    advance = advances[0]
    reads, writes = set(advance.binding.reads), set(advance.binding.writes)
    # A Sleep variant adds ports it reads and writes (decision rings, joint state, ...). They are
    # carried from frame to frame, so they group with the history below.
    base_reads, base_writes = set(step_sleep.BINDING.reads), set(step_sleep.BINDING.writes)
    if not base_reads <= reads or not base_writes <= writes or reads - base_reads != writes - base_writes:
        raise ValueError('expected one step_sleep advance')
    specs = {spec.name: spec for spec in advance.state}
    if len(specs) != len(advance.state) or specs.keys() != reads | writes:
        raise ValueError('invalid step_sleep state')

    def group(names):
        return tuple(spec for name, spec in specs.items() if name in names)

    events = {'sleep_wake_request', 'sleep_xfrc_applied', 'sleep_reset'}
    scratch = {'sleep_solver_seed'}
    transfers = plan_migration(before, after).transfers
    return SleepShardLayout(
        history=group((reads & writes) - events), inputs=group(reads - writes), events=group(events),
        masks=group(writes - reads - scratch), scratch=group(scratch),
        transfers=tuple(move for move in transfers if move.target is not None),
    )
