"""sleep_shard_layout as a tool: transfer layout of the attached sleep advance between shards."""

from neuron_sim.runtime.shard.shard_state_migration import Shard
from neuron_sim.solver.sleep.sleep_shard_layout import plan_sleep_migration
from tests.solver.wiring.test_sleep_restart import sleep_sim


def test_sleep_shard_layout_tool_matches_the_plan():
    sim = sleep_sim(2)
    before = (Shard(0, 2, ((0, 0), (1, 1))),)
    after = (Shard(0, 1, ((1, 0),)), Shard(1, 1, ((0, 0),)))
    layout = sim.tool('sleep_shard_layout', before=before, after=after)
    assert layout == plan_sleep_migration(sim._model, before, after)
    assert {spec.name for spec in layout.events} == {'sleep_wake_request', 'sleep_xfrc_applied', 'sleep_reset'}
    assert sorted(move.env_id for move in layout.transfers) == [0, 1]
