"""partition_closed_loop as a tool: plan the copies of the attached loop state between two shard layouts."""

import numpy as np

from neuron_sim.constraint.maximal.partition_closed_loop import plan_closed_loop
from neuron_sim.constraint.maximal.supported_loop_step import static as loop
from neuron_sim.runtime.shard.shard_state_migration import Shard
from tests.constraint.maximal.test_partition_closed_loop import _apply
from tests.constraint.wiring.test_closed_loop_restore import loop_sim, record
from tests.support.cases import closed_loop_sequence as case


def _shard(core, ids):
    return Shard(core, len(ids), tuple((env, row) for row, env in enumerate(ids)))


def test_partition_closed_loop_plan():
    sim = loop_sim(nenv=5)
    state = sim.solver('constraint').read()
    before = (_shard(0, (0, 1, 2, 3, 4)),)
    after = (_shard(0, (3, 1)), _shard(1, (0, 2, 4)))
    moves = sim.tool('partition_closed_loop', before=before, after=after)
    assert moves == plan_closed_loop(case.GRAPH, before, after, {0: record(state)})
    sources = {0: record(state)}
    targets = {shard.core: loop.make_data(case.GRAPH, shard.nenv, state['xpos'].dtype) for shard in after}
    _apply(moves, sources, targets, after)
    for shard in after:
        for env, row in shard.rows:
            for name in ('xpos', 'xquat', 'velocity', 'omega'):
                np.testing.assert_array_equal(getattr(targets[shard.core], 'loop_' + name)[row], state[name][env])


def test_partition_closed_loop_split_sources():
    sim = loop_sim(nenv=5)
    state = sim.solver('constraint').read()
    before = (_shard(0, (4, 0)), _shard(1, (1, 2, 3)))
    after = (_shard(0, (0, 1, 2, 3, 4)),)
    moves = sim.tool('partition_closed_loop', before=before, after=after)
    batches = {0: record({name: value[[4, 0]] for name, value in state.items()}),
               1: record({name: value[[1, 2, 3]] for name, value in state.items()})}
    assert moves == plan_closed_loop(case.GRAPH, before, after, batches)
