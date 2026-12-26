"""pbd_coupling_shard as a tool of the pbd-rigid link: the settled link matched to a destination shard."""

from dataclasses import replace

import numpy as np
from numpy.testing import assert_array_equal

from neuron_sim.coupling.pbd_rigid import pbd_rigid_step as coupled
from neuron_sim.coupling.pbd_rigid.pbd_coupling_shard import CouplingShard, migrate_coupling
from neuron_sim.runtime import step_extension
from tests.coupling.wiring.test_pbd_rigid_restore import committed, pbd_link


def test_pbd_coupling_shard_tool(monkeypatch):
    count = 3
    sim = pbd_link(monkeypatch, count)
    config = coupled._config(sim._model)
    batch = step_extension.read_state(sim)
    source = CouplingShard(0, np.arange(count, dtype=np.int64), batch['pbd_enabled'],
                           np.array(config.topology.node_id, np.uint64), np.array(config.rigid_id, np.uint64),
                           coupled.read_state(sim)['nodes']['valid'], batch[coupled._key('body_valid')], committed(sim))
    target = replace(source, core=1, env_id=source.env_id[::-1].copy())
    move = sim.tool('pbd_coupling_shard', after=[target])
    expected = migrate_coupling([source], [target])
    for side in ('forward', 'reverse'):
        for core, indices in getattr(expected, side).items():
            for name in ('node', 'rigid', 'link', 'bindings', 'body_id'):
                assert_array_equal(getattr(getattr(move, side)[core], name), getattr(indices, name))
    out, reference = move.shards[1], expected.shards[1]
    for name in reference.history._fields:
        assert_array_equal(getattr(out.history, name), getattr(reference.history, name))
    assert_array_equal(out.adopted, reference.adopted)
    assert_array_equal(out.reaction, reference.reaction)
    assert out.history.valid.any()
    for row, slot in zip(*np.nonzero(out.history.valid), strict=True):
        core, origin, peer = move.reverse[1].link[row, slot]
        assert core == 0 and source.env_id[origin] == target.env_id[row]
        assert_array_equal(out.history.multiplier[row, slot], source.history.multiplier[origin, peer])
