"""``sim.tool('fem_coupling_shard', ...)`` against ``CouplingFrame`` built from the same fem-rigid link."""

import numpy as np
import pytest

from neuron_sim import coupling
from neuron_sim.coupling.fem_rigid import fem_rigid_step
from neuron_sim.coupling.fem_rigid.fem_coupling_shard import CouplingFrame
from neuron_sim.runtime.shard.shard_state_migration import Shard, Slot
from neuron_sim.sim import Sim
from tests.coupling.fem_rigid.test_fem_rigid_step_behaviour import XML, _scene
from tests.fem.core.test_fem_step_state import _case

EDGES = (0, 1, 3)


def _attached(count):
    _, mesh, links, controls = _scene(count, 'reference', False, EDGES)
    _, nodes = _case(count)
    sim = Sim(XML, count, 'reference')
    sim.attach(coupling.Options(coupling.Link('fem', 'rigid', mesh=mesh, data=nodes, declaration=links,
                                              controls=controls, edges=EDGES)))
    return sim


def test_frame_of_the_stepped_link():
    sim = _attached(3)
    sim.step()
    frame = sim.tool('fem_coupling_shard', core=2)
    bound, edges, _ = sim._model.stat[fem_rigid_step.__name__]
    env_id = sim.solver('coupling').read('env_id')['env_id']
    rows = tuple((int(env), row) for row, env in enumerate(env_id))
    expected = CouplingFrame(bound, (Shard(2, 3, rows),), 0, 3, {env: EDGES for env, _ in rows})
    assert edges == EDGES
    assert frame.attachments == expected.attachments
    assert frame.node_ids == expected.node_ids and frame.body_keys == expected.body_keys
    assert frame.rows == expected.rows
    away = Shard(5, 3, tuple((env, 2 - row) for env, row in rows))
    frame.migrate((away,))
    for env, row in rows:
        assert frame.rows[Slot(5, 2 - row)].env_id == env
    impulse = np.zeros(6, bound.dtype)
    env, row = rows[0]
    frame.stage(Slot(5, 2 - row), env, 0, 0, 1, [(link, impulse) for link in frame.attachments])


def test_needs_the_fem_rigid_link():
    sim = Sim(XML, 1, 'reference')
    with pytest.raises(KeyError, match='not attached'):
        sim.tool('fem_coupling_shard')
