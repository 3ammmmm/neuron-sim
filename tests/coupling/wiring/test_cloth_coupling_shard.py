"""``sim.tool('cloth_coupling_shard', ...)`` against ``map_cloth_coupling`` on the same cloth-rigid link state."""

import pytest

from neuron_sim import coupling
from neuron_sim.coupling.cloth_rigid.cloth_coupling_shard import map_cloth_coupling
from neuron_sim.coupling.wiring.cloth_coupling_shard import FIELDS
from neuron_sim.runtime.shard.shard_state_migration import Slot
from neuron_sim.sim import Sim


def _attached(nenv, link_first):
    from tests.coupling.cloth_rigid.test_cloth_rigid_step_behaviour import XML, _case

    mesh, frames = _case(nenv, link_first)
    snapshot, links = frames[0]
    sim = Sim(XML, nenv, 'reference')
    sim.attach(coupling.Options(coupling.Link('cloth', 'rigid', mesh=mesh, snapshot=snapshot, attachments=links)))
    return sim


@pytest.mark.simulator
def test_map_of_the_stepped_link():
    sim = _attached(7, False)
    first = sim.tool('cloth_coupling_shard')
    assert first == map_cloth_coupling({0: sim.solver('coupling').read(*FIELDS)})
    sim.step()
    moved = sim.tool('cloth_coupling_shard', previous=first, core=3)
    assert moved == map_cloth_coupling({3: sim.solver('coupling').read(*FIELDS)}, first)
    assert set(moved.rows.values()) == {Slot(3, row) for row in range(7)}
    for seam in moved.seams.values():
        assert seam.source.row.core == 0 and seam.target.row.core == 3


@pytest.mark.simulator
def test_map_across_two_sims():
    left, right = _attached(1, False), _attached(7, True)
    with pytest.raises(ValueError, match='duplicate env_id'):
        left.tool('cloth_coupling_shard', others={1: right})
    with pytest.raises(ValueError, match='given twice'):
        left.tool('cloth_coupling_shard', others={0: right})
