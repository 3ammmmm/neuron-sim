"""maximal_shard_layout as a tool: the shard transfers of the attached maximal-body population."""

import pytest

from neuron_sim import rigid
from neuron_sim.constraint.maximal import maximal_shard_layout
from neuron_sim.sim import Sim
from tests.constraint.maximal.test_step_maximal_joint_behaviour import XML
from tests.constraint.wiring.test_maximal_joint_restart import population


@pytest.mark.parametrize('groups', [3, [[6, 0, 2], [], [1, 3, 4, 5]]])
def test_maximal_shard_layout_tool(groups):
    sim, joints = population()
    layout = sim.tool('maximal_shard_layout', groups=groups)
    direct = maximal_shard_layout.build(sim._model, sim._data, groups)
    assert layout.joints == direct.joints
    assert len(layout.joints) == len(joints)
    assert dict(layout.rows.shapes) == dict(direct.rows.shapes)
    assert list(layout.copies()) == list(direct.copies())


def test_maximal_shard_layout_needs_the_population():
    sim = Sim(XML, 1, 'reference')
    sim.attach(rigid.Options())
    with pytest.raises(ValueError, match='maximal'):
        sim.tool('maximal_shard_layout', groups=1)


@pytest.mark.parametrize('sweep', ['warmstart', 'screw'])
def test_maximal_shard_layout_refuses_carried_state(sweep):
    """A population that carries joint or sweep state is refused by name: the transfers would drop that state."""
    import neuron_sim as ns
    from tests.constraint.wiring.test_max_point_line import ANCHORS, attached
    from tests.constraint.wiring.test_maximal_mixed_joint_step import swept

    if sweep == 'warmstart':
        sim = swept(ns.constraint.Sweep((ns.constraint.Joint('ball', (0, 1), ANCHORS),), warmstart=True))
        carried = 'history_impulse'
    else:
        sim = attached(ns.constraint.Joint('screw', (0, 1), ANCHORS, ((0, 0, 1), (0, 0, 1)), params={'lead': .05}))
        carried = 'angle'
    with pytest.raises(NotImplementedError, match=carried):
        sim.tool('maximal_shard_layout', groups=1)
