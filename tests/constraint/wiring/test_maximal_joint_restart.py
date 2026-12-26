"""maximal_joint_restart as a tool: save the maximal-body population by body ID, step on, restore it."""

import numpy as np
import pytest

from neuron_sim import rigid
from neuron_sim.constraint.maximal import maximal_joint_restart as restart
from neuron_sim.sim import Sim
from tests.constraint.maximal.test_step_maximal_joint_behaviour import XML, _inputs

IDS = ('root', 'arm', 'elbow', 'slide', 'tool')


def population(nenv=7):
    """The five-body chain of the maximal joint step attached as the rigid maximal population, stepped twice."""
    _, _, inputs = _inputs(nenv)
    sim = Sim(XML, nenv, 'reference')
    sim.attach(rigid.Options(maximal=rigid.MaximalBodies(**inputs)))
    sim.step(2)
    return sim, inputs['joints']


def test_maximal_joint_restart_save_and_restore():
    sim, joints = population()
    solver = sim.solver('rigid')
    saved = sim.tool('maximal_joint_restart', action='save', body_ids=IDS)
    expected = restart.save(IDS, dict(solver.read(*restart.STATE, 'mass', 'fixed', 'kinematic'), joints=joints))
    assert saved.body_ids == expected.body_ids and saved.joints == expected.joints
    np.testing.assert_array_equal(saved.support, expected.support)
    for name in restart.STATE:
        np.testing.assert_array_equal(saved.state[name], expected.state[name], err_msg=name)
    sim.step(3)
    moved = solver.read('xpos')['xpos']
    assert not np.array_equal(moved, saved.state['xpos'])
    restored = sim.tool('maximal_joint_restart', action='restore', body_ids=IDS, saved=saved)
    after = solver.read(*restart.STATE)
    for name in restart.STATE:
        np.testing.assert_array_equal(after[name], saved.state[name], err_msg=name)
        np.testing.assert_array_equal(restored[name], saved.state[name], err_msg=name)


def test_maximal_joint_restart_mapped_rows():
    sim, _ = population()
    solver = sim.solver('rigid')
    saved = sim.tool('maximal_joint_restart', action='save')
    sim.step()
    current = solver.read('xpos')['xpos']
    sim.tool('maximal_joint_restart', action='restore', saved=saved, src_ids=[1, 1], dst_ids=[0, 6])
    after = solver.read('xpos')['xpos']
    np.testing.assert_array_equal(after[[0, 6]], saved.state['xpos'][[1, 1]])
    np.testing.assert_array_equal(after[1:6], current[1:6])


def test_maximal_joint_restart_needs_the_population():
    sim = Sim(XML, 1, 'reference')
    sim.attach(rigid.Options())
    with pytest.raises(ValueError, match='maximal'):
        sim.tool('maximal_joint_restart', action='save')


def test_maximal_joint_restart_restore_refused_on_trainium(monkeypatch):
    """On device "trainium" the population is resident: save works, restore is refused by name before any write."""
    sim, _ = population()
    saved = sim.tool('maximal_joint_restart', action='save')
    before = sim.solver('rigid').read('xpos')['xpos']
    monkeypatch.setattr(sim, '_device', 'trn')
    with pytest.raises(NotImplementedError, match='maximal_joint_restart'):
        sim.tool('maximal_joint_restart', action='restore', saved=saved)
    monkeypatch.setattr(sim, '_device', 'reference')
    np.testing.assert_array_equal(sim.solver('rigid').read('xpos')['xpos'], before)


@pytest.mark.parametrize('sweep', ['breakable', 'warmstart', 'latch'])
def test_maximal_joint_restart_refuses_carried_state(sweep):
    """A population that feeds joint or sweep state into the next step is refused on save and restore, unwritten."""
    import neuron_sim as ns
    from tests.constraint.wiring.test_max_point_line import ANCHORS
    from tests.constraint.wiring.test_maximal_breakable_joint import JOINTS
    from tests.constraint.wiring.test_maximal_mixed_joint_step import swept

    if sweep == 'breakable':
        sim, carried = swept(ns.constraint.Sweep(JOINTS, method='breakable', iterations=2)), 'break_first_step'
    elif sweep == 'warmstart':
        joints = (ns.constraint.Joint('ball', (0, 1), ANCHORS),)
        sim, carried = swept(ns.constraint.Sweep(joints, warmstart=True)), 'history_impulse'
    else:
        joints = (ns.constraint.Joint('hinge', (0, 1), ANCHORS, ((0, 0, 1), (0, 0, 1)), params={'latch': True}),)
        sim, carried = swept(joints), 'latch_target'
    sim.step()
    before = sim.solver('rigid').read('xpos')['xpos']
    with pytest.raises(NotImplementedError, match=carried):
        sim.tool('maximal_joint_restart', action='save')
    with pytest.raises(NotImplementedError, match='maximal_joint_restart'):
        sim.tool('maximal_joint_restart', action='restore', saved=object())
    np.testing.assert_array_equal(sim.solver('rigid').read('xpos')['xpos'], before)


@pytest.mark.parametrize('kind', ['point_line', 'cylindrical', 'distance'])
def test_maximal_joint_restart_stateless_kinds(kind):
    """A stateless joint kind besides ball, hinge, slider and fixed is saved and restored like the base kinds."""
    import neuron_sim as ns
    from tests.constraint.wiring.test_max_point_line import ANCHORS, attached

    params = {'target': .1} if kind == 'distance' else {}
    sim = attached(ns.constraint.Joint(kind, (0, 1), ANCHORS, params=params))
    sim.step()
    solver = sim.solver('rigid')
    saved = sim.tool('maximal_joint_restart', action='save', body_ids=('a', 'b'))
    assert saved.joints[0][:3] == ('a', 'b', kind)
    sim.step(2)
    sim.tool('maximal_joint_restart', action='restore', body_ids=('a', 'b'), saved=saved)
    after = solver.read(*restart.STATE)
    for name in restart.STATE:
        np.testing.assert_array_equal(after[name], saved.state[name], err_msg=name)


@pytest.mark.parametrize('kind', ['screw', 'latch'])
def test_maximal_joint_restart_refuses_stateful_kinds(kind):
    """Joint('screw') carries its twist and Joint('latch') its lock: both are refused by name, nothing written."""
    import neuron_sim as ns
    from tests.constraint.wiring.test_max_point_line import ANCHORS, attached

    if kind == 'screw':
        joint, carried = ns.constraint.Joint('screw', (0, 1), ANCHORS, ((0, 0, 1), (0, 0, 1)),
                                             params={'lead': .05}), 'angle'
    else:
        joint, carried = ns.constraint.Joint('latch', (0, 1), ANCHORS), 'locked'
    sim = attached(joint)
    sim.step()
    with pytest.raises(NotImplementedError, match=carried):
        sim.tool('maximal_joint_restart', action='save')
