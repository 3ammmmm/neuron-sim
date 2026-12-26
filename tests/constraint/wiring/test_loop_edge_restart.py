"""loop_edge_restart as a tool: checkpoint the loop exchange of the attached graph, step on, restore it."""

import numpy as np
import pytest

from neuron_sim.constraint.maximal import loop_edge_restart
from neuron_sim.constraint.maximal.maximal_loop_step import static as base
from tests.constraint.wiring.test_closed_loop_restore import loop_sim
from tests.support.cases import closed_loop_sequence as case


def _exchange(state):
    names = [spec.name for spec in base.FIELDS]
    return base.LoopData(len(state['xpos']), state['xpos'].dtype, **{name: state[name] for name in names})


@pytest.mark.parametrize('closed', [False, True])
def test_loop_edge_restart_save_and_restore(closed):
    """``closed=False`` leaves enabled resident edges off every cycle; they are active and keep their history."""
    sim = loop_sim(closed=closed)
    solver = sim.solver('constraint')
    entry = solver.read()
    saved = sim.tool('loop_edge_restart', action='save')
    expected = loop_edge_restart.save(case.GRAPH, _exchange(entry), resident=entry['resident'])
    assert saved.keys() == expected.keys()
    for name, value in expected.items():
        np.testing.assert_array_equal(saved[name], value, err_msg=name)
    sim.step(2)
    moved = solver.read()
    direct = loop_edge_restart.restore(case.GRAPH, _exchange(moved), saved, resident=moved['resident'])
    restored = sim.tool('loop_edge_restart', action='restore', saved=saved)
    after = solver.read()
    for spec in base.FIELDS:
        np.testing.assert_array_equal(after[spec.name], getattr(direct, spec.name), err_msg=spec.name)
        np.testing.assert_array_equal(getattr(restored, spec.name), getattr(direct, spec.name), err_msg=spec.name)
    for name in base.STATE:
        np.testing.assert_array_equal(after[name], entry[name], err_msg=name)
    for name in ('active', 'closure', 'history_id', 'history_body_id'):
        np.testing.assert_array_equal(after[name], entry[name], err_msg=name)
    valid = entry['history_id'] != -1
    assert valid[:, :2].all()
    np.testing.assert_array_equal(after['impulse'][valid], entry['impulse'][valid])
    for name in ('position_history', 'velocity_history'):
        np.testing.assert_array_equal(after[name].swapaxes(1, 2)[valid], entry[name].swapaxes(1, 2)[valid],
                                      err_msg=name)


def test_loop_edge_restart_resident_tree_edges():
    """On the open graph (no cycle in environment 0) the resident edges are active and their history survives."""
    sim = loop_sim()
    solver = sim.solver('constraint')
    entry = solver.read()
    assert not entry['cycle'][0].any() and entry['active'][0, :2].all()
    saved = sim.tool('loop_edge_restart', action='save')
    np.testing.assert_array_equal(saved['active'], entry['active'])
    np.testing.assert_array_equal(saved['resident'], entry['resident'])
    sim.step()
    moved = solver.read()
    restored = sim.tool('loop_edge_restart', action='restore', saved=saved, src_ids=[0], dst_ids=[3])
    np.testing.assert_array_equal(restored.active[3], moved['active'][3])
    np.testing.assert_array_equal(restored.history_id[3, :2], case.GRAPH.joint_id[:2])
    np.testing.assert_array_equal(restored.impulse[3, :2], entry['impulse'][0, :2])
    np.testing.assert_array_equal(restored.position_history[3, :, :2], entry['position_history'][0, :, :2])
    for name in base.STATE:
        np.testing.assert_array_equal(getattr(restored, name)[3], entry[name][0], err_msg=name)
