"""closed_loop_restore as a tool: save the attached loop state, step on, restore it."""

import numpy as np
import pytest

from neuron_sim import constraint
from neuron_sim.constraint.maximal import closed_loop_restore
from neuron_sim.constraint.maximal.supported_loop_step import static as schema
from neuron_sim.sim import Sim
from tests.support.cases import closed_loop_sequence as case


def loop_sim(nenv=7, closed=False):
    """The first frame of the closed-loop case attached as the constraint loop graph, stepped once.

    ``closed`` enables every edge, so that each resident edge lies on a closed cycle.
    """
    frame = next(case.sequence(nenv, frames=1))
    inputs = {name.removeprefix('loop_'): frame.inputs[name].copy() for name in schema.BINDING.reads}
    if closed:
        inputs['enabled'][:] = True
    sim = Sim(case.SOURCE, nenv, 'reference')
    sim.attach(constraint.Options(graph=case.GRAPH, inputs=inputs))
    sim.step()
    return sim


def record(state):
    """Handle fields as the ``supported_loop_step`` record the operators take."""
    return schema.LoopData(len(state['xpos']), state['xpos'].dtype,
                           **{'loop_' + name: value for name, value in state.items()})


def test_closed_loop_restore_save_and_restore():
    sim = loop_sim()
    solver = sim.solver('constraint')
    entry = solver.read()
    saved = sim.tool('closed_loop_restore', action='save')
    expected = closed_loop_restore.save(case.GRAPH, record(entry))
    assert saved.keys() == expected.keys()
    for name, value in expected.items():
        np.testing.assert_array_equal(saved[name], value, err_msg=name)
    sim.step(2)
    moved = solver.read()
    assert not np.array_equal(moved['xpos'], entry['xpos'])
    direct = closed_loop_restore.restore(case.GRAPH, record(moved), saved)
    restored = sim.tool('closed_loop_restore', action='restore', saved=saved)
    after = solver.read()
    for spec in schema.ADVANCE.state:
        name = spec.name.removeprefix('loop_')
        np.testing.assert_array_equal(after[name], getattr(direct, spec.name), err_msg=name)
        np.testing.assert_array_equal(getattr(restored, spec.name), getattr(direct, spec.name), err_msg=name)
    for name in ('xpos', 'xquat', 'velocity', 'omega'):
        np.testing.assert_array_equal(after[name], entry[name], err_msg=name)


def test_closed_loop_restore_mapped_rows():
    sim = loop_sim()
    solver = sim.solver('constraint')
    entry = solver.read()
    saved = sim.tool('closed_loop_restore', action='save')
    sim.step()
    current = solver.read()
    src, dst = np.array([2, 2]), np.array([0, 5])
    sim.tool('closed_loop_restore', action='restore', saved=saved, src_ids=src, dst_ids=dst)
    after = solver.read('xpos')['xpos']
    np.testing.assert_array_equal(after[dst], entry['xpos'][src])
    keep = np.setdiff1d(np.arange(len(after)), dst)
    np.testing.assert_array_equal(after[keep], current['xpos'][keep])


def test_closed_loop_restore_arguments():
    sim = loop_sim()
    with pytest.raises(ValueError, match='action'):
        sim.tool('closed_loop_restore', action='load')
    with pytest.raises(ValueError, match='saved'):
        sim.tool('closed_loop_restore', action='restore')
    plain = Sim(case.SOURCE, 1, 'reference')
    plain.attach(constraint.Options())
    with pytest.raises(ValueError, match='graph'):
        plain.tool('closed_loop_restore', action='save')
