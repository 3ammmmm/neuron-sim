"""loop_constraint_history as a tool: plan history transfers from the previous frame into the attached graph."""

import dataclasses

import numpy as np

from neuron_sim.constraint.maximal import loop_constraint_history
from tests.constraint.wiring.test_closed_loop_restore import loop_sim, record
from tests.support.cases import closed_loop_sequence as case


def _same(actual, expected):
    for field in dataclasses.fields(expected):
        np.testing.assert_array_equal(getattr(actual, field.name), getattr(expected, field.name), err_msg=field.name)


def test_loop_constraint_history_plan():
    sim = loop_sim()
    solver = sim.solver('constraint')
    previous = solver.read()
    sim.step()
    current = solver.read()
    plan = sim.tool('loop_constraint_history', previous=(case.GRAPH, previous))
    _same(plan, loop_constraint_history.plan(case.GRAPH, record(current), previous=(case.GRAPH, record(previous))))
    assert (plan.source_slot >= 0).any()
    _same(sim.tool('loop_constraint_history', previous=(case.GRAPH, record(previous))), plan)


def test_loop_constraint_history_without_previous():
    sim = loop_sim()
    plan = sim.tool('loop_constraint_history')
    _same(plan, loop_constraint_history.plan(case.GRAPH, record(sim.solver('constraint').read())))
    assert plan.invalidate.shape == (7, 0)
