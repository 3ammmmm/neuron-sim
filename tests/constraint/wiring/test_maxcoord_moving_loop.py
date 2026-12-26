"""Options(loop='moving'): the attached loop graph recovered by maxcoord_moving_loop on the same state.

The helpers here attach the closed-loop case with a loop method; the loop='wake' test imports them.
"""

import numpy as np
import pytest
from numpy.testing import assert_array_equal

from neuron_sim import constraint
from neuron_sim.constraint.maximal.maxcoord_moving_loop import reference as maxcoord_moving_loop
from neuron_sim.constraint.maximal.supported_loop_step import reference as supported_loop_step
from neuron_sim.constraint.maximal.supported_loop_step import static as schema
from neuron_sim.sim import Sim
from tests.constraint.wiring.test_closed_loop_restore import record
from tests.support.cases import closed_loop_sequence as case

NAMES = tuple(spec.name.removeprefix('loop_') for spec in schema.FIELDS)
ADDED = ('position_residual', 'velocity_residual', 'correction', 'degenerate', 'position_conflict',
         'velocity_conflict')
UNWRITTEN = ('position_history', 'velocity_history', 'response', 'no_response')


def attached(nenv=7, graph=case.GRAPH, device='reference', **options):
    """The first frame of the closed-loop case attached as the constraint loop graph with ``options``."""
    frame = next(case.sequence(nenv, frames=1))
    inputs = {name.removeprefix('loop_'): frame.inputs[name].copy() for name in schema.BINDING.reads}
    sim = Sim(case.SOURCE, nenv, device)
    sim.attach(constraint.Options(graph=graph, inputs=inputs, **options))
    return sim


def swept(graph, state):
    """supported_loop_step on the sweep's fields of ``state`` (handle names)."""
    return supported_loop_step.run(graph, record({name: state[name] for name in NAMES}))


def test_moving_loop_recovers_the_graph():
    sim = attached(loop='moving')
    solver = sim.solver('constraint')
    before = solver.read()
    edges = swept(case.GRAPH, before)
    prescribed = before['fixed'] | before['kinematic']
    nenv, dtype = len(before['xpos']), before['xpos'].dtype
    none = np.zeros((nenv, 0, 3), dtype)
    result = maxcoord_moving_loop.run(
        before['xpos'], before['xquat'], before['velocity'], before['omega'],
        np.where(prescribed, 0, before['inv_mass']), np.where(prescribed[..., None, None], 0, before['inv_inertia']),
        none, np.zeros((nenv, 0, 4), dtype), none, none, before['local_anchor'], edges.loop_active,
        case.GRAPH.body_id, case.GRAPH.position_iterations)
    sim.step()
    after = solver.read()
    for name in ('xpos', 'xquat', 'velocity', 'omega', 'impulse', *ADDED):
        assert_array_equal(after[name], getattr(result, name), err_msg=name)
    for name in ('active', 'cycle', 'closure', 'history_id', 'history_body_id'):
        assert_array_equal(after[name], getattr(edges, 'loop_' + name), err_msg=name)
    for name in UNWRITTEN:
        assert_array_equal(after[name], before[name], err_msg=name)


def test_loop_method_refusals():
    with pytest.raises(ValueError, match='loop'):
        constraint.Options(loop='moving')
    with pytest.raises(ValueError, match='loop'):
        constraint.Options(graph=case.GRAPH, loop='spin')


@pytest.mark.simulator
def test_moving_loop_runs_on_the_host_on_the_simulator():
    reference, simulated = attached(loop='moving'), attached(device='simulator', loop='moving')
    reference.step()
    simulated.step()
    expected, result = reference.solver('constraint').read(), simulated.solver('constraint').read()
    for name in ('xpos', 'xquat', 'velocity', 'omega', 'impulse', 'position_residual', 'velocity_residual',
                 'correction'):
        np.testing.assert_allclose(result[name], expected[name], rtol=1e-5, atol=1e-6, err_msg=name)


def test_moving_loop_checkpoint_round_trip():
    """loop='moving' adds only outputs the next step rewrites, so closed_loop_restore serves it."""
    sim = attached(loop='moving')
    sim.step()
    solver = sim.solver('constraint')
    entry = solver.read()
    saved = sim.tool('closed_loop_restore', action='save')
    sim.step(2)
    sim.tool('closed_loop_restore', action='restore', saved=saved)
    after = solver.read()
    for name in ('xpos', 'xquat', 'velocity', 'omega', 'active', 'cycle', 'closure', 'history_id',
                 'history_body_id'):
        assert_array_equal(after[name], entry[name], err_msg=name)
