"""Options(loop='wake'): the loop's velocity rounds replaced by maxcoord_loop_wake, its sleep state carried."""

import numpy as np
import pytest
from numpy.testing import assert_array_equal

from neuron_sim import constraint
from neuron_sim.constraint.maximal.maxcoord_loop_wake import reference as maxcoord_loop_wake
from tests.constraint.wiring.test_maxcoord_moving_loop import attached, swept
from tests.support.cases import closed_loop_sequence as case

GRAPH = constraint.LoopModel(case.GRAPH.nbody, case.GRAPH.body_id, case.GRAPH.joint_id,
                             case.GRAPH.position_iterations, 0)
WAKE = {'regularization': 1e-3, 'linear_threshold': .01, 'angular_threshold': .01, 'sleep_duration': .25}
CARRIED = ('qacc_warmstart', 'sleeping', 'quiet_time', 'previous_valid')
DT = .03125


def stepped(sim):
    """Step once; compare with the sweep without velocity rounds and maxcoord_loop_wake on the state before."""
    solver = sim.solver('constraint')
    before = solver.read()
    edges = swept(GRAPH, before)
    dynamic = (before['inv_mass'] > 0) & ~before['fixed'] & ~before['kinematic']
    inverse = np.where(dynamic[..., None, None], before['inv_inertia'], np.eye(3, dtype=before['xpos'].dtype))
    mass = np.divide(1, before['inv_mass'], out=np.zeros_like(before['inv_mass']), where=dynamic)
    loads = np.zeros_like(before['xpos'])
    result = maxcoord_loop_wake.run(
        edges.loop_xpos, edges.loop_xquat, np.concatenate((edges.loop_velocity, edges.loop_omega), axis=-1),
        before['qacc_warmstart'], before['sleeping'], before['quiet_time'], mass, np.linalg.inv(inverse), loads,
        loads, GRAPH.body_id, before['local_anchor'], edges.loop_active, before['previous_valid'], DT, **WAKE,
        fixed=before['fixed'], kinematic=before['kinematic'])
    sim.step()
    after = solver.read()
    for name in ('xpos', 'xquat', 'active', 'cycle', 'closure', 'position_history', 'velocity_history', 'response',
                 'no_response'):
        assert_array_equal(after[name], getattr(edges, 'loop_' + name), err_msg=name)
    assert_array_equal(after['velocity'], result.velocity)
    assert_array_equal(after['omega'], result.omega)
    for name in ('impulse', *CARRIED, 'body_island', 'wake'):
        assert_array_equal(after[name], getattr(result, name), err_msg=name)
    return before, after


def test_wake_loop_carries_sleep_state():
    sim = attached(graph=GRAPH, loop='wake', wake=WAKE)
    before, after = stepped(sim)
    assert not before['previous_valid'].any() and (before['body_island'] == -1).all()
    assert_array_equal(after['previous_valid'], after['active'])
    stepped(sim)


def test_wake_loop_refusals():
    with pytest.raises(ValueError, match='velocity_iterations'):
        attached(loop='wake', wake=WAKE)
    with pytest.raises(ValueError, match='regularization'):
        attached(graph=GRAPH, loop='wake')
    with pytest.raises(ValueError, match='wake'):
        constraint.Options(graph=GRAPH, wake=WAKE)


@pytest.mark.parametrize('tool, arguments', [
    ('closed_loop_restore', {'action': 'save'}),
    ('loop_edge_restart', {'action': 'save'}),
    ('partition_closed_loop', {'before': (), 'after': ()}),
])
def test_wake_loop_refuses_the_loop_tools(tool, arguments):
    """The loop tools hold the sweep's fields only; the carried sleep state of loop='wake' is refused by name."""
    sim = attached(graph=GRAPH, loop='wake', wake=WAKE)
    sim.step()
    before = sim.solver('constraint').read()
    with pytest.raises(NotImplementedError, match=f'{tool}.*sleeping'):
        sim.tool(tool, **arguments)
    after = sim.solver('constraint').read()
    for name, value in before.items():
        assert_array_equal(after[name], value, err_msg=name)
