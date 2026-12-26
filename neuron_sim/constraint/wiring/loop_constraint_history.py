"""Binds the attached loop graph and its state to the plan of history transfers between two graphs."""

from neuron_sim.constraint.wiring import _loop


def _committed(previous):
    from neuron_sim.constraint.maximal.supported_loop_step import static as schema

    graph, state = previous
    return graph, state if isinstance(state, schema.LoopData) else _loop.record(state)


def run(sim, previous=None):
    """Return the ``HistoryPlan`` that carries edge histories from ``previous`` into the attached graph.

    ``previous`` is ``(graph, state)``: the ``LoopModel`` of the preceding frame and its committed
    state, the mapping ``sim.solver('constraint').read()`` returned then (or a ``supported_loop_step``
    record). The current graph and its ``enabled`` and ``resident`` masks are those of this simulation.
    With ``previous=None`` the plan only derives the current cycles, closures and active edges. Nothing
    is written.
    """
    from neuron_sim.constraint.maximal import loop_constraint_history

    solver, graph = _loop.graph(sim, 'loop_constraint_history')
    prior = None if previous is None else _committed(previous)
    return loop_constraint_history.plan(graph, _loop.record(solver.read()), previous=prior)
