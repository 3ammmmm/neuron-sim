"""Smoothed-particle hydrodynamics.

``Config``, ``Options``, ``Solver`` and ``state`` (the all-pairs step), and ``SortedConfig``, ``SortedSolver`` and
``sorted_state`` (the cell-sorted step of a scene too large for it) are defined in ``neuron_sim.sph.solver`` and
are loaded on first use.
"""

__all__ = ["Config", "Options", "Solver", "SortedConfig", "SortedSolver", "sorted_state", "state"]


def __getattr__(name):
    if name in __all__:
        from neuron_sim.sph import solver

        return getattr(solver, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
