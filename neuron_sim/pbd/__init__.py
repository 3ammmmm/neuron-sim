"""Position-based dynamics.

``Options`` and ``Solver`` are defined in ``neuron_sim.pbd.solver`` and are loaded on first use.
"""

__all__ = ["Options", "Plan", "Solver"]


def __getattr__(name):
    if name in __all__:
        from neuron_sim.pbd import solver

        return getattr(solver, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
