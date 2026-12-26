"""Material point method.

``Options``, ``Solver`` and ``layout`` are defined in ``neuron_sim.mpm.solver`` and are loaded on first use.
"""

__all__ = ["Options", "Solver", "layout"]


def __getattr__(name):
    if name in __all__:
        from neuron_sim.mpm import solver

        return getattr(solver, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
