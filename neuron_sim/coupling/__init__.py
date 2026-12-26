"""Coupling between deformable methods and between deformables and rigid bodies.

``Link``, ``Options`` and ``Solver`` are defined in ``neuron_sim.coupling.solver`` and are loaded on first use.
"""

__all__ = ["Link", "Options", "Solver"]


def __getattr__(name):
    if name in __all__:
        from neuron_sim.coupling import solver

        return getattr(solver, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
