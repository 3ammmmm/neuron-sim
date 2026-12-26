"""Cables and rods.

``Options`` and ``Solver`` are defined in ``neuron_sim.cable.solver`` and are loaded on first use.
"""

__all__ = ["Options", "Solver"]


def __getattr__(name):
    if name in __all__:
        from neuron_sim.cable import solver

        return getattr(solver, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
