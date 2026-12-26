"""Constraint rows: assembly, cones, equality, limits, friction loss, maximal-coordinate joints.

``Joint``, ``LoopModel``, ``Options``, ``Solver`` and ``Sweep`` are defined in ``neuron_sim.constraint.solver``
and are loaded on first use.
"""

__all__ = ["Joint", "LoopModel", "Options", "Solver", "Sweep"]


def __getattr__(name):
    if name in __all__:
        from neuron_sim.constraint import solver

        return getattr(solver, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
