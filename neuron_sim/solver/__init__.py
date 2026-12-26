"""Constraint solvers: CG, Newton, PGS, TGS, noslip, line search, islands and sleeping.

``Options`` and ``Solver`` are defined in ``neuron_sim.solver.solver`` and are loaded on first use.
"""

__all__ = ["Clutches", "DistancePairs", "Motors", "Options", "Sleep", "SleepEnergyLimits", "SleepExcitation",
           "SleepHysteresis", "SleepImpulseMemory", "SleepJoints", "Solver"]


def __getattr__(name):
    if name in __all__:
        from neuron_sim.solver import solver

        return getattr(solver, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
