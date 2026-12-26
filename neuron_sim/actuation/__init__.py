"""Actuation: transmissions, actuators, drives and PD control.

``Options``, ``Solver`` and the drive records ``Channel``, ``Motor``, ``MLP``, ``ImplicitPD`` and ``Chambers`` are
defined in ``neuron_sim.actuation.solver`` and are loaded on first use.
"""

__all__ = ["Chambers", "Channel", "ImplicitPD", "MLP", "Motor", "Options", "Solver"]


def __getattr__(name):
    if name in __all__:
        from neuron_sim.actuation import solver

        return getattr(solver, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
