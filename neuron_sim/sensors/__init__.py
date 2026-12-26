"""Sensors, contact sensing and observations.

``Options`` and ``Solver`` are defined in ``neuron_sim.sensors.solver`` and are loaded on first use.
``taxel_grid`` lays a grid of taxels over a geom or site face for ``sim.query("tactile_taxels", grid=...)``,
which returns a ``TactileReading``; ``TaxelGrid`` is the layout it makes.
"""

__all__ = ["Options", "Solver", "TaxelGrid", "TactileReading", "taxel_grid"]

_SOLVER = ("Options", "Solver")
_TACTILE = ("TaxelGrid", "TactileReading", "taxel_grid")


def __getattr__(name):
    if name in _SOLVER:
        from neuron_sim.sensors import solver

        return getattr(solver, name)
    if name in _TACTILE:
        from neuron_sim.sensors.tactile.tactile_taxels import static

        return getattr(static, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
