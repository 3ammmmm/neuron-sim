"""Collision detection: broadphase, narrowphase pairs, height fields, convex shapes, contact slots.

``Cone``, ``Options``, ``Solver`` and ``pair_devices`` (which pairs of geom shapes have a contact routine, and
the devices on which it is verified) are defined in ``neuron_sim.contact.solver`` and are loaded on first use.
"""

__all__ = ["Cone", "Options", "Solver", "pair_devices"]


def __getattr__(name):
    if name in __all__:
        from neuron_sim.contact import solver

        return getattr(solver, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
