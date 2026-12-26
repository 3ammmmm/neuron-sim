"""Finite-element deformable bodies.

``Options`` and ``Solver``, and the mesh and state records ``Options`` takes (``FemData``, ``FIELDS``,
``MODEL_FIELDS``, ``AXES``) and the term state (``TERM_FIELDS``), are reached through ``neuron_sim.fem.solver``
and are loaded on first use.
"""

__all__ = ["AXES", "FIELDS", "FemData", "MODEL_FIELDS", "Options", "Solver", "TERM_FIELDS"]


def __getattr__(name):
    if name in __all__:
        from neuron_sim.fem import solver

        return getattr(solver, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
