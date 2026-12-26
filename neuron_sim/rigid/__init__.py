"""Rigid-body dynamics: kinematics, inertia, bias and passive forces, tendons as kinematics, integrators.

``Joint``, ``MaximalBodies``, ``Options`` and ``Solver`` are defined in ``neuron_sim.rigid.solver`` and are
loaded on first use. So is ``model_overrides(model, nenv=1, dtype=np.float32, names=None)``, which returns the
starting body tables of ``Options(body_override=True)`` as new, writable ``(nenv, ...)`` arrays.
"""

__all__ = ["Joint", "MaximalBodies", "Options", "Solver", "model_overrides"]


def __getattr__(name):
    if name in __all__:
        from neuron_sim.rigid import solver

        return getattr(solver, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
