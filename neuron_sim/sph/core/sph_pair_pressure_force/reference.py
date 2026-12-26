"""Symmetric SPH pressure force for one supplied pair per environment."""

import numpy as np


def sph_pair_pressure_force(mass, density, pressure, grad_i, valid, pair_valid):
    """Return (env, 2, 3) forces in density precision, ordered (i, j).

    Mass, density, signed pressure and particle flags have shape (env, 2).
    grad_i (env, 3) differentiates W(x_i - x_j) with respect to x_i.
    A disabled pair (env,), invalid endpoint, zero gradient, or nonpositive
    or nonfinite density or squared density gives zero force at both ends.
    """
    density = np.asarray(density)
    if density.ndim != 2 or density.shape[1] != 2 or density.dtype not in (np.float32, np.float64):
        raise ValueError("expected float32 or float64 density of shape (nenv, 2)")
    mass = np.asarray(mass, dtype=density.dtype)
    pressure = np.asarray(pressure, dtype=density.dtype)
    grad_i = np.asarray(grad_i, dtype=density.dtype)
    valid = np.asarray(valid, dtype=bool)
    pair_valid = np.asarray(pair_valid, dtype=bool)
    if not mass.shape == pressure.shape == valid.shape == density.shape:
        raise ValueError("mass, pressure and valid must match density")
    nenv = density.shape[0]
    if grad_i.shape != (nenv, 3) or pair_valid.shape != (nenv,):
        raise ValueError("expected one gradient and pair flag per environment")

    active = pair_valid & valid.all(axis=1) & (grad_i != 0).any(axis=1)
    active &= ((density > 0) & np.isfinite(density)).all(axis=1)
    with np.errstate(over="ignore", under="ignore"):
        squared = np.square(density, where=active[:, None], out=np.zeros_like(density))
    active &= ((squared > 0) & np.isfinite(squared)).all(axis=1)

    force = np.zeros((nenv, 2, 3), dtype=density.dtype)
    terms = pressure[active] / squared[active]
    scale = -mass[active, 0] * mass[active, 1] * (terms[:, 0] + terms[:, 1])
    force[active, 0] = scale[:, None] * grad_i[active]
    force[active, 1] = -force[active, 0]
    return force
