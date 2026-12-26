"""Local SPH pressure for supplied particle densities."""

import numpy as np


def sph_pressure(
    density: np.ndarray,
    reference_density: np.ndarray | float,
    pressure_coefficient: np.ndarray | float,
    valid: np.ndarray,
    *,
    eos: str,
) -> np.ndarray:
    """Return signed pressure in the shape (nenv, nparticle) and dtype of density.

    For eos="linear", p = k * (rho - rho0). Material parameters and the
    boolean mask broadcast to density. Invalid particles contribute zero.
    """
    if eos != "linear":
        raise ValueError(f"Unsupported SPH equation of state: {eos!r}")
    pressure = np.zeros_like(density)
    np.subtract(density, reference_density, out=pressure, where=valid)
    return np.multiply(pressure, pressure_coefficient, out=pressure, where=valid)
