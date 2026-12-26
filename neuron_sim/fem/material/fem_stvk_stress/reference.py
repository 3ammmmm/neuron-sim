"""Isotropic St. Venant–Kirchhoff second Piola–Kirchhoff stress."""

import numpy as np


def fem_stvk_stress(
    strain: np.ndarray, lame_lambda: np.ndarray, lame_mu: np.ndarray, valid: np.ndarray,
) -> np.ndarray:
    """Return full symmetric stress with the shape and precision of strain.

    Symmetric Green–Lagrange strain (nenv, nelem, 3, 3) and both Lamé
    parameters (nelem,) share a float32 or float64 dtype. Parameters are
    shared across environments and used as given, without stability checks.
    Boolean reference validity broadcasts to (nenv, nelem). Invalid entries
    contribute zero even for nonfinite inputs; current collapse stays valid.
    """
    if strain.ndim != 4 or strain.shape[-2:] != (3, 3):
        raise ValueError('expected strain (nenv, nelem, 3, 3)')
    if strain.dtype not in (np.float32, np.float64):
        raise TypeError('expected float32 or float64 strain')
    for parameter in (lame_lambda, lame_mu):
        if parameter.shape != (strain.shape[1],):
            raise ValueError('expected one Lamé parameter per element (nelem,)')
        if parameter.dtype != strain.dtype:
            raise TypeError('Lamé parameters must match strain dtype')
    valid = np.broadcast_to(valid, strain.shape[:2])
    if valid.dtype != np.bool_:
        raise TypeError('expected boolean reference validity')

    active = np.where(valid[..., None, None], strain, 0)
    pressure = np.where(valid, lame_lambda, 0) * np.trace(active, axis1=-2, axis2=-1)
    stress = 2 * np.where(valid, lame_mu, 0)[..., None, None] * active
    axes = np.arange(3)
    stress[..., axes, axes] += pressure[..., None]
    return stress
