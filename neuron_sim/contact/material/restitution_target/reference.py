"""Standalone normal restitution targets for supplied contact slots."""

import numpy as np


def restitution_target(
    normal_velocity: np.ndarray,
    restitution: np.ndarray,
    valid: np.ndarray,
    enabled: np.ndarray | bool = True,
) -> np.ndarray:
    """Return extra separation speed for valid, enabled, closing slots only.

    normal_velocity is pre-impact (v2 - v1) dot normal, shaped (nenv, nslot).
    Coefficients and boolean masks broadcast to that shape; the result retains
    the velocity dtype. No contact selection or velocity threshold is inferred.
    """
    closing = valid & enabled & (normal_velocity < 0)
    target = np.zeros_like(normal_velocity)
    return np.multiply(-normal_velocity, restitution, out=target, where=closing)
