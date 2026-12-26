"""Experimental two-material restitution rules, with no engine default."""

import numpy as np


def restitution_mix(
    restitution1: np.ndarray,
    restitution2: np.ndarray,
    valid: np.ndarray,
    rule: str,
) -> np.ndarray:
    """Mix floating coefficients into the (nenv, nslot) boolean mask's shape.

    Each side broadcasts independently: (nslot,) is shared across environments,
    (nenv, 1) is shared across slots, and (nenv, nslot) varies along both axes.
    Choose min, max, mean (arithmetic), or product. Invalid slots return zero.
    """
    match rule:
        case "min":
            combine = np.minimum
        case "max":
            combine = np.maximum
        case "mean":
            combine = np.add
        case "product":
            combine = np.multiply
        case _:
            raise ValueError(f"Unknown restitution mix rule: {rule!r}")

    mixed = np.zeros(valid.shape, dtype=np.result_type(restitution1, restitution2))
    combine(restitution1, restitution2, out=mixed, where=valid)
    if rule == "mean":
        mixed *= 0.5
    return mixed
