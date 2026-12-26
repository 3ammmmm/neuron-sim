"""Per-group calls and broadcasts shared by the SPH glue.

The SPH step evaluates each group of environments that share a support radius with one call of
its operators, the radius being the kernel radius. ``by_support`` does the same for an operator
that takes one scalar radius.
"""

import numpy as np

__all__ = ['by_environment', 'by_particle', 'by_support']


def by_support(support, call):
    """Call ``call(rows, radius)`` once per distinct value of ``support`` (E,) and join the results.

    ``rows`` is the boolean mask of the group's environments. Each call returns a mapping of arrays
    whose first axis is the group's environments; the result holds the full-batch arrays by name.
    """
    joined = {}
    for radius in np.unique(support):
        rows = support == radius
        for name, block in call(rows, radius).items():
            block = np.asarray(block)
            if name not in joined:
                joined[name] = np.zeros((len(support), *block.shape[1:]), block.dtype)
            joined[name][rows] = block
    return joined


def by_particle(value, shape, dtype):
    """A scalar or ``(E, N)`` value as an ``(E, N)`` array of ``dtype``."""
    return np.broadcast_to(np.asarray(value, dtype), shape)


def by_environment(value, nenv, dtype):
    """A scalar or ``(E,)`` value as an ``(E,)`` array of ``dtype``."""
    return np.broadcast_to(np.asarray(value, dtype), (nenv,))
