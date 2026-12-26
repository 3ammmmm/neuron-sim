"""Layout conversions shared by the glue of the ``stress`` option of the FEM advance."""

import numpy as np

from neuron_sim.fem.wiring._advance import uniform_dt


def per_tet(value, inputs, tail=()):
    """``value`` as a ``(tet, *tail)`` array in the advance's real dtype (a scalar or one row is repeated)."""
    shape = (len(inputs['tets']), *tail)
    return np.ascontiguousarray(np.broadcast_to(np.asarray(value, dtype=inputs['position'].dtype), shape))


def per_env_rows(value, shape, dtype=None):
    """``value`` broadcast to the whole-batch ``shape`` (env first), so that one environment's row can be sliced."""
    return np.broadcast_to(np.asarray(value, dtype=dtype), shape)


def masked(inputs, **arrays):
    """The ``(env, tet, ...)`` arrays with the slots of elements that are not valid set to zero."""
    valid = np.asarray(inputs['valid'])
    return {name: np.where(valid.reshape(valid.shape + (1,) * (value.ndim - 2)), value, 0)
            for name, value in arrays.items()}


def per_env(call, inputs, *names):
    """Call ``call(row, dt)`` once per environment and stack the named outputs along the env axis.

    ``row`` slices the env axis; ``dt`` is that environment's scalar step (``dt[env, 0]``). A ``dt`` that is not
    uniform within each environment is refused (``_advance.uniform_dt``).
    """
    dt = uniform_dt(inputs['dt'], 'fem step option')
    results = [call(slice(env, env + 1), dt[env]) for env in range(len(inputs['position']))]
    return {name: np.concatenate([getattr(result, name) for result in results]) for name in names}
