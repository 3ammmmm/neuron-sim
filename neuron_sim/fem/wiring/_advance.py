"""Checks, layout conversions and the device shared by the glue of the step options of the FEM advance."""

import numpy as np


def refuse_loads(name, inputs, acceleration=False):
    """Raise when the advance would have to drop a load the operator does not take.

    ``external_force`` must be zero; with ``acceleration=True`` the body acceleration too.
    """
    if np.any(inputs['external_force']):
        raise ValueError(f'{name} takes no external_force; it was written or added by a load term')
    if acceleration and np.any(inputs['acceleration']):
        raise ValueError(f'{name} takes no body acceleration; set acceleration to zero')


def uniform_dt(dt, name='fem'):
    """The time step of each environment, ``dt[:, 0]`` (env,), after checking that ``dt`` (env, node) is uniform.

    The elastic advance takes a step per node, but the terms, the step options and the queries take one step
    per environment. A ``dt`` that differs between the nodes of one environment is refused with ``ValueError``
    rather than read at node 0; hold a node with ``fixed``, not with a zero ``dt``.
    """
    dt = np.asarray(dt)
    if dt.ndim == 2 and dt.shape[1] and np.any(dt != dt[:, :1]):
        raise ValueError(f'{name}: the FEM field dt must be uniform within each environment; the terms, step '
                         'options and queries take one step per environment (hold a node with fixed, not dt = 0)')
    return dt[:, 0]


def step(inputs, name='fem step option'):
    """The time step of each environment, ``dt[:, 0]`` (env,); a ``dt`` not uniform per environment is refused."""
    return uniform_dt(inputs['dt'], name)


def axes(mask):
    """An (env, node) mask as (env, node, 1), so that it broadcasts over xyz."""
    return np.asarray(mask)[..., None]


def device(inputs):
    """The device the option runs its operator on: ``'sim'`` on device simulator, else ``'reference'``.

    The FEM advance puts it in ``inputs['device']``; ``ops.run`` then launches the kernel in the
    simulator or calls the NumPy reference, and never substitutes one for the other.
    """
    return inputs.get('device', 'reference')
