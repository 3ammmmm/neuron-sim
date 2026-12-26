"""Point loads mapped through task Jacobians to generalized forces and power: ``sim.query("task_wrench_view", ...)``.

Binds the simulation's ``qvel``. The task Jacobians are the caller's ``jacp`` and ``jacr``
``(nenv, T, nv, 3)`` at the caller's task ``points`` ``(nenv, T, 3)``, or, with ``body_ids`` ``(T,)`` (ids or names),
the Jacobians of points on those bodies from the operator ``support`` (``jac``, NumPy reference, on the
host) at the current ``subtree_com`` and ``cdof``; ``points`` default to the bodies' centres of mass
``xipos`` and the task axes ``axes`` ``(nenv, T, 3, 3)`` to the body frames ``xmat``. Nothing is applied
to the state.
"""

from types import SimpleNamespace

import numpy as np

from neuron_sim import ops
from neuron_sim.sensors.wiring import _frames

NAME = 'task_wrench_view'


def run(sim, qvel, xipos, xmat, subtree_com, cdof, device, *, task_ids, point, wrench, body_ids=None, points=None,
        jacp=None, jacr=None, axes=None, local=False, env_ids=None):
    """Map loads ``wrench`` ``(nenv, S, 6)`` (force, moment) at ``point`` ``(nenv, S, 3)`` on tasks ``task_ids``.

    ``task_ids`` is ``(nenv, S)`` or ``(S,)`` for every environment; ``point`` ``(S, 3)`` and ``wrench``
    ``(S, 6)`` likewise. ``local`` and ``env_ids`` are those of the operator (``local`` needs task axes).
    Returns ``TaskWrenchView``.
    """
    nenv, dtype = qvel.shape[0], qvel.dtype
    if jacp is None:
        if body_ids is None or jacr is not None:
            raise ValueError(f'{NAME}: give jacp, jacr and points, or body_ids')
        body_ids = _frames.element_ids('body', body_ids, xipos.shape[1], sim._model)
        points = xipos[:, body_ids] if points is None else points
        axes = xmat[:, body_ids] if axes is None else axes
        model = sim._model.cast(dtype)
        jacp, jacr = ops.reference('support', 'jac')(model, SimpleNamespace(subtree_com=subtree_com, cdof=cdof),
                                                       np.asarray(points, dtype), body_ids)
    elif jacr is None or points is None or body_ids is not None:
        raise ValueError(f'{NAME}: give jacp, jacr and points, or body_ids')
    jacp, jacr, points = (np.ascontiguousarray(np.asarray(value, dtype)) for value in (jacp, jacr, points))
    task_ids = np.asarray(task_ids)
    task_ids = np.ascontiguousarray(np.broadcast_to(task_ids, (nenv, *task_ids.shape[-1:])))
    slots = task_ids.shape
    point = np.ascontiguousarray(np.broadcast_to(np.asarray(point, dtype), (*slots, 3)))
    wrench = np.ascontiguousarray(np.broadcast_to(np.asarray(wrench, dtype), (*slots, 6)))
    axes = None if axes is None else np.ascontiguousarray(np.asarray(axes, dtype))
    return ops.run(NAME, jacp, jacr, points, qvel, task_ids, point, wrench, local=local, xmat=axes, env_ids=env_ids,
                   device=device)
