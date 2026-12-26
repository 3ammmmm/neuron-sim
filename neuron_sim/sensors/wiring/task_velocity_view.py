"""Task-space velocity of one task per environment, split by DOF groups: ``sim.query("task_velocity_view", ...)``.

Binds the simulation's ``qvel``. The task Jacobians are the caller's ``jacp`` and ``jacr`` ``(nenv, T, nv, 3)``,
or, with ``body_ids`` ``(T,)`` (ids or names), the Jacobians of points on those bodies from the operator ``support``
(``jac``, NumPy reference, on the host) at the current ``subtree_com`` and ``cdof``; ``points``
``(nenv, T, 3)`` default to the bodies' centres of mass ``xipos``. ``task_ids`` (one per environment,
or one for all) and ``group_mask`` ``(G, nv)`` or ``(nenv, G, nv)`` are required; ``active`` and
``previous`` (the previous result: the caller carries it) as the operator documents them.
"""

from types import SimpleNamespace

import numpy as np

from neuron_sim import ops
from neuron_sim.sensors.wiring import _frames


def run(sim, qvel, xipos, subtree_com, cdof, device, task_ids, group_mask, body_ids=None, points=None, jacp=None,
        jacr=None, active=None, previous=None):
    nenv = len(qvel)
    if jacp is None:
        if body_ids is None:
            raise ValueError('task_velocity_view: give jacp and jacr, or body_ids')
        body_ids = _frames.element_ids('body', body_ids, xipos.shape[1], sim._model)
        points = xipos[:, body_ids] if points is None else points
        model = sim._model.cast(qvel.dtype)
        jacp, jacr = ops.reference('support', 'jac')(model, SimpleNamespace(subtree_com=subtree_com, cdof=cdof),
                                                       points, body_ids)
        jacp, jacr = np.ascontiguousarray(jacp), np.ascontiguousarray(jacr)
    task_ids = np.broadcast_to(np.asarray(task_ids), (nenv,)).copy()
    return ops.run('task_velocity_view', jacp, jacr, qvel, task_ids, group_mask, active=active, previous=previous,
                   device=device)
