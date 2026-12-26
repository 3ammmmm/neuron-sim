"""Two-sided limit margins and predicted violations of hinge and slide joints: ``sim.query("view_joint_margins", ...)``.

Binds the simulation's ``qpos``, ``qvel`` and its model's joint ranges. ``horizon`` (prediction time,
scalar or per environment) is required and cast to the state precision; ``env_ids`` and ``joint_ids`` as
the operator documents them. A selected joint whose ``qpos`` or ``qvel`` is not finite in an environment
(its state blew up) reads ``valid`` False, NaN ``margin``, ``approach_speed`` and ``predicted_qpos`` and no
predicted violation there; the other entries are read as usual, so one environment does not stop the batch.
"""

from types import SimpleNamespace

import numpy as np

from neuron_sim import ops
from neuron_sim.types import JointType


def _clean(values):
    return np.where(np.isfinite(values), values, 0).astype(values.dtype)


def run(sim, qpos, qvel, device, horizon, env_ids=None, joint_ids=None):
    nenv, dtype = len(qpos), qpos.dtype
    model = sim._model.cast(dtype)
    finite = bool(np.isfinite(qpos).all() and np.isfinite(qvel).all())
    # The operator refuses any non-finite selected state, so it reads zeros there and those entries are
    # blanked afterwards.
    data = SimpleNamespace(nenv=nenv, dtype=dtype, qpos=qpos if finite else _clean(qpos),
                           qvel=qvel if finite else _clean(qvel))
    horizon = np.broadcast_to(np.asarray(horizon, dtype), (nenv,)).copy()
    result = ops.run('view_joint_margins', model, data, horizon, env_ids=env_ids, joint_ids=joint_ids, device=device)
    if finite:
        return result
    # The selections passed the operator's checks, so they index safely here.
    envs = np.arange(nenv) if env_ids is None else np.asarray(env_ids, np.intp)
    if joint_ids is None:
        joints = np.flatnonzero((model.jnt_type == JointType.HINGE) | (model.jnt_type == JointType.SLIDE))
    else:
        joints = np.asarray(joint_ids, np.intp)
    bad = ~(np.isfinite(qpos[envs[:, None], model.jnt_qposadr[joints]])
            & np.isfinite(qvel[envs[:, None], model.jnt_dofadr[joints]]))
    if not bad.any():
        return result
    sides = bad[..., None]

    def blank(value, fill, mask):
        value = np.asarray(value)
        return np.where(mask, fill, value).astype(value.dtype)

    return result._replace(valid=blank(result.valid, False, sides), margin=blank(result.margin, np.nan, sides),
                           approach_speed=blank(result.approach_speed, np.nan, sides),
                           predicted_qpos=blank(result.predicted_qpos, np.nan, bad),
                           predicted_violation=blank(result.predicted_violation, False, sides))
