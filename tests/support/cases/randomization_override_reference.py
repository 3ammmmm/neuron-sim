"""One MuJoCo C step with caller-supplied, identity-addressed model parameters."""

from copy import copy

import mujoco
import numpy as np

MATERIAL = ('geom_friction', 'geom_solref', 'geom_solimp')
PARAMETERS = ('body_mass', 'body_ipos', 'body_inertia', *MATERIAL)
STATE = ('qpos', 'qvel', 'time', 'qacc_warmstart')
FORWARD = ('qacc', 'qacc_smooth', 'qfrc_actuator', 'qfrc_bias', 'qfrc_constraint', 'qfrc_passive', 'qfrc_smooth')


def _rows(source, ids):
    keys = np.asarray(source['env_ids'])
    if keys.ndim != 1 or keys.dtype.kind not in 'iu' or len(np.unique(keys)) != len(keys):
        raise ValueError('expected unique integer environment identities')
    index = {int(key): row for row, key in enumerate(keys)}
    if any(int(key) not in index for key in ids):
        raise ValueError('missing environment identity')
    return np.array([index[int(key)] for key in ids], dtype=np.intp)


def _install(model, batch, row):
    model.body_mass[:] = batch['body_mass'][row]
    model.body_ipos[:] = batch['body_ipos'][row]
    for body in range(1, model.nbody):
        tensor = batch['body_inertia'][row, body].astype(float)
        if np.array_equal(tensor, np.diag(tensor.diagonal())):
            model.body_inertia[body] = tensor.diagonal()
            model.body_iquat[body] = (1, 0, 0, 0)
            continue
        moments, axes = np.linalg.eigh(tensor)
        if np.linalg.det(axes) < 0:
            axes[:, 2] *= -1
        model.body_inertia[body] = moments
        mujoco.mju_mat2Quat(model.body_iquat[body], axes.ravel())
    for name in MATERIAL:
        getattr(model, name)[:] = batch[name][row]


def randomization_override_step(model, env_ids, selected, previous, overrides):
    """Return a fresh batch in requested ID order, usable as the next previous.

    Both records carry env_ids and absolute parameters in model order (including
    world), with full body-frame central tensors. previous also carries STATE and
    optional controls/loads. selected follows env_ids; randomize_step already retains old
    parameters on rejected or draw-only rows. Counts are supplied, never drawn.
    Compile bodies whose inertial frame can move with simple="false".
    """
    ids, selected = np.asarray(env_ids), np.asarray(selected)
    if ids.ndim != 1 or ids.dtype.kind not in 'iu' or len(np.unique(ids)) != len(ids):
        raise ValueError('expected unique integer environment identities')
    if selected.dtype != bool or selected.shape != ids.shape:
        raise ValueError('expected one selection bit per environment')
    old, new = _rows(previous, ids), _rows(overrides, ids[selected])
    dtype = previous['qpos'].dtype
    if dtype not in (np.float32, np.float64):
        raise ValueError('expected float32 or float64 state')
    result = {'env_ids': ids.copy()}
    for name in PARAMETERS:
        shape = (model.nbody, 3, 3) if name == 'body_inertia' else getattr(model, name).shape
        for source in (previous, overrides):
            if source[name].shape != (len(source['env_ids']), *shape) or source[name].dtype != dtype:
                raise ValueError(f'invalid layout for {name}')
        result[name] = previous[name][old]
        result[name][selected] = overrides[name][new]
    if 'counts' in previous:
        result['counts'] = previous['counts'][old]
        if selected.any():
            result['counts'][selected] = overrides['counts'][new]
    inputs = (*STATE, *(name for name in ('act', 'ctrl', 'qfrc_applied', 'xfrc_applied') if name in previous))
    template = mujoco.MjData(model)
    for name in inputs:
        shape = (len(previous['env_ids']), *np.shape(getattr(template, name)))
        if previous[name].shape != shape or previous[name].dtype != dtype:
            raise ValueError(f'invalid layout for {name}')
        result[name] = previous[name][old]
    for name in FORWARD:
        result[name] = np.empty((len(ids), model.nv), dtype)
    for row in range(len(ids)):
        local = copy(model)
        _install(local, result, row)
        data = mujoco.MjData(local)
        mujoco.mj_setConst(local, data)
        for name in inputs:
            setattr(data, name, result[name][row])
        mujoco.mj_step(local, data)
        for name in (*inputs, *FORWARD):
            result[name][row] = getattr(data, name)
    return result
