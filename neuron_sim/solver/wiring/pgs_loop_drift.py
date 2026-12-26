"""Binds the connect equalities of a free-body model to pgs_loop_drift and corrects qpos."""

import numpy as np

from neuron_sim import ops
from neuron_sim.primitives.vector_math import reference as _math
from neuron_sim.solver.core import iterative_step_state as _iss
from neuron_sim.solver.wiring import _coordinates
from neuron_sim.types import EqType, ObjType


def _links(model):
    """Connect equality ids, their (link, 2) bodies and anchors in body axes from each body's origin."""
    ids = np.flatnonzero(np.asarray(model.eq_type) == EqType.CONNECT)
    if not len(ids):
        raise ValueError('pgs_loop_drift: the model has no connect equality')
    site = np.asarray(model.eq_objtype)[ids] == ObjType.SITE
    bodies, anchors = [], []
    for objects, data in ((model.eq_obj1id, model.eq_data[:, :3]), (model.eq_obj2id, model.eq_data[:, 3:6])):
        body, anchor = np.asarray(objects)[ids].copy(), np.asarray(data)[ids].copy()
        anchor[site] = model.site_pos[body[site]]
        body[site] = model.site_bodyid[body[site]]
        bodies.append(body)
        anchors.append(anchor)
    return ids, np.stack(bodies, axis=1), np.stack(anchors, axis=1)


def _records(sim):
    """The per-environment body records the step uses (mass, centre of mass, body-frame inertia), or None.

    They are declared by ``ns.rigid.Options(body_override=...)`` or ``ns.randomize.Options(mass=..., com=...,
    shape=...)`` and read from the current state on every device.
    """
    from neuron_sim.rigid.core.body_override_com_pos.static import body_records

    found = body_records(sim._model, strict=False)
    if found is None:
        return None
    values = sim.read(*found[1])
    return tuple(np.asarray(values[name]) for name in found[1])


def _body_rows(values, bodies):
    """Rows ``bodies`` of a model array (nbody, ...) or of a per-environment record (nenv, nbody, ...)."""
    return values[bodies] if values.ndim == 2 else values[:, bodies]


def run(sim, qpos, eq_active, xipos, xquat, *, beta, max_speed, iterations):
    """Close the drift of the point (connect) equalities in ``qpos`` without changing ``qvel``.

    Needs a model whose joints are all free joints and whose other bodies are fixed to the world.
    Poses of the free bodies come from ``qpos`` (after the step's integration), those of the fixed
    bodies from the step's kinematics. Inverse mass, body-frame inverse inertia and centre of mass come
    from the model, or from the per-environment body records when the step uses them
    (``ns.rigid.Options(body_override=...)``, ``ns.randomize.Options``); anchors are the equality
    anchors (or sites) relative to each body's centre of mass. A link
    is enabled while its equality is active. Returns the corrected ``qpos`` with the operator's
    ``LoopDriftResult``.

    It runs after the rigid step on the generalized solve's connect equalities; it does not replace the
    drift correction (``beta``) of the maximal-coordinate joint step (``maximal_joint_step`` of the
    constraint topic, selected through ``ns.rigid.Options(maximal=...)``), which keeps its own.
    """
    dtype = qpos.dtype
    model = sim._model.cast(dtype)
    bodies, qpos_address, _ = _coordinates.free_bodies(model, 'pgs_loop_drift', rigid=True)
    ids, body_id, anchor = _links(model)
    found = _records(sim)
    coordinates = qpos_address[:, None] + np.arange(7)
    free = qpos[:, coordinates]
    orientation = _math.normalize(free[..., 3:])
    position, rotation = xipos.copy(), xquat.copy()
    if found is None:
        ipos = model.body_ipos
        local_anchor = anchor - model.body_ipos[body_id]
        inv_mass = np.zeros(model.nbody, dtype)
        inv_mass[bodies] = 1 / model.body_mass[bodies]
        axes = _math.quat_to_mat(model.body_iquat[bodies])
        inv_inertia = np.zeros((model.nbody, 3, 3), dtype)
        inv_inertia[bodies] = (axes / model.body_inertia[bodies, None, :]) @ axes.swapaxes(-1, -2)
    else:
        mass, ipos, inertia = (np.asarray(value, dtype) for value in found)
        local_anchor = anchor - ipos[:, body_id]
        inv_mass = np.zeros_like(mass)
        inv_mass[:, bodies] = np.divide(1, mass[:, bodies], out=np.zeros_like(mass[:, bodies]),
                                        where=mass[:, bodies] > 0)
        inv_inertia = np.zeros_like(inertia)
        inv_inertia[:, bodies] = _iss._inverse_tensor(inertia[:, bodies], np.ones(len(bodies), bool))
    position[:, bodies] = free[..., :3] + _math.rotate(_body_rows(ipos, bodies), orientation)
    rotation[:, bodies] = orientation
    still = np.zeros_like(xipos)
    result = ops.reference('pgs_loop_drift')(
        position, rotation, still, still.copy(), inv_mass, inv_inertia, body_id, local_anchor.astype(dtype),
        dtype.type(model.opt.timestep), beta, max_speed, int(iterations), valid=eq_active[:, ids])
    corrected = qpos.copy()
    turned = result.xquat[:, bodies]
    corrected[:, coordinates[:, :3]] = result.xpos[:, bodies] - _math.rotate(_body_rows(ipos, bodies), turned)
    corrected[:, coordinates[:, 3:]] = turned
    return {'qpos': corrected, 'error': result.error, 'impulse': result.impulse,
            'pseudo_velocity': result.pseudo_velocity, 'residual': result.residual}
