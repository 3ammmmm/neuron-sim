# Copyright 2023 DeepMind Technologies Limited
# Adapted from https://github.com/google-deepmind/mujoco; upstream terms apply to the original portions.
# Upstream files: mjx/mujoco/mjx/_src/constraint.py (MuJoCo 4.1.0).
# Changes: batched environments and condim groups.
"""Assemble just the rows owned by elliptic contact cones."""

import numpy as np

from neuron_sim.constraint.contact_rows.constraint_contact_elliptic.static import BINDING as BINDING
from neuron_sim.constraint.contact_rows.constraint_contact_elliptic.static import groups
from neuron_sim.primitives.support.reference import jac
from neuron_sim.types import Data, Model


def _jacobians(model, data, group, cand, local):
    points = data.contact_pos[:, group.slots]
    count = group.candidates.size
    direct = points.shape[1] == count and np.all((cand < 0) | (cand == group.candidates))
    if not direct:
        by_candidate = np.zeros((data.nenv, count + 1, 3), dtype=points.dtype)
        np.put_along_axis(by_candidate, np.where(cand < 0, count, local)[..., None], points, axis=1)
        points = by_candidate[:, :count]
    first_pos, first_rot = jac(model, data, points, group.bodies[:, 0])
    second_pos, second_rot = jac(model, data, points, group.bodies[:, 1])
    pos, rot = second_pos - first_pos, second_rot - first_rot
    if not direct:
        index = local[..., None, None]
        pos = np.take_along_axis(pos, index, axis=1)
        rot = np.take_along_axis(rot, index, axis=1)
    frame = data.contact_frame[:, group.slots]
    frame = np.where((data.contact_geom[:, group.slots, 0] == group.first_geom[local])[..., None, None], frame, -frame)
    linear = frame @ pos.swapaxes(-1, -2)
    if group.dim == 3:
        return linear
    return np.concatenate((linear, frame[..., :group.dim - 3, :] @ rot.swapaxes(-1, -2)), axis=-2)


def run(m: Model, d: Data) -> Data:
    layout = groups(m)
    if not layout:
        return d
    output = {name: getattr(d, name).copy() for name in BINDING.writes}
    for group in layout:
        slots, dim = group.slots, group.dim
        cand = d.contact_cand[:, slots]
        local = np.searchsorted(group.candidates, cand)
        dist, margin = d.contact_dist[:, slots], d.contact_includemargin[:, slots]
        active = (dist < margin) & (cand >= 0) & group.movable[local]
        normal = group.normal
        friction = np.where(active[..., None], d.contact_friction[:, slots, :dim - 1], 1)
        weight = group.weight[local]
        tangent = weight[..., None] / max(m.opt.impratio, 1e-15) * np.square(friction[..., :1] / friction)
        solref = d.contact_solref[:, slots]
        override = d.contact_solreffriction[:, slots]
        friction_ref = np.where(np.any(override, axis=-1, keepdims=True), override, solref)
        shape = (*dist.shape, dim)
        fields = dict(
            efc_J=_jacobians(m, d, group, cand, local), efc_pos=dist[..., None] * normal,
            efc_margin=margin[..., None] * normal, efc_frictionloss=np.zeros(shape, d.dtype),
            efc_active=np.broadcast_to(active[..., None], shape),
            efc_pos_imp=np.broadcast_to((dist - margin)[..., None], shape),
            efc_invweight=np.concatenate((weight[..., None], tangent), axis=-1),
            efc_solref=np.where(normal[:, None], solref[..., None, :], friction_ref[..., None, :]),
            efc_solimp=np.broadcast_to(d.contact_solimp[:, slots, None, :], (*shape, 5)),
        )
        for name, values in fields.items():
            mask = active.reshape(*active.shape, *((1,) * (values.ndim - 2)))
            packed = np.where(mask, values, 0).reshape(d.nenv, dist.shape[1] * dim, *values.shape[3:])
            output[name][:, group.rows] = packed
    return d.replace(**output)
