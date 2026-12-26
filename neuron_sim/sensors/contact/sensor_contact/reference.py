# Copyright 2023 DeepMind Technologies Limited
# Adapted from https://github.com/google-deepmind/mujoco; upstream terms apply to the original portions.
# Upstream files: mjx/mujoco/mjx/_src/sensor.py (MuJoCo 4.1.0).
# Changes: batched C matching and reductions.
"""Read all CONTACT stages together from assembled contact and solver slots."""

import numpy as np

from neuron_sim.sensors.core.sensor.static import table
from neuron_sim.sensors.contact.sensor_contact.static import BINDING, RECORD_SIZE, groups, mesh_planes
from neuron_sim.contact.core.contact_force import contact_force
from neuron_sim.primitives.vector_math.reference import quat_to_mat
from neuron_sim.sensors.core.sensor.reference import put
from neuron_sim.types import Data, DisableBit, GeomType, Model


def _inside(m, d, site):
    kind, size = m.site_type[site], m.site_size[site]
    delta = d.contact_pos - d.site_xpos[:, site, None]
    if kind == GeomType.SPHERE:
        return (delta * delta).sum(-1) < size[0] ** 2
    local = np.einsum('eij,eki->ekj', d.site_xmat[:, site], delta)
    height = np.abs(local[..., 2])
    radial = (local[..., :2] ** 2).sum(-1)
    if kind == GeomType.CAPSULE:
        return radial + np.maximum(height - size[1], 0) ** 2 < size[0] ** 2
    if kind == GeomType.CYLINDER:
        return (height < size[1]) & (radial < size[0] ** 2)
    if kind == GeomType.ELLIPSOID:
        return (local ** 2 / size ** 2).sum(-1) < 1
    if kind == GeomType.BOX:
        return (np.abs(local) < size).all(-1)
    if kind == GeomType.PLANE:
        return local[..., 2] < 0
    if kind == GeomType.MESH:
        mesh = m.site_dataid[site]
        if mesh < 0 or not m.mesh_polynum[mesh]:
            return np.zeros(height.shape, bool)
        normals, bounds = mesh_planes(m, mesh)
        point = (local - m.mesh_pos[mesh]) @ quat_to_mat(m.mesh_quat[mesh])
        return (np.abs(point) <= size).all(-1) & (point @ normals.T <= bounds).all(-1)
    raise NotImplementedError(f'CONTACT site type {kind}')


def _velocity(m, d):
    body = m.geom_bodyid[np.maximum(d.contact_geom, 0)]
    env = np.arange(d.nenv)[:, None, None]
    velocity = d.cvel[env, body]
    offset = d.contact_pos[..., None, :] - d.subtree_com[env, m.body_rootid[body]]
    angular = velocity[..., :3]
    linear = velocity[..., 3:] + np.cross(angular, offset)
    return tuple(np.einsum('...ij,...j->...i', d.contact_frame, value[..., 1, :] - value[..., 0, :])
                 for value in (linear, angular))


def _select(key, matched, num):
    """Stable top-num; the kernel must equivalently mask each successive first minimum."""
    return np.argsort(np.where(matched, key, np.inf), axis=1, kind='stable')[:, :num]


def _net(d, matched, flip, wrench, found):
    local = np.where(matched[..., None], np.where(flip[..., None], -wrench, wrench), 0)
    weight = np.linalg.norm(local[..., :3], axis=-1, keepdims=True)
    point = (weight * d.contact_pos).sum(1) / np.maximum(weight.sum(1), 1e-15)
    force = np.einsum('...ij,...i->...j', d.contact_frame, local[..., :3])
    torque = np.einsum('...ij,...i->...j', d.contact_frame, local[..., 3:])
    torque += np.cross(d.contact_pos - point[:, None], force)
    result = np.zeros((d.nenv, RECORD_SIZE), dtype=d.dtype)
    result[:, 0] = found
    result[:, 1:4] = force.sum(1)
    result[:, 4:7] = torque.sum(1)
    result[:, 8:11] = point
    result[:, 11] = result[:, 15] = found > 0
    return result


def run(m: Model, d: Data) -> Data:
    if m.opt.disableflags & DisableBit.SENSOR:
        return d
    m = m.cast(d.dtype)
    layout = table(m, BINDING.sensor_types)
    if not layout.sensor_id.size:
        return d
    if m.nflex:
        raise NotImplementedError('CONTACT flex contacts')
    geom, specs, need_velocity, need_force = groups(m, layout)
    output = np.zeros((d.nenv, layout.address.size), dtype=d.dtype)
    if not d.nenv or not d.contact_cand.shape[1]:
        return put(d, layout, output)
    cand = np.maximum(d.contact_cand, 0)
    swapped = d.contact_geom[..., 0] != geom[cand, 0]
    records = np.zeros((*cand.shape, RECORD_SIZE), dtype=d.dtype)
    wrench = records[..., 1:7]
    if need_force:
        wrench[:] = contact_force(m, d)
    records[..., 7] = d.contact_dist
    records[..., 8:11] = d.contact_pos
    records[..., 11:14] = d.contact_frame[..., 0, :]
    records[..., 14:17] = d.contact_frame[..., 1, :]
    if need_velocity:
        records[..., 17:20], records[..., 20:23] = _velocity(m, d)
    keys = (d.dtype.type(0), d.contact_dist, -(wrench[..., :3] ** 2).sum(-1))
    for group in specs:
        regular, reverse = group.regular[cand], group.reverse[cand]
        matched = (d.contact_cand >= 0) & (regular | reverse)
        if group.site >= 0:
            matched &= _inside(m, d, group.site)
        flip = ~np.where(swapped, reverse, regular)
        found = matched.sum(1)
        packed = np.zeros((d.nenv, group.num, RECORD_SIZE), dtype=d.dtype)
        if group.reduction == 3:
            packed[:, 0] = _net(d, matched, flip, wrench, found)
        else:
            ids = _select(keys[group.reduction], matched, group.num)
            values = np.take_along_axis(records, ids[..., None], axis=1)
            values[..., 0] = found[:, None]
            sign = np.where(np.take_along_axis(flip, ids, axis=1), -1, 1).astype(d.dtype)
            values[..., (3, 6, 19, 22)] *= sign[..., None]
            values[..., 11:17] *= sign[..., None]
            active = np.take_along_axis(matched, ids, axis=1)
            packed[:, :ids.shape[1]] = np.where(active[..., None], values, 0)
        output[:, group.destination] = packed.reshape(d.nenv, -1)[:, group.source]
    return put(d, layout, output)
