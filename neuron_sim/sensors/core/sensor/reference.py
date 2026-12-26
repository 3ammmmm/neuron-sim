# Copyright 2023 DeepMind Technologies Limited
# Adapted from https://github.com/google-deepmind/mujoco; upstream terms apply to the original portions.
# Upstream files: mjx/mujoco/mjx/_src/sensor.py (MuJoCo 4.1.0).
# Changes: batched NumPy, static loops.
"""Common sensor plumbing; physical sensor computations belong to the family modules."""

import numpy as np

from neuron_sim.sensors.core.sensor.static import BINDING as BINDING
from neuron_sim.sensors.core.sensor.static import frame_groups, table
from neuron_sim.primitives.vector_math.reference import quat_inv, quat_mul
from neuron_sim.types import Data, DisableBit, Model, ObjType, SensorType


def _values(layout, values):
    if not isinstance(values, np.ndarray) or values.ndim != 2 or values.shape[1] != len(layout.address):
        raise ValueError("sensor values must have shape (nenv, len(table.address))")


def put(d, table, values):
    """Write packed components only to this layout's addresses, without mutation."""
    _values(table, values)
    if values.shape[0] != d.nenv or values.dtype != d.dtype:
        raise ValueError("sensor values must match Data's environment count and dtype")
    sensordata = d.sensordata.copy()
    sensordata[:, table.address] = values
    return d.replace(sensordata=sensordata)


def apply_cutoff(table, values):
    """C apply_cutoff: positive data has no lower clamp; contact/fromto bypass."""
    _values(table, values)
    cutoff = table.component_cutoff.astype(values.dtype, copy=False)
    return np.where(table.cutoff_real, np.clip(values, -cutoff, cutoff),
                    np.where(table.cutoff_positive, np.minimum(values, cutoff), values))


def frame(m, d, objtype, objid):
    """Return batched (pos, mat, quat) in requested order, including world (-1).

    BODY uses the inertia frame. Camera quaternion follows C get_xquat, even
    for tracking cameras whose cam_xmat need not equal this quaternion's matrix.
    """
    shape, groups = frame_groups(m, objtype, objid)
    count = int(np.prod(shape)) if shape else 1
    pos = np.zeros((d.nenv, count, 3), dtype=d.dtype)
    mat = np.broadcast_to(np.eye(3, dtype=d.dtype), (d.nenv, count, 3, 3)).copy()
    quat = np.zeros((d.nenv, count, 4), dtype=d.dtype)
    quat[..., 0] = 1
    for kind, indices, ids in groups:
        if kind == ObjType.UNKNOWN:
            continue
        if kind == ObjType.BODY:
            positions, matrices = d.xipos[:, ids], d.ximat[:, ids]
            quaternions = quat_mul(d.xquat[:, ids], m.body_iquat[ids])
        elif kind == ObjType.XBODY:
            positions, matrices, quaternions = d.xpos[:, ids], d.xmat[:, ids], d.xquat[:, ids]
        elif kind == ObjType.GEOM:
            positions, matrices = d.geom_xpos[:, ids], d.geom_xmat[:, ids]
            quaternions = quat_mul(d.xquat[:, m.geom_bodyid[ids]], m.geom_quat[ids])
        elif kind == ObjType.SITE:
            positions, matrices = d.site_xpos[:, ids], d.site_xmat[:, ids]
            quaternions = quat_mul(d.xquat[:, m.site_bodyid[ids]], m.site_quat[ids])
        else:
            positions, matrices = d.cam_xpos[:, ids], d.cam_xmat[:, ids]
            quaternions = quat_mul(d.xquat[:, m.cam_bodyid[ids]], m.cam_quat[ids])
        pos[:, indices], mat[:, indices], quat[:, indices] = positions, matrices, quaternions
    return (pos.reshape((d.nenv, *shape, 3)), mat.reshape((d.nenv, *shape, 3, 3)),
            quat.reshape((d.nenv, *shape, 4)))


def to_ref(kind, value, reference):
    """World -> reference coordinates, [env,...,xyz/wxyz]; axes are directions."""
    pos, mat, quat = reference
    if kind == SensorType.FRAMEQUAT:
        return quat_mul(quat_inv(quat), value)
    if kind == SensorType.FRAMEPOS:
        value = value - pos
    elif kind not in (SensorType.FRAMEXAXIS, SensorType.FRAMEYAXIS, SensorType.FRAMEZAXIS):
        raise ValueError(f"not a pose sensor: {kind}")
    return np.einsum('...ji,...j->...i', mat, value)


def _motion(m, d, objtype, objid, acceleration):
    shape, groups = frame_groups(m, objtype, objid)
    result = np.zeros((d.nenv, int(np.prod(shape)), 6), dtype=d.dtype)
    fields = {ObjType.BODY: ('xipos', None), ObjType.XBODY: ('xpos', None),
              ObjType.GEOM: ('geom_xpos', 'geom_bodyid'), ObjType.SITE: ('site_xpos', 'site_bodyid'),
              ObjType.CAMERA: ('cam_xpos', 'cam_bodyid')}
    for kind, indices, ids in groups:
        if kind == ObjType.UNKNOWN:
            continue
        posfield, owners = fields[kind]
        body = ids if owners is None else getattr(m, owners)[ids]
        offset = getattr(d, posfield)[:, ids] - d.subtree_com[:, m.body_rootid[body]]
        moving = m.body_dofnum[m.body_weldid[body]] != 0
        velocity = d.cvel[:, body]
        angular = velocity[..., :3]
        linear = velocity[..., 3:] + np.cross(angular, offset)
        if acceleration:
            acc = d.cacc[:, body]
            result[:, indices, :3] = acc[..., :3]
            result[:, indices, 3:] = (acc[..., 3:] + np.cross(acc[..., :3], offset)
                                      + np.where(moving[:, None], np.cross(angular, linear), 0))
        else:
            result[:, indices, :3] = np.where(moving[:, None], angular, 0)
            result[:, indices, 3:] = np.where(moving[:, None], linear, 0)
    return result.reshape((d.nenv, *shape, 6))


def object_velocity(m, d, objtype, objid):
    """[env,*objects,6], world angular then linear velocity at the object origin, not tree COM."""
    return _motion(m, d, objtype, objid, False)


def object_acceleration(m, d, objtype, objid):
    """[env,*objects,6], world angular then classical linear acceleration at the object origin."""
    return _motion(m, d, objtype, objid, True)


def run_family(m, d, stage, handlers):
    """Invoke handler(m, d, type_table) -> packed (nenv, ncomponent) values.

    stage is the C stage integer (0=none, 1=pos, 2=vel, 3=acc). Only types
    owned by handlers are touched; other families retain their sensor slots.
    """
    if m.opt.disableflags & DisableBit.SENSOR:
        return d
    for kind, handler in handlers.items():
        layout = table(m, (kind,), stage)
        if not len(layout.sensor_id):
            continue
        if handler is None:
            raise NotImplementedError(f"sensor type {SensorType(kind).name}, stage {stage}")
        d = put(d, layout, apply_cutoff(layout, handler(m, d, layout)))
    return d


def run(m: Model, d: Data) -> Data:
    """Common module has no physical handlers; family modules supply those."""
    if m.opt.disableflags & DisableBit.SENSOR:
        return d
    if m.nsensor:
        kinds = ", ".join(str(int(kind)) for kind in m.sensor_type)
        raise NotImplementedError(f"sensor handlers required for types {kinds}; use run_family")
    return d
