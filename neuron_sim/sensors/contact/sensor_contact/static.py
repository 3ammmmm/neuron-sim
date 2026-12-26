# Copyright 2023 DeepMind Technologies Limited
# Adapted from https://github.com/google-deepmind/mujoco; upstream terms apply to the original portions.
# Upstream files: mjx/mujoco/mjx/_src/sensor.py (MuJoCo 4.1.0).
# Changes: cached candidate and output maps; GEOM endpoints match by source geom on decomposed meshes.
"""Static CONTACT matching and packing shared with kernel builds."""

from dataclasses import dataclass

import numpy as np

from neuron_sim.contact.core.contact_params import make_contact_params
from neuron_sim.types import Binding, ObjType, SensorType

STAGES = ('mj_forward',)
BINDING = Binding(
    segment='sensor_contact',
    reads=('sensordata', 'contact_cand', 'contact_geom', 'contact_dist', 'contact_pos', 'contact_frame',
           'contact_friction', 'efc_active', 'efc_force', 'site_xpos', 'site_xmat', 'cvel', 'subtree_com'),
    writes=('sensordata',), sensor_types=(SensorType.CONTACT,),
)
FIELD_WIDTHS = (1, 3, 3, 1, 3, 3, 3, 3, 3)
RECORD_SIZE = sum(FIELD_WIDTHS)


@dataclass(frozen=True)
class Group:
    regular: np.ndarray
    reverse: np.ndarray
    site: int
    reduction: int
    num: int
    source: np.ndarray
    destination: np.ndarray


def _matches(m, geom, kind, index):
    if kind in (ObjType.UNKNOWN, ObjType.SITE):
        return np.ones(geom.shape, bool)
    if kind == ObjType.GEOM:
        # On a model with decomposed meshes a GEOM sensor names the first piece of its mesh; compare by source
        # geom so that the contacts of every piece match. Pieces share the body, so BODY and XBODY need nothing.
        source = m.arrays.get('geom_source')
        if source is None:
            return geom == index
        source = np.asarray(source).reshape(-1)
        return source[geom] == source[index]
    body = m.geom_bodyid[geom]
    if kind == ObjType.BODY:
        return body == index
    if kind == ObjType.XBODY:
        while np.any(body > index):
            body = np.where(body > index, m.body_parentid[body], body)
        return body == index
    raise NotImplementedError(f'CONTACT object type {kind}')


def _build(m, layout):
    geom = make_contact_params(m).geom
    fields = np.repeat(np.arange(len(FIELD_WIDTHS)), FIELD_WIDTHS)
    grouped = {}
    offset = 0
    for sensor in layout.sensor_id:
        spec, reduction = m.sensor_intprm[sensor, :2]
        if not 0 < spec < 1 << len(FIELD_WIDTHS) or reduction not in (0, 1, 2, 3):
            raise NotImplementedError(f'CONTACT data {spec}, reduction {reduction}')
        key = (m.sensor_objtype[sensor], m.sensor_objid[sensor], m.sensor_reftype[sensor],
               m.sensor_refid[sensor], reduction)
        columns = np.flatnonzero(spec & (1 << fields))
        dim = int(m.sensor_dim[sensor])
        num = dim // len(columns)
        source = np.arange(num)[:, None] * len(fields) + columns
        grouped.setdefault(key, []).append((source, np.arange(offset, offset + dim)))
        offset += dim

    groups = []
    for (obj, objid, ref, refid, reduction), entries in grouped.items():
        first = _matches(m, geom, obj, objid)
        second = _matches(m, geom, ref, refid)
        regular = first[:, 0] & second[:, 1]
        reverse = first[:, 1] & second[:, 0]
        site = objid if obj == ObjType.SITE else -1
        sources, destinations = zip(*entries, strict=True)
        groups.append(Group(regular, reverse, site, reduction, max(map(len, sources)),
                            np.concatenate(sources, axis=None), np.concatenate(destinations)))
    params = m.sensor_intprm[layout.sensor_id]
    need_velocity = np.any(params[:, 0] & (128 | 256))
    need_force = np.any(params[:, 0] & (2 | 4)) or np.any(params[:, 1] >= 2)
    return geom, tuple(groups), need_velocity, need_force


def groups(m, layout):
    return m.cache(('sensor_contact', 'groups'), lambda: _build(m, layout))


def mesh_planes(m, mesh):
    def build():
        faces = m.mesh_polyadr[mesh] + np.arange(m.mesh_polynum[mesh])
        normals = m.mesh_polynormal[faces]
        vertices = m.mesh_vertadr[mesh] + m.mesh_polyvert[m.mesh_polyvertadr[faces]]
        return normals, (normals * m.mesh_vert[vertices]).sum(-1)

    return m.cache(('sensor_contact', 'planes', mesh), build)
