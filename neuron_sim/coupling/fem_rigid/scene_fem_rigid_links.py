"""Resolve explicit rigid attachments in a static, world-space FEM scene."""

from dataclasses import dataclass

import numpy as np

from neuron_sim.ops.operator import Operator
from neuron_sim.primitives.vector_math import reference as _math

OPERATOR = Operator(
    name="scene_fem_rigid_links",
    summary="Resolve explicit rigid attachments in a static, world-space FEM scene.",
    reference=(),
    kernel=(),
    static=(),
    host=("FemRigidLink", "parse_fem_rigid_links"),
    device_entry=None,
    status="reference",
    internal=False,
)

_TOL = 8 * np.finfo(np.float32).eps


@dataclass(frozen=True, eq=False)
class FemRigidLink:
    body_id: int
    asset: str
    tet: int
    nodes: np.ndarray
    weights: np.ndarray
    point: np.ndarray
    local_anchor: np.ndarray


def _fields(record, keys, label):
    if not isinstance(record, dict) or record.keys() != keys:
        raise ValueError(f'{label}: expected fields {sorted(keys)}')


def _real(value, shape, label):
    array = np.asarray(value)
    if array.dtype.kind not in 'iuf' or array.shape != shape:
        raise ValueError(f'{label}: expected real array of shape {shape}')
    with np.errstate(over='ignore'):
        array = array.astype(np.float32)
    if not np.isfinite(array).all():
        raise ValueError(f'{label}: expected finite float32 values')
    return array.astype(np.float64)


def _mesh(asset):
    _fields(asset, {'reference', 'tets'}, 'asset')
    reference = np.asarray(asset['reference'])
    if reference.ndim != 2:
        raise ValueError('expected reference (node, 3)')
    reference = _real(reference, (len(reference), 3), 'reference')
    tets = np.asarray(asset['tets'])
    if tets.ndim != 2 or tets.shape[1] != 4 or tets.dtype.kind not in 'iu' or not len(tets):
        raise ValueError('expected nonempty integer tets (tet, 4)')
    if not isinstance(asset['tets'], np.ndarray) and any(
        isinstance(node, (bool, np.bool_)) for row in asset['tets'] for node in row
    ):
        raise ValueError('boolean tet node index')
    if np.any(tets < 0) or np.any(tets >= len(reference)) or np.any(tets > np.iinfo(np.int32).max):
        raise ValueError('tet node index out of bounds')
    vertices = reference[tets]
    edges = vertices[:, 1:] - vertices[:, :1]
    scale = np.max(np.abs(edges), axis=2).prod(axis=1)
    if np.any(np.linalg.det(edges) <= _TOL * scale):
        raise ValueError('inverted or degenerate tetrahedron')
    return reference, tets.astype(np.int32)


def _material(link, vertices):
    if 'point' in link:
        point = _real(link['point'], (3,), 'point')
        tail = np.linalg.solve((vertices[1:] - vertices[0]).T, point - vertices[0])
        weights = np.r_[1 - tail.sum(), tail]
        if np.any(weights < -_TOL) or np.any(weights > 1 + _TOL):
            raise ValueError('point outside declared tetrahedron')
        weights = weights.clip(0, 1)
    else:
        weights = _real(link['weights'], (4,), 'weights')
        if np.any(weights < 0) or np.any(weights > 1) or abs(weights.sum() - 1) > _TOL:
            raise ValueError('weights must be in [0, 1] and sum to one')
    weights /= weights.sum()
    return weights, weights @ vertices


def parse_fem_rigid_links(scene: dict) -> list[FemRigidLink]:
    """Read a dict with named bodies, named assets and an ordered links list.

    bodies[name] = {xpos, xquat}: world COM and unit body-to-world wxyz.
    assets[name] = {reference, tets}: world nodes and positive zero-based cells.
    links[i] = {body, asset, tet, point} or {body, asset, tet, weights}.
    The world point is shared by both ends at rest. Body IDs follow dict order;
    nodes are asset-local int32 in cell order. Static float arrays are float32.
    """
    _fields(scene, {'bodies', 'assets', 'links'}, 'scene')
    for key in ('bodies', 'assets'):
        table = scene[key]
        if not isinstance(table, dict) or not all(isinstance(name, str) and name.strip() for name in table):
            raise ValueError(f'{key}: expected a dictionary with nonempty names')
    if not isinstance(scene['links'], list):
        raise ValueError('expected a list of links')

    bodies = {}
    for body_id, (name, body) in enumerate(scene['bodies'].items()):
        _fields(body, {'xpos', 'xquat'}, 'body')
        pos = _real(body['xpos'], (3,), 'xpos')
        quat = _real(body['xquat'], (4,), 'xquat')
        norm = np.linalg.norm(quat)
        if abs(norm - 1) > _TOL:
            raise ValueError('xquat must be a unit quaternion')
        bodies[name] = body_id, pos, _math.quat_inv(quat / norm)

    assets = {name: _mesh(asset) for name, asset in scene['assets'].items()}
    result = []
    for index, link in enumerate(scene['links']):
        material = 'point' if isinstance(link, dict) and 'point' in link else 'weights'
        _fields(link, {'body', 'asset', 'tet', material}, f'link {index}')
        for key, table in (('body', bodies), ('asset', assets)):
            if not isinstance(link[key], str) or link[key] not in table:
                raise ValueError(f'link {index}: unknown {key}')
        body_id, pos, inverse = bodies[link['body']]
        reference, tets = assets[link['asset']]
        tet = link['tet']
        if isinstance(tet, bool) or not isinstance(tet, (int, np.integer)) or not 0 <= tet < len(tets):
            raise ValueError(f'link {index}: invalid tet index')
        nodes = tets[tet].copy()
        weights, point = _material(link, reference[nodes])
        anchor = _math.rotate(point - pos, inverse)
        if np.any(np.abs(anchor) > np.finfo(np.float32).max):
            raise ValueError(f'link {index}: local_anchor exceeds float32 range')
        result.append(FemRigidLink(
            body_id, link['asset'], int(tet), nodes, weights.astype(np.float32),
            point.astype(np.float32), anchor.astype(np.float32),
        ))
    return result
