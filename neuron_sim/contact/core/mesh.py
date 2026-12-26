# Copyright 2023 DeepMind Technologies Limited
# Adapted from https://github.com/google-deepmind/mujoco; upstream terms apply to the original portions.
# Upstream files: mjx/mujoco/mjx/_src/mesh.py (MuJoCo 4.1.0).
# Changes: indexed hulls, facets and masked batches.
"""Geom-local collision tables built once per model precision."""

from collections import defaultdict
from dataclasses import dataclass, replace
from itertools import product

import numpy as np

from neuron_sim.ops.operator import Operator
from neuron_sim.types import GeomType

OPERATOR = Operator(
    name="mesh",
    summary="Geom-local convex hull, padded hull and height-field tables built once per model precision.",
    reference=(),
    kernel=(),
    static=("Convex", "PaddedConvex", "HField", "ConvexTables", "check_hfield_heights", "make_convex"),
    host=(),
    device_entry=None,
    status="chip",
    internal=False,
)

_MAX_HULL_FACE_VERTICES = 20
_PLANE_TOL = 8 * float(np.finfo(np.float32).eps)


@dataclass(frozen=True)
class Convex:
    vert: np.ndarray
    face: np.ndarray
    face_nvert: np.ndarray
    face_normal: np.ndarray
    edge: np.ndarray
    edge_face_normal: np.ndarray


@dataclass(frozen=True)
class PaddedConvex(Convex):
    vert_mask: np.ndarray
    face_mask: np.ndarray
    edge_mask: np.ndarray


@dataclass(frozen=True)
class HField:
    hfield_data: np.ndarray
    hfield_size: np.ndarray


@dataclass(frozen=True)
class ConvexTables:
    """geom_convex maps geom IDs to hulls/padded rows (-1 if not convex).

    mesh_convex maps mesh asset IDs (-1 for assets without a graph).
    hfields are indexed by hfield asset ID, with data[row, col].
    """

    hulls: tuple[Convex, ...]
    padded: PaddedConvex
    geom_convex: np.ndarray
    mesh_convex: np.ndarray
    hfields: tuple[HField, ...]


def _get_face_norm(vert, face):
    points = vert[face]
    normal = np.cross(points[:, 1] - points[:, 0], points[:, -1] - points[:, 0])
    return normal / np.linalg.norm(normal, axis=1, keepdims=True)


def _get_edge_normals(face, face_norm):
    adjacent = defaultdict(list)
    for index, polygon in enumerate(face):
        for first, second in zip(polygon, np.roll(polygon, 1), strict=True):
            if first != second:
                adjacent[tuple(sorted((first, second)))].append(index)
    if any(len(pair) != 2 for pair in adjacent.values()):
        raise ValueError('Convex hull edge does not have two incident faces')
    return np.array(list(adjacent), np.int32), face_norm[list(adjacent.values())]


def _convex_hull_2d(points, normal):
    """Andrew monotone chain, projected along the dominant normal component."""
    axis = np.argmax(np.abs(normal))
    projected = np.delete(points, axis, axis=1)
    unique, indices = np.unique(projected, axis=0, return_index=True)

    def chain(order):
        result = []
        for index in order:
            while len(result) >= 2:
                left = unique[result[-1]] - unique[result[-2]]
                right = unique[index] - unique[result[-1]]
                if left[0] * right[1] > left[1] * right[0]:
                    break
                result.pop()
            result.append(index)
        return result[:-1]

    order = range(len(unique))
    hull = indices[chain(order) + chain(reversed(order))]
    return hull if normal[axis] * (-1 if axis == 1 else 1) > 0 else hull[::-1]


def _merge_coplanar(vert, triangles, name):
    points = vert[triangles]
    sides = np.roll(points, -1, axis=1) - points
    cross = np.cross(sides[:, 0], sides[:, 1])
    area2 = np.linalg.norm(cross, axis=1)
    normals = cross / area2[:, None]
    altitude = area2 / np.linalg.norm(sides, axis=2).max(axis=1)
    distance_tol = _PLANE_TOL * np.ptp(vert, axis=0).max()
    angular_tol = np.maximum(_PLANE_TOL, 2 * distance_tol / altitude)
    incident = defaultdict(list)
    for index, tri in enumerate(triangles):
        for first, second in zip(tri, np.roll(tri, 1), strict=True):
            incident[tuple(sorted((first, second)))].append(index)
    neighbors = [[] for _ in triangles]
    for first, second in incident.values():
        neighbors[first].append(second)
        neighbors[second].append(first)

    seen = np.zeros(len(triangles), bool)
    polygons = []
    for root in np.argsort(-altitude, kind='stable'):
        if seen[root]:
            continue
        tri = triangles[root]
        seen[root] = True
        group = [root]
        for member in group:
            for other in neighbors[member]:
                if seen[other] or normals[root] @ normals[other] <= 0:
                    continue
                if np.linalg.norm(normals[root] - normals[other]) > angular_tol[other]:
                    continue
                distances = (vert[triangles[other]] - vert[tri[0]]) @ normals[root]
                if np.max(np.abs(distances)) <= distance_tol:
                    seen[other] = True
                    group.append(other)
        polygon = tri
        if len(group) > 1:
            vertices = np.unique(triangles[group])
            polygon = vertices[_convex_hull_2d(vert[vertices], normals[root])]
        if len(polygon) > _MAX_HULL_FACE_VERTICES:
            raise ValueError(f'Mesh "{name}" has a face with {len(polygon)} vertices (limit {_MAX_HULL_FACE_VERTICES})')
        polygons.append(polygon)
    return polygons


def _hull(vert, polygons):
    counts = np.asarray([len(poly) for poly in polygons], np.int32)
    width = max(counts)
    face = np.array([np.pad(poly, (0, width - len(poly)), mode='edge') for poly in polygons], np.int32)
    normals = _get_face_norm(vert, face)
    edge, edge_normals = _get_edge_normals(face, normals)
    return Convex(vert, face, counts, normals, edge, edge_normals)


def _mesh(model, asset):
    graph = model.mesh_graph[model.mesh_graphadr[asset]:]
    nvert, nface = map(int, graph[:2])
    ids = graph[2 + nvert:2 + 2 * nvert]
    start = 2 + 3 * nvert + 3 * nface
    local = np.full(model.mesh_vertnum[asset], -1, np.int32)
    local[ids] = np.arange(nvert)
    triangles = local[graph[start:start + 3 * nface]].reshape(-1, 3)
    vert = model.mesh_vert[model.mesh_vertadr[asset] + ids]
    names = model.names[model.name_meshadr[asset]:]
    name = names[:np.flatnonzero(names == 0)[0]].tobytes().decode()
    _, exponent = np.frexp(np.abs(vert).max())
    scaled = np.ldexp(vert, -exponent)
    hull = _hull(scaled, _merge_coplanar(scaled, triangles, name))
    return replace(hull, vert=vert)


def _box(size):
    vert = np.array(list(product((-1, 1), repeat=3)), dtype=size.dtype)
    unit = _hull(vert, [[0, 4, 5, 1], [0, 2, 6, 4], [6, 7, 5, 4], [2, 3, 7, 6], [1, 5, 7, 3], [0, 1, 3, 2]])
    return replace(unit, vert=vert * size)


def _pack(hulls, dtype):
    count = len(hulls)
    nv = max((len(item.vert) for item in hulls), default=0)
    nf = max((len(item.face) for item in hulls), default=0)
    width = max((item.face.shape[1] for item in hulls), default=0)
    ne = max((len(item.edge) for item in hulls), default=0)
    batch = PaddedConvex(np.zeros((count, nv, 3), dtype), np.zeros((count, nf, width), np.int32),
                         np.zeros((count, nf), np.int32), np.zeros((count, nf, 3), dtype),
                         np.zeros((count, ne, 2), np.int32), np.zeros((count, ne, 2, 3), dtype),
                         np.zeros((count, nv), bool), np.zeros((count, nf), bool), np.zeros((count, ne), bool))
    for row, item in enumerate(hulls):
        verts, faces, edges = len(item.vert), len(item.face), len(item.edge)
        batch.vert[row, :verts] = item.vert
        batch.vert[row, verts:] = item.vert[-1]
        batch.face[row, :faces] = np.pad(item.face, ((0, 0), (0, width - item.face.shape[1])), mode='edge')
        batch.face_nvert[row, :faces] = item.face_nvert
        batch.face_normal[row, :faces] = item.face_normal
        batch.edge[row, :edges] = item.edge
        batch.edge_face_normal[row, :edges] = item.edge_face_normal
        batch.vert_mask[row, :verts] = batch.face_mask[row, :faces] = batch.edge_mask[row, :edges] = True
    for array in vars(batch).values():
        array.setflags(write=False)
    compact = tuple(Convex(batch.vert[row, :len(item.vert)], batch.face[row, :len(item.face), :item.face.shape[1]],
                           batch.face_nvert[row, :len(item.face)], batch.face_normal[row, :len(item.face)],
                           batch.edge[row, :len(item.edge)], batch.edge_face_normal[row, :len(item.edge)])
                    for row, item in enumerate(hulls))
    return compact, batch


def _hfield_name(model, asset):
    try:
        names = np.asarray(model.names)[int(model.name_hfieldadr[asset]):]
    except (AttributeError, IndexError, KeyError):
        return f'hfield {asset}'
    name = names[:np.flatnonzero(names == 0)[0]].tobytes().decode() if (names == 0).any() else ''
    return f"hfield '{name}' ({asset})" if name else f'hfield {asset}'


def check_hfield_heights(model):
    """Refuse a model whose height-field heights are not all finite.

    A NaN or Inf height silently removes contacts: the reference path drops the prisms that touch it and the
    device paths spread it through the height-row product to the whole field. The terrain builders already
    refuse such heights; this check covers a model given as MJCF or a compiled model.

    Raises
    ------
    ValueError
        A height is NaN or Inf; the message names the height-field asset and its first bad row and column.
    """
    data = np.asarray(model.hfield_data)
    for asset, (start, rows, cols) in enumerate(zip(model.hfield_adr, model.hfield_nrow, model.hfield_ncol,
                                                    strict=True)):
        start, rows, cols = int(start), int(rows), int(cols)
        heights = data[start:start + rows * cols].reshape(rows, cols)
        bad = np.argwhere(~np.isfinite(heights))
        if len(bad):
            row, col = map(int, bad[0])
            raise ValueError(f'{_hfield_name(model, asset)} has a non-finite height {heights[row, col]} at row {row}, '
                             f'column {col} ({len(bad)} bad of {rows * cols}); height fields must be finite')


def _build(model):
    check_hfield_heights(model)
    hulls = []
    mesh_ids = np.full(model.nmesh, -1, np.int32)
    for asset in np.flatnonzero(model.mesh_graphadr >= 0):
        mesh_ids[asset] = len(hulls)
        hulls.append(_mesh(model, asset))
    geom_ids = np.full(model.ngeom, -1, np.int32)
    for geom, kind in enumerate(model.geom_type):
        if kind == GeomType.BOX:
            geom_ids[geom] = len(hulls)
            hulls.append(_box(model.geom_size[geom]))
        elif kind == GeomType.MESH:
            geom_ids[geom] = mesh_ids[model.geom_dataid[geom]]
    hfields = tuple(HField(model.hfield_data[start:start + rows * cols].reshape(rows, cols), model.hfield_size[asset])
                    for asset, (start, rows, cols) in enumerate(zip(model.hfield_adr, model.hfield_nrow,
                                                                   model.hfield_ncol, strict=True)))
    mesh_ids.setflags(write=False)
    geom_ids.setflags(write=False)
    return ConvexTables(*_pack(hulls, model.dtype), geom_ids, mesh_ids, hfields)


def make_convex(m) -> ConvexTables:
    return m.cache(('collision', 'convex'), lambda: _build(m))
