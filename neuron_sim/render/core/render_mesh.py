"""Cached, geom-local raster triangles shared by the reference functions and kernels."""

from dataclasses import dataclass

import numpy as np

from neuron_sim.ops.operator import Operator
from neuron_sim.runtime.layout_render import RENDER_SEGMENTS, ray_geom_mask
from neuron_sim.primitives.ray_mesh.static import _mesh_triangles
from neuron_sim.types import GeomType

OPERATOR = Operator(
    name="render_mesh",
    summary="Cached geom-local triangle mesh of every visible geom, with face normals, colours and plane list.",
    reference=(),
    kernel=(),
    static=("RenderMesh", "make_render_mesh"),
    host=(),
    device_entry=None,
    status="chip",
    internal=False,
)


@dataclass(frozen=True)
class RenderMesh:
    """Unit face normals and RGB in model precision; integer arrays are int32.

    Geom ranges are [geom_triadr, geom_triadr + geom_trinum), including empty
    ranges for invisible geoms and infinite planes. Mesh face order is unchanged;
    degenerate mesh faces have zero normals. plane_geom lists infinite planes.
    """

    tri_vert: np.ndarray
    tri_normal: np.ndarray
    tri_geom: np.ndarray
    geom_triadr: np.ndarray
    geom_trinum: np.ndarray
    tri_rgb: np.ndarray
    plane_geom: np.ndarray

    @property
    def ntri(self):
        return len(self.tri_geom)


def _revolve(profile, segments):
    angle = 2 * np.pi * np.arange(segments) / segments
    circle = np.column_stack((np.cos(angle), np.sin(angle)))
    rings = [np.column_stack((radius * circle, np.full(segments, height)))
             if radius else np.array([[0., 0., height]]) for radius, height in profile]
    triangles = []
    for lower, upper in zip(rings[:-1], rings[1:], strict=True):
        for index in range(segments):
            following = (index + 1) % segments
            if len(lower) == 1:
                triangles.append([lower[0], upper[following], upper[index]])
            elif len(upper) == 1:
                triangles.append([lower[index], lower[following], upper[0]])
            else:
                triangles.extend(([lower[index], lower[following], upper[following]],
                                  [lower[index], upper[following], upper[index]]))
    return np.asarray(triangles)


def _round_mesh(kind, size, segments):
    if kind == GeomType.CYLINDER:
        radius, half = size[:2]
        profile = [(0, -half), (radius, -half), (radius, half), (0, half)]
        return _revolve(profile, segments)
    latitude = np.linspace(-np.pi / 2, np.pi / 2, segments // 2 + 1)
    if kind == GeomType.CAPSULE:
        latitude = np.unique(np.append(latitude, 0.))
    profile = []
    for index, angle in enumerate(latitude):
        radius = 0. if index in (0, len(latitude) - 1) else np.cos(angle)
        height = np.sin(angle)
        if kind == GeomType.CAPSULE:
            radius *= size[0]
            height *= size[0]
            if angle == 0:
                profile.extend(((radius, -size[1]), (radius, size[1])))
                continue
            height += np.sign(angle) * size[1]
        profile.append((radius, height))
    triangles = _revolve(profile, segments)
    if kind == GeomType.SPHERE:
        triangles *= size[0]
    elif kind == GeomType.ELLIPSOID:
        triangles *= size
    return triangles


def _flat_mesh(kind, size):
    square = np.array([[-1., -1., 0.], [1., -1., 0.], [1., 1., 0.], [-1., 1., 0.]])
    if kind == GeomType.PLANE:
        return square[[[0, 1, 2], [0, 2, 3]]] * size
    triangles = []
    for axis in range(3):
        for side in (-1, 1):
            face = np.roll(square, axis, axis=1)
            face[:, (axis + 2) % 3] = side
            order = [[0, 1, 2], [0, 2, 3]] if side == 1 else [[0, 2, 1], [0, 3, 2]]
            triangles.extend(face[order])
    return np.asarray(triangles) * size


def make_render_mesh(m, segments=RENDER_SEGMENTS) -> RenderMesh:
    """Build once per immutable Model and even longitude count (at least four).

    Sphere/ellipsoid latitude intervals number segments/2. Capsules split at
    the equator, duplicate that ring at +/-size[1], and join with a cylinder.
    No camera, body or geom pose is applied. Height fields are drawn as
    triangles when the model has cameras and segments is RENDER_SEGMENTS: that
    table is the terrain render table of batch_camera.static.prepare_terrain,
    built and kept on this Model instance. Other segment counts do not support
    height fields.
    """
    if isinstance(segments, (bool, np.bool_)) or not isinstance(segments, (int, np.integer)):
        raise ValueError("segments must be an even integer >= 4")
    if segments < 4 or segments % 2:
        raise ValueError("segments must be an even integer >= 4")
    if m.ncam and m.nhfield:
        if segments != RENDER_SEGMENTS:
            raise NotImplementedError("render mesh: cameras with hfield need the default segment count")
        # Any Model instance (a cast, or the copy made when step items are attached) builds the terrain
        # table on first use. prepare_terrain builds its base table on a copy with nhfield=0, so no recursion.
        from neuron_sim.render.core.batch_camera.static import prepare_terrain
        return prepare_terrain(m)

    def build():
        vertices, geom, planes = [], [], []
        adr = np.zeros(m.ngeom, dtype=np.int32)
        num = np.zeros(m.ngeom, dtype=np.int32)
        keep = ray_geom_mask(m)
        count = 0
        for geomid in range(m.ngeom):
            adr[geomid] = count
            if not keep[geomid]:
                continue
            kind, size = m.geom_type[geomid], m.geom_size[geomid]
            if kind == GeomType.PLANE and np.all(size[:2] == 0):
                planes.append(geomid)
                continue
            if kind in (GeomType.PLANE, GeomType.BOX):
                triangles = _flat_mesh(kind, size)
            elif kind in (GeomType.SPHERE, GeomType.ELLIPSOID, GeomType.CAPSULE, GeomType.CYLINDER):
                triangles = _round_mesh(kind, size, segments)
            elif kind == GeomType.MESH:
                triangles = _mesh_triangles(m, m.geom_dataid[geomid])
            else:
                raise NotImplementedError(f"render mesh: geom_type {GeomType(kind).name} is unsupported")
            vertices.append(triangles)
            geom.extend([geomid] * len(triangles))
            num[geomid] = len(triangles)
            count += len(triangles)
        vert = np.concatenate(vertices).astype(m.dtype) if vertices else np.empty((0, 3, 3), dtype=m.dtype)
        normal = np.cross(vert[:, 1] - vert[:, 0], vert[:, 2] - vert[:, 0])
        length = np.linalg.norm(normal, axis=1, keepdims=True)
        np.divide(normal, length, out=normal, where=length != 0)
        geom = np.asarray(geom, dtype=np.int32)
        rgb = m.geom_rgba[geom, :3].copy()
        planes = np.asarray(planes, dtype=np.int32)
        for array in (vert, normal, geom, adr, num, rgb, planes):
            array.setflags(write=False)
        return RenderMesh(vert, normal, geom, adr, num, rgb, planes)

    return m.cache(("render_mesh", int(segments)), build)
