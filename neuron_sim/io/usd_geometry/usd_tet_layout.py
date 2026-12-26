"""Static FEM layout from explicit, local-space USDA TetMesh prims."""

import re
from dataclasses import dataclass

import numpy as np

from neuron_sim.io.usd_geometry.usda_mesh import _Parser
from neuron_sim.fem.core.fem_boundary_mesh.reference import fem_boundary_mesh
from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="usd_tet_layout",
    summary="Build a static FEM node, tet and boundary layout from USDA TetMesh prims.",
    reference=(),
    kernel=(),
    static=(),
    host=("UsdTetLayout", "parse_usd_tet_layout"),
    device_entry=None,
    status="reference",
    internal=False,
)


@dataclass(frozen=True, eq=False)
class UsdTetLayout:
    """Global rows follow prim declaration and local array order, never material order.

    node_map[path][local] gives a global point index. tet_sources[owner[i]]
    identifies the original (path, row) for outward faces[i]; opposite[i]
    is its global fourth node. Partitions contain global tet row numbers.
    """

    points: np.ndarray
    node_map: dict[str, np.ndarray]
    tets: np.ndarray
    tet_sources: tuple[tuple[str, int], ...]
    material_ids: np.ndarray
    partitions: dict[int, np.ndarray]
    faces: np.ndarray
    owner: np.ndarray
    opposite: np.ndarray


_TYPES = {'points': 'point3f', 'tetVertexIndices': 'int4', 'materialIds': 'int'}


class _TetParser(_Parser):
    def indices(self):
        self.take('[')
        rows = []
        while self.current != ']':
            self.take('(')
            row = []
            for slot in range(4):
                if slot:
                    self.take(',')
                token = self.take()
                if not re.fullmatch(r'[+-]?[0-9]+', token):
                    raise ValueError(f'tetVertexIndices requires integers, got {token}')
                row.append(int(token))
            self.take(')')
            rows.append(row)
            if self.current != ']':
                self.take(',')
        self.take(']')
        return rows

    def tet_property(self, fields):
        if self.current == 'custom':
            self.take()
        if self.current == 'uniform':
            self.take()
        dtype = self.take()
        self.take('[')
        self.take(']')
        field = self.take()
        if field not in _TYPES:
            raise NotImplementedError(f'unsupported TetMesh property: {field}')
        if dtype != _TYPES[field] or field in fields:
            raise ValueError(f'invalid type or duplicate declaration for {field}')
        self.take('=')
        fields[field] = self.indices() if field == 'tetVertexIndices' else self.array(field)
        if self.current == ';':
            self.take()

    KINDS = ('TetMesh',)

    def prim(self, parent, siblings):
        started = self.begin(parent, siblings)
        if started is None:
            return
        kind, _, path = started
        fields = {}
        if kind == 'TetMesh':
            self.meshes.append((path, fields))
        children = set()
        while self.current and self.current != '}':
            if self.current == 'def':
                self.prim(path, children)
            elif kind == 'TetMesh':
                self.tet_property(fields)
            else:
                raise NotImplementedError(f'unsupported property on {path}: {self.current}')
        self.take('}')


def _signed_volume6(vertices):
    first, second, third = (vertices[:, 1:] - vertices[:, :1]).transpose(1, 0, 2)
    return np.sum(first * np.cross(second, third), axis=1)


def _local_mesh(path, fields):
    for field in ('points', 'tetVertexIndices'):
        if not fields.get(field):
            raise ValueError(f'{path}: missing or empty {field}')
    with np.errstate(over='ignore'):
        points = np.asarray(fields['points'], dtype=np.float32)
    if not np.isfinite(points).all():
        raise ValueError(f'{path}: points must be finite in float32')
    rows = fields['tetVertexIndices']
    for index, row in enumerate(rows):
        if min(row) < 0 or max(row) >= len(points):
            raise ValueError(f'{path}: tetVertexIndices[{index}] out of range: {row}')
        if len(set(row)) != 4:
            raise ValueError(f'{path}: tetVertexIndices[{index}] repeated node: {row}')
    materials = fields.get('materialIds', [0] * len(rows))
    if len(materials) != len(rows) or any(not 0 <= value <= np.iinfo(np.int32).max for value in materials):
        raise ValueError(f'{path}: materialIds requires one nonnegative int32 per tet')
    tets = np.asarray(rows, dtype=np.int32)
    signed = _signed_volume6(points[tets].astype(np.float64))
    flipped = signed < 0
    tets[flipped, 1:3] = tets[flipped, 2:0:-1]
    with np.errstate(over='ignore', invalid='ignore'):
        volume = _signed_volume6(points[tets]) / 6
    bad = np.flatnonzero((signed == 0) | (volume <= 0) | ~np.isfinite(volume))
    if bad.size:
        raise ValueError(f'{path}: tetVertexIndices[{bad[0]}] zero or invalid reference volume')
    return points, tets, materials


def parse_usd_tet_layout(text: str) -> UsdTetLayout:
    """Read point3f[] points, int4[] tetVertexIndices and optional int[] materialIds.

    IDs default to zero and share a namespace across prims. Preserve unused
    points and distinct coincident nodes. Swap slots 1 and 2 only on negative
    tets. TetMesh prims are read under plain Scope/Xform containers; every
    other prim (triangle Mesh, rigid bodies, physics prims, Points, curves) is
    skipped, so one stage can feed every reader, and a TetMesh under a skipped
    prim raises NotImplementedError. The layer metadata of a rigid stage is
    accepted: upAxis must be "Z", and metersPerUnit, when authored, must be 1,
    since the points are returned as authored.
    """
    if isinstance(text, bytes | bytearray | memoryview):
        raise NotImplementedError('binary USD is unsupported')
    if not isinstance(text, str):
        raise TypeError('expected USDA text')
    if text.lstrip().startswith('PXR-USDC') or '\0' in text:
        raise NotImplementedError('binary USD is unsupported')
    header = re.match(r'\s*#usda[ \t]+1\.0[ \t]*(?:(?:#|//)[^\r\n]*)?(?:[\r\n]|$)', text)
    if not header:
        raise ValueError('expected #usda 1.0 header')
    parser = _TetParser(text[header.end():], mixed=True)
    parser.unit_layer()
    roots = set()
    while parser.current:
        parser.prim('', roots)
    if not parser.meshes:
        raise ValueError('expected an explicit TetMesh')

    point_blocks, tet_blocks, sources, materials = [], [], [], []
    node_map = {}
    offset = 0
    for path, fields in parser.meshes:
        points, tets, ids = _local_mesh(path, fields)
        node_map[path] = np.arange(offset, offset + len(points), dtype=np.int32)
        point_blocks.append(points)
        tet_blocks.append(node_map[path][tets])
        sources.extend((path, index) for index in range(len(tets)))
        materials.extend(ids)
        offset += len(points)
    points = np.concatenate(point_blocks)
    tets = np.concatenate(tet_blocks)
    groups = {}
    for index, material in enumerate(materials):
        groups.setdefault(material, []).append(index)
    partitions = {key: np.asarray(rows, dtype=np.int32) for key, rows in groups.items()}
    boundary = fem_boundary_mesh(points.astype(np.float64), tets, np.empty((0, len(points), 3)))
    if boundary.degenerate_tets.any():
        source = sources[np.flatnonzero(boundary.degenerate_tets)[0]]
        raise ValueError(f'{source}: degenerate tet in boundary extraction')
    if boundary.nonmanifold_faces.size:
        raise ValueError(f'nonmanifold face: {boundary.nonmanifold_faces[0]}')
    return UsdTetLayout(
        points, node_map, tets, tuple(sources), np.asarray(materials, dtype=np.int32), partitions,
        boundary.faces, boundary.owner, boundary.opposite,
    )
