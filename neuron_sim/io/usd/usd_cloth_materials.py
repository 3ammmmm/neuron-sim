"""Static Mesh extension for cloth, using usda_mesh geometry and local indices.

All extension properties are ``custom TYPE[] cloth:NAME`` on a Mesh:

* texCoord2f uv stores triples of reference corners (in length units).
  Optional int referenceFaces maps mesh faces to these triples, default
  identity. Corner order always follows the mesh, including at UV seams.
* int region indexes one material per face. Each material row has float2
  warpAxis, weftAxis in the UV chart, float warp, weft, shear, stiffness
  and damping. Optional float warpYield, weftYield and bool enabled form
  one group (default disabled, zero limits).
* Optional int4 hinges preserves existing (A,B,C,D) rows. ABC owns the
  spring and damping, BAD is the other face. Optional int2 creaseEdges
  and float restAngle, yieldMin, yieldMax specify a subset in radians.
  Angles use the stored face order but the authored edge direction. BA
  therefore negates rest and reverses/negates the interval. Unspecified
  hinges are inactive for crease history, not removed from topology.
"""

import re
from dataclasses import dataclass

import numpy as np

from neuron_sim.io.usd_geometry.usda_mesh import UsdaMesh, _Parser
from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="usd_cloth_materials",
    summary="Parse the static Mesh extension for cloth materials, hinges and creases.",
    reference=(),
    kernel=(),
    static=(),
    host=("ClothMaterials", "parse_usd_cloth_materials"),
    device_entry=None,
    status="reference",
    internal=False,
)


@dataclass(frozen=True, eq=False)
class ClothMaterials:
    mesh: UsdaMesh
    uv: np.ndarray
    reference_faces: np.ndarray
    reference: np.ndarray
    region: np.ndarray
    warp: np.ndarray
    weft: np.ndarray
    shear: np.ndarray
    warp_yield: np.ndarray
    weft_yield: np.ndarray
    enabled: np.ndarray
    hinges: np.ndarray
    hinge_faces: np.ndarray
    stiffness: np.ndarray
    damping: np.ndarray
    rest_angle: np.ndarray
    yield_min: np.ndarray
    yield_max: np.ndarray
    active: np.ndarray


_ELASTIC = ('warp', 'weft', 'shear', 'stiffness', 'damping')
_PLASTIC = ('warpYield', 'weftYield', 'enabled')
_CREASE = ('creaseEdges', 'restAngle', 'yieldMin', 'yieldMax')
_TYPES = {
    'uv': 'texCoord2f', 'referenceFaces': 'int', 'region': 'int',
    'warpAxis': 'float2', 'weftAxis': 'float2', 'hinges': 'int4', 'creaseEdges': 'int2',
    'enabled': 'bool', **dict.fromkeys(_ELASTIC + _PLASTIC[:2] + _CREASE[1:], 'float'),
}


class _ClothParser(_Parser):
    def __init__(self, text):
        super().__init__(text)
        self.properties = {}
        self.by_path = {}

    def prim(self, parent, siblings):
        outer, self.properties = self.properties, {}
        position = len(self.meshes)
        super().prim(parent, siblings)
        if self.properties:
            self.by_path[self.meshes[position].path] = self.properties
        self.properties = outer

    def scalar(self, dtype):
        if dtype == 'bool':
            token = self.take()
            if token not in ('true', 'false'):
                raise ValueError('expected true or false')
            return token == 'true'
        if dtype.startswith('int'):
            token = self.take()
            if not re.fullmatch(r'[+-]?[0-9]+', token) or not -(2**31) <= int(token) < 2**31:
                raise ValueError('expected int32')
            return int(token)
        return self.coordinate()

    def property(self, fields):
        if self.current != 'custom':
            return super().property(fields)
        self.take('custom')
        dtype = self.take()
        self.take('[')
        self.take(']')
        prefix, _, name = self.take().partition(':')
        if prefix != 'cloth' or name not in _TYPES or _TYPES[name] != dtype or name in self.properties:
            raise ValueError(f'unknown, mistyped or duplicate cloth property: {name}')
        self.take('=')
        self.take('[')
        width = {'texCoord2f': 2, 'float2': 2, 'int2': 2, 'int4': 4}.get(dtype, 1)
        values = []
        while self.current != ']':
            if width == 1:
                values.append(self.scalar(dtype))
            else:
                self.take('(')
                row = [self.scalar(dtype)]
                for _ in range(width - 1):
                    self.take(',')
                    row.append(self.scalar(dtype))
                self.take(')')
                values.append(row)
            if self.current != ']':
                self.take(',')
        self.take(']')
        if self.current == ';':
            self.take(';')
        kind = np.int32 if dtype.startswith('int') else np.bool_ if dtype == 'bool' else np.float32
        with np.errstate(over='ignore'):
            array = np.asarray(values, dtype=kind)
        if not np.isfinite(array).all():
            raise ValueError(f'nonfinite {name}')
        self.properties[name] = array if width == 1 else array.reshape(-1, width)


def _check_rows(fields, names, count):
    for name in names:
        if name not in fields or len(fields[name]) != count:
            raise ValueError(f'expected {count} rows for {name}')


def _check_basis(edges):
    first, second = edges[:, 0], edges[:, 1]
    det = first[:, 0] * second[:, 1] - first[:, 1] * second[:, 0]
    lengths = np.hypot.reduce(edges, axis=-1)
    scale = lengths.prod(axis=1)
    if not np.all(np.isfinite(det) & (np.abs(det) > np.finfo(np.float32).eps * scale)):
        raise ValueError('degenerate material axes or reference triangle')
    return lengths


def _reference(fields, region):
    uv = fields['uv'].reshape(-1, 3, 2)
    mapping = fields.get('referenceFaces', np.arange(len(region), dtype=np.int32))
    if len(mapping) != len(region) or np.any((mapping < 0) | (mapping >= len(uv))):
        raise ValueError('invalid referenceFaces')
    if 'referenceFaces' not in fields and len(uv) != len(region):
        raise ValueError('expected three UV corners per face')
    axes = np.stack((fields['warpAxis'], fields['weftAxis']), axis=1).astype(np.float64)
    axes /= _check_basis(axes)[..., None]
    corners = uv[mapping].astype(np.float64)
    edges = corners[:, 1:] - corners[:, :1]
    _check_basis(edges)
    with np.errstate(over='ignore', invalid='ignore'):
        reference = np.zeros_like(corners, dtype=np.float32)
        reference[:, 1:] = edges @ np.linalg.inv(axes[region])
        _check_basis(reference[:, 1:])
    return uv, mapping, reference


def _hinge_faces(faces, hinges):
    sides = {}
    for index, face in enumerate(faces.tolist()):
        if len(set(face)) != 3:
            raise ValueError('repeated face vertex')
        for offset, start in enumerate(face):
            end, tip = face[(offset + 1) % 3], face[(offset + 2) % 3]
            opposite = sides.get((end, start))
            if (start, end) in sides or (opposite and opposite[1] == tip):
                raise ValueError('duplicate, nonmanifold or inconsistently wound face')
            sides[start, end] = index, tip
    lookup = {}
    neighbors = np.empty((len(hinges), 2), dtype=np.int32)
    for index, (start, end, left, right) in enumerate(hinges.tolist()):
        if (start, end) in lookup or left == right:
            raise ValueError('duplicate or invalid hinge')
        for side, (edge, tip) in enumerate((((start, end), left), ((end, start), right))):
            if edge not in sides or sides[edge][1] != tip:
                raise ValueError('hinge does not match oriented faces')
            neighbors[index, side] = sides[edge][0]
        lookup[start, end] = index, 1
        lookup[end, start] = index, -1
    return neighbors, lookup


def _creases(fields, lookup, count):
    angles = np.zeros((3, count), dtype=np.float32)
    active = np.zeros(count, dtype=bool)
    if fields.keys() & set(_CREASE):
        _check_rows(fields, _CREASE, len(fields.get('creaseEdges', ())))
        for edge, rest, lower, upper in zip(*(fields[name] for name in _CREASE), strict=True):
            if tuple(edge) not in lookup:
                raise ValueError('crease edge is not an existing hinge')
            index, sign = lookup[tuple(edge)]
            if active[index] or lower > 0 or upper < 0:
                raise ValueError('duplicate crease or invalid yield interval')
            active[index] = True
            angles[:, index] = (rest, lower, upper) if sign == 1 else (-rest, -upper, -lower)
    return *angles, active


def _materials(mesh, fields):
    count = len(fields.get('warp', ()))
    _check_rows(fields, (*_ELASTIC, 'warpAxis', 'weftAxis'), count)
    _check_rows(fields, ('region',), len(mesh.triangles))
    if 'uv' not in fields:
        raise ValueError('missing uv')
    if not fields.keys() & set(_PLASTIC):
        fields.update(warpYield=np.zeros(count, np.float32), weftYield=np.zeros(count, np.float32),
                      enabled=np.zeros(count, bool))
    _check_rows(fields, _PLASTIC, count)
    if any(np.any(fields[name] < 0) for name in _ELASTIC + _PLASTIC[:2]):
        raise ValueError('negative material coefficient')
    region = fields['region']
    if np.any((region < 0) | (region >= count)):
        raise ValueError('invalid material region')
    hinges = fields.get('hinges', np.empty((0, 4), np.int32))
    neighbors, lookup = _hinge_faces(mesh.triangles, hinges)
    owner = region[neighbors[:, 0]]
    return ClothMaterials(
        mesh, *_reference(fields, region), region,
        *(fields[name][region] for name in _ELASTIC[:3] + _PLASTIC),
        hinges, neighbors, fields['stiffness'][owner], fields['damping'][owner],
        *_creases(fields, lookup, len(hinges)),
    )


def parse_usd_cloth_materials(text: str) -> list[ClothMaterials]:
    """Return annotated meshes in declaration order; validate but omit plain meshes.

    ``reference`` is face-local (F,3,2), with the first corner at zero.
    UV edges are resolved in the normalized, possibly oblique material
    basis, not projected onto it. Raw UVs and face mapping are retained.
    """
    if not isinstance(text, str):
        raise TypeError('expected USDA text')
    header = re.match(r'\s*#usda[ \t]+1\.0[ \t]*(?:(?:#|//)[^\r\n]*)?(?:[\r\n]|$)', text)
    if not header:
        raise ValueError('expected #usda 1.0 header')
    parser = _ClothParser(text[header.end():])
    roots = set()
    while parser.current:
        parser.prim('', roots)
    return [_materials(mesh, parser.by_path[mesh.path]) for mesh in parser.meshes if mesh.path in parser.by_path]
