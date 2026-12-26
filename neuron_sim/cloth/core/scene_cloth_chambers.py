"""Compile explicit cloth chamber declarations against a local triangle mesh."""

from collections.abc import Mapping
from dataclasses import dataclass
from numbers import Real

import numpy as np

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="scene_cloth_chambers",
    summary="Compile cloth chamber declarations against a closed triangle mesh.",
    reference=(),
    kernel=(),
    static=(),
    host=("ClothChambers", "load_cloth_chambers"),
    device_entry=None,
    status="reference",
    internal=False,
)


@dataclass(frozen=True, eq=False)
class ClothChambers:
    names: tuple[str, ...]
    face_offsets: np.ndarray
    face_ids: np.ndarray
    face_signs: np.ndarray
    face_sides: np.ndarray
    pressure0: np.ndarray
    temperature0: np.ndarray
    opening_faces: np.ndarray
    opening_endpoints: np.ndarray
    opening_area: np.ndarray


def _positive(record, field):
    value = record[field]
    if isinstance(value, bool) or not isinstance(value, Real) or not 0 < value <= np.finfo(float).max:
        raise ValueError(f'{field} must be finite and positive')
    return float(value)


def _integer(value):
    return isinstance(value, (int, np.integer)) and not isinstance(value, bool)


def _check_shells(points, oriented, name):
    edges = {}
    for index, triangle in enumerate(oriented):
        for edge in zip(triangle, triangle[1:] + triangle[:1], strict=True):
            if edge in edges:
                raise ValueError(f'{name}: inconsistent winding or non-manifold edge {edge}')
            edges[edge] = index
    neighbors = [[] for triangle in oriented]
    for (start, end), index in edges.items():
        if (end, start) not in edges:
            raise ValueError(f'{name}: unpaired edge {(start, end)}')
        neighbors[index].append(edges[end, start])

    unseen = set(range(len(oriented)))
    while unseen:
        stack = [unseen.pop()]
        shell = []
        while stack:
            index = stack.pop()
            shell.append(oriented[index])
            for neighbor in neighbors[index]:
                if neighbor in unseen:
                    unseen.remove(neighbor)
                    stack.append(neighbor)
        local = points[shell] - points[shell[0][0]]
        volume6 = np.sum(local[:, 0] * np.cross(local[:, 1], local[:, 2]))
        if not np.isfinite(volume6) or volume6 <= 0:
            raise ValueError(f'{name}: shell must have positive signed volume')


def load_cloth_chambers(points, triangles, chambers, openings=()) -> ClothChambers:
    """Compile a mesh (e.g. UsdaMesh.points and .triangles) in declaration order.

    Each chamber mapping has a unique string name, positive absolute pressure
    (Pa), temperature (K), and faces: (zero-based triangle id, +1/-1) pairs.
    +1 keeps the mesh winding, -1 reverses it to point out of the chamber.
    Each edge-connected shell must close independently. CSR offsets delimit
    each chamber's members. face_sides[F, 2] lists owners on the negative
    and positive sides of the mesh normal; -1 denotes the exterior.

    An opening mapping has face, source, target and positive area (m²).
    Endpoints are chamber names or None for exterior, in flow reference order.
    Ports do not remove triangles from the volume boundary. All indices and
    signs are int32, initial states and areas float64, without an environment axis.
    """
    points = np.asarray(points)
    triangles = np.asarray(triangles)
    if points.ndim != 2 or points.shape[1] != 3 or points.dtype.kind not in 'iuf':
        raise ValueError('expected numeric points (V, 3)')
    points = points.astype(np.float64, copy=False)
    if not np.isfinite(points).all():
        raise ValueError('nonfinite points')
    if triangles.ndim != 2 or triangles.shape[1] != 3 or triangles.dtype.kind not in 'iu':
        raise ValueError('expected integer triangles (F, 3)')
    if np.any(triangles < 0) or np.any(triangles >= len(points)):
        raise ValueError('vertex index out of bounds')

    names = {}
    offsets = [0]
    ids, signs, pressures, temperatures = [], [], [], []
    sides = np.full((len(triangles), 2), -1, np.int32)
    geometry = {}
    for index, chamber in enumerate(chambers):
        if not isinstance(chamber, Mapping) or set(chamber) != {'name', 'faces', 'pressure', 'temperature'}:
            raise ValueError('expected chamber name, faces, pressure and temperature')
        name = chamber['name']
        if not isinstance(name, str) or not name.strip() or name in names:
            raise ValueError('expected unique nonempty chamber name')
        names[name] = index
        pressures.append(_positive(chamber, 'pressure'))
        temperatures.append(_positive(chamber, 'temperature'))
        oriented = []
        for face, sign in chamber['faces']:
            if not _integer(face) or not 0 <= face < len(triangles):
                raise ValueError(f'{name}: invalid face index')
            if not _integer(sign) or sign not in (-1, 1):
                raise ValueError(f'{name}: expected face sign +1 or -1')
            vertices = triangles[face].tolist()
            key = tuple(sorted(vertices))
            if geometry.setdefault(key, face) != face or index in sides[face]:
                raise ValueError(f'{name}: duplicate face {face}')
            side = int(sign < 0)
            if sides[face, side] != -1:
                raise ValueError(f'{name}: shared face {face} requires opposite signs')
            first, second, third = points[vertices]
            if not np.any(np.cross(second - first, third - first)):
                raise ValueError(f'{name}: degenerate face {face}')
            sides[face, side] = index
            oriented.append(vertices if sign == 1 else vertices[::-1])
            ids.append(face)
            signs.append(sign)
        if not oriented:
            raise ValueError(f'{name}: empty chamber')
        _check_shells(points, oriented, name)
        offsets.append(len(ids))
    if not names:
        raise ValueError('expected at least one chamber')

    ports, endpoints, areas = [], [], []
    for opening in openings:
        if not isinstance(opening, Mapping) or set(opening) != {'face', 'source', 'target', 'area'}:
            raise ValueError('expected opening face, source, target and area')
        face = opening['face']
        if not _integer(face) or not 0 <= face < len(triangles):
            raise ValueError('invalid opening face')
        pair = []
        for endpoint in (opening['source'], opening['target']):
            if endpoint is not None and (not isinstance(endpoint, str) or endpoint not in names):
                raise ValueError('unknown opening endpoint')
            pair.append(-1 if endpoint is None else names[endpoint])
        if pair[0] == pair[1] or set(pair) != set(sides[face]):
            raise ValueError('opening must connect opposite sides of its face')
        ports.append(face)
        endpoints.append(pair)
        areas.append(_positive(opening, 'area'))

    return ClothChambers(
        tuple(names), np.array(offsets, np.int32), np.array(ids, np.int32), np.array(signs, np.int32), sides,
        np.array(pressures), np.array(temperatures), np.array(ports, np.int32),
        np.array(endpoints, np.int32).reshape(-1, 2), np.array(areas),
    )
