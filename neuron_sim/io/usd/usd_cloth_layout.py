"""Static cloth tables from a parsed mesh and explicit material and pin data."""

from dataclasses import dataclass

import numpy as np

from neuron_sim.io.usd_geometry.usda_mesh import UsdaMesh
from neuron_sim.cloth.core.cloth_hinge_bending.reference import cloth_hinge_bending
from neuron_sim.cloth.core.surface_triangle_deformation.reference import surface_triangle_deformation
from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="usd_cloth_layout",
    summary="Static cloth tables from a parsed mesh and explicit material and pin data.",
    reference=(),
    kernel=(),
    static=(),
    host=("UsdClothLayout", "build_usd_cloth_layout"),
    device_entry=None,
    status="reference",
    internal=False,
)


@dataclass(frozen=True, eq=False)
class UsdClothLayout:
    points: np.ndarray
    triangles: np.ndarray
    reference: np.ndarray
    reference_area: np.ndarray
    material: np.ndarray
    material_area: np.ndarray
    material_inverse: np.ndarray
    hinges: np.ndarray
    rest_angle: np.ndarray
    boundary_edges: np.ndarray
    fixed: np.ndarray
    fixed_nodes: np.ndarray


class _IndexOutOfBoundsError(IndexError, ValueError):
    """An index that points outside its table: an IndexError that is also a ValueError (malformed input)."""


def _fixed_mask(selection, count):
    indices = np.asarray(selection)
    if indices.dtype == np.bool_:
        if indices.shape != (count,):
            raise ValueError('expected one fixed flag per vertex')
        return indices.copy()
    if indices.ndim != 1 or (indices.size and indices.dtype.kind not in 'iu'):
        raise ValueError('expected a vector of fixed node indices')
    if np.any(indices < 0) or np.any(indices >= count):
        raise _IndexOutOfBoundsError('fixed node out of bounds')
    fixed = np.zeros(count, dtype=bool)
    fixed[indices.astype(np.intp)] = True
    return fixed


def _edges(triangles):
    incidence = {}
    for face in triangles.tolist():
        for corner in range(3):
            start, end, opposite = face[corner:] + face[:corner]
            key = min(start, end), max(start, end)
            if key not in incidence:
                incidence[key] = [start, end, opposite]
                continue
            row = incidence[key]
            if len(row) == 4:
                raise ValueError(f'non-manifold edge {key}')
            if row[0] == start:
                raise ValueError(f'inconsistent winding at edge {key}')
            if row[2] == opposite:
                raise ValueError(f'duplicate triangle at edge {key}')
            row.append(opposite)
    hinges = [row for row in incidence.values() if len(row) == 4]
    boundary = [row[:2] for row in incidence.values() if len(row) == 3]
    return np.asarray(hinges, np.int32).reshape(-1, 4), np.asarray(boundary, np.int32).reshape(-1, 2)


def _material_faces(coordinates, points, triangles):
    material = np.asarray(coordinates)
    if material.dtype.kind not in 'iuf':
        raise ValueError('expected real material coordinates')
    material = material.astype(points.dtype)
    if not np.isfinite(material).all():
        raise ValueError('non-finite material coordinates')
    if material.shape == (len(points), 2):
        material = material[triangles]
    elif material.shape != (len(triangles), 3, 2):
        raise ValueError('expected material coordinates (vertex, 2) or (face, 3, 2)')
    edges = material[:, 1:] - material[:, :1]
    first, second = np.moveaxis(edges, 1, 0)
    det = first[:, 0] * second[:, 1] - first[:, 1] * second[:, 0]
    scale = np.hypot.reduce(first, axis=1) * np.hypot.reduce(second, axis=1)
    area = np.abs(det) * 0.5
    if not np.all((np.abs(det) > np.finfo(points.dtype).eps * scale) & (area > 0) & np.isfinite(area)):
        raise ValueError('degenerate material triangle')
    inverse = np.linalg.inv(edges.swapaxes(1, 2))
    if not np.isfinite(inverse).all():
        raise ValueError('unrepresentable material inverse')
    return material, area, inverse


def build_usd_cloth_layout(mesh: UsdaMesh, material, fixed_nodes) -> UsdClothLayout:
    """Snapshot local geometry without reading or inferring USD physics properties.

    Reference xyz and material uv are in face-corner order. Material input is
    per vertex or per corner, in point precision; its inverse uses edge columns
    (uv1-uv0, uv2-uv0). Material cuts never split geometric nodes. The two
    unsigned areas need not agree. Rest angles use the input xyz geometry.

    Edge tables follow first encounter in face order, directed as on that face.
    Hinge (a,b,c,d) requires faces (a,b,c) and (b,a,d) up to cyclic shifts.
    Fixed input is an index vector or vertex mask; output IDs are sorted unique.
    A triangle or fixed index out of range raises an IndexError that is also a ValueError.
    """
    points = mesh.points.copy()
    triangles = mesh.triangles
    if points.ndim != 2 or points.shape[1] != 3 or points.dtype not in (np.float32, np.float64):
        raise ValueError('expected float32 or float64 points (vertex, 3)')
    if not np.isfinite(points).all():
        raise ValueError('non-finite points')
    if triangles.ndim != 2 or triangles.shape[1] != 3 or triangles.dtype.kind not in 'iu':
        raise ValueError('expected integer triangles (face, 3)')
    if np.any(triangles < 0) or np.any(triangles >= len(points)):
        raise _IndexOutOfBoundsError('triangle vertex out of bounds')
    triangles = triangles.astype(np.int32)
    fixed = _fixed_mask(fixed_nodes, len(points))
    reference = points[triangles]
    deformation = surface_triangle_deformation(reference, reference)
    area = deformation.reference_area
    if not np.all(deformation.valid & np.isfinite(area) & (area > 0)):
        raise ValueError('degenerate reference triangle')
    corners, material_area, inverse = _material_faces(material, points, triangles)
    hinges, boundary = _edges(triangles)
    bending = cloth_hinge_bending(points[None], hinges)
    if not np.all(bending.valid & np.isfinite(bending.angle)):
        raise ValueError('degenerate reference hinge')
    return UsdClothLayout(
        points, triangles, reference, area, corners, material_area, inverse,
        hinges, bending.angle[0], boundary, fixed, np.flatnonzero(fixed).astype(np.int32),
    )
