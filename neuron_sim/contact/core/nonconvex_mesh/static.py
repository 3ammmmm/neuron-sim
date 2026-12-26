"""Bounded plane arrangement of a closed, oriented triangle surface."""

from collections import Counter, defaultdict
from dataclasses import replace
from itertools import combinations

import numpy as np
from scipy.spatial import ConvexHull

from neuron_sim.runtime.layout_contact import make_contact_layout
from neuron_sim.contact.core.contact_assemble.static import BINDING as ASSEMBLY
from neuron_sim.contact.core.contact_params import make_contact_params

BINDING = replace(ASSEMBLY, segment='nonconvex_contacts')
SEAM = 1e-6
SEAM_LIMIT = 4096
_EPS = 2e-7


def _split(cell, normal, offset):
    points = cell.points
    dist = points @ normal - offset
    dist[abs(dist) < _EPS] = 0
    if dist.min() >= 0 or dist.max() <= 0:
        return [cell]
    edges = np.vstack([cell.simplices[:, pair] for pair in ((0, 1), (1, 2), (2, 0))])
    left, right = edges.T
    crosses = dist[left] * dist[right] < 0
    left, right = left[crosses], right[crosses]
    weight = dist[left] / (dist[left] - dist[right])
    cut = points[left] + weight[:, None] * (points[right] - points[left])
    corners = cell.vertices
    return [ConvexHull(np.vstack((points[corners[mask]], cut)))
            for mask in (dist[corners] <= 0, dist[corners] >= 0)]


def _inside(triangles, point):
    first, second, third = (triangles - point).transpose(1, 0, 2)
    lengths = np.linalg.norm(triangles - point, axis=2)
    denom = lengths.prod(axis=1)
    for index, (left, right) in enumerate(((second, third), (third, first), (first, second))):
        denom += (left * right).sum(axis=1) * lengths[:, index]
    determinant = (first * np.cross(second, third)).sum(axis=1)
    return abs(np.arctan2(determinant, denom).sum()) > np.pi


def _merge(cells):
    while True:
        for left, right in combinations(range(len(cells)), 2):
            first, second = cells[left], cells[right]
            points = np.vstack([cell.points[cell.vertices] for cell in (first, second)])
            hull = ConvexHull(points)
            if hull.volume <= (first.volume + second.volume) * (1 + 1e-9):
                cells[left] = hull
                cells.pop(right)
                break
        else:
            return cells


def decompose(vertices, faces, *, max_parts=32, max_vertices=64):
    """Return convex vertex clouds in input coordinates; never truncate a component."""
    if not isinstance(max_parts, (int, np.integer)) or not 1 <= max_parts <= 256:
        raise ValueError('max_parts must be an integer in [1, 256]')
    if not isinstance(max_vertices, (int, np.integer)) or not 4 <= max_vertices <= 4096:
        raise ValueError('max_vertices must be an integer in [4, 4096]')
    points = np.asarray(vertices, dtype=np.float64)
    faces = np.asarray(faces)
    if points.ndim != 2 or points.shape[1] != 3 or not 4 <= len(points) <= 4096 or not np.isfinite(points).all():
        raise ValueError('expected 4..4096 finite 3D vertices')
    if (faces.ndim != 2 or faces.shape[1] != 3 or not 4 <= len(faces) <= 8192 or faces.dtype.kind not in 'iu'
            or faces.min() < 0 or faces.max() >= len(points)):
        raise ValueError('invalid triangle indices or face count')
    points, inverse = np.unique(points[faces.ravel()], axis=0, return_inverse=True)
    faces = inverse.reshape(faces.shape)
    edges = Counter((start, end) for face in faces for start, end in zip(face, np.roll(face, -1), strict=True))
    if any(start == end or count != 1 or edges[end, start] != 1 for (start, end), count in edges.items()):
        raise ValueError('mesh must be closed and consistently oriented')
    origin = points.min(axis=0)
    scale = np.ptp(points, axis=0).max()
    points = (points - origin) / scale
    triangles = points[faces]
    normals = np.cross(triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0])
    lengths = np.linalg.norm(normals, axis=1)
    if lengths.min() <= 1e-14 or np.linalg.matrix_rank(points - points[0]) < 3:
        raise ValueError('degenerate mesh')
    normals /= lengths[:, None]
    planes = np.column_stack((normals, (normals * triangles[:, 0]).sum(axis=1)))
    cells = [ConvexHull(points)]
    cuts = 0
    _, indices = np.unique(planes.round(12), axis=0, return_index=True)
    for plane in planes[indices]:
        normal, offset = plane[:3], plane[3]
        dist = points @ normal - offset
        if dist.max() <= _EPS or dist.min() >= -_EPS:
            continue
        cuts += 1
        if cuts > 128:
            raise ValueError('mesh exceeds cutting plane budget')
        cells = [part for cell in cells for part in _split(cell, normal, offset)]
        if len(cells) > 256:
            raise ValueError('mesh exceeds intermediate cell budget')
    cells = _merge([cell for cell in cells if _inside(triangles, cell.points[cell.vertices].mean(axis=0))])
    if not cells or len(cells) > max_parts:
        raise ValueError(f'{len(cells)} convex parts, max_parts={max_parts}')
    parts = []
    for cell in cells:
        vertices = np.unique(cell.points[cell.vertices], axis=0)
        if len(vertices) > max_vertices:
            raise ValueError(f'{len(vertices)} vertices, max_vertices={max_vertices}')
        parts.append(vertices * scale + origin)
    return tuple(parts)


def _seam_groups(model):
    """``(params, sources, groups)``: candidate parameters, source pair per candidate and, per source geom pair,
    the ``(candidate, geom pair)`` entries of the candidates of every piece pair of those two source geoms."""
    layout = make_contact_layout(model)
    params = make_contact_params(model)
    sources = np.asarray(model.geom_source)[params.geom]
    groups = defaultdict(list)
    for entries in layout.candidates.values():
        for pair, start, width in entries:
            for index in range(start, start + width):
                groups[tuple(int(source) for source in sources[index])].append((index, pair))
    return params, sources, groups


def _cross(group):
    """The number of candidate pairs of ``group`` that come from two different piece pairs."""
    sizes = Counter(pair for _, pair in group).values()
    return len(group) * (len(group) - 1) // 2 - sum(size * (size - 1) // 2 for size in sizes)


def seam_counts(model):
    """The cross-piece seam comparisons of each source geom pair: ``{(source, source): count}``, zeros left out.

    Two candidates of one source geom pair that come from different piece pairs can report the same point on a
    seam between pieces; the contact assembly compares every such two once per step. Their total may be at
    most ``SEAM_LIMIT``.
    """
    _, _, groups = _seam_groups(model)
    counts = {key: _cross(group) for key, group in groups.items()}
    return {key: count for key, count in counts.items() if count}


def _contact_table(model):
    params, sources, groups = _seam_groups(model)
    counts = {key: _cross(group) for key, group in groups.items()}
    total = sum(counts.values())
    if total > SEAM_LIMIT:
        worst = max(counts, key=counts.get)
        raise ValueError(f'nonconvex: {total} cross-piece seam comparisons, more than the limit of {SEAM_LIMIT} '
                         f'(source geoms {worst[0]} and {worst[1]} give {counts[worst]}); decompose the mesh into '
                         'fewer pieces (a smaller max_parts or only some meshes), or remove contacts it cannot have '
                         'with contype/conaffinity bits or <exclude>')
    comparisons = [(left, right) for group in groups.values() for left, right in combinations(group, 2)
                   if left[1] != right[1]]
    return params, sources, comparisons


def contact_table(model):
    """Contact parameters per candidate, their source geom pairs and the cross-piece seam comparisons.

    ``params.geom`` keeps the model (piece) geom ids: the contact rows, sensors and wrenches of the step
    index model tables with ``contact_geom``. ``sources`` (ncand, 2) names the source geom of each piece;
    a candidate whose two pieces share a source is never a contact. Contacts are mapped to source geoms
    only where they leave the step (``nonconvex_mesh.source_geoms``).

    The table is computed once per model and kept on it. More than ``SEAM_LIMIT`` comparisons raise a
    ValueError; ``load`` checks the same limit when the model is built and names the mesh.
    """
    return model.cache(('contact', 'nonconvex_table'), lambda: _contact_table(model))
