"""Turn shapes, meshes and paths into the point sets that deformable solvers start from.

Four geometry records come out of the samplers. Each has the attributes ``points``, ``edges``, ``faces`` and
``tets`` (``None`` where the record has none), so handles and selectors treat every kind alike:

- :class:`Particles` (MPM, SPH, free PBD particles): points with a volume each, sampled in a solid by
  :func:`sample_particles` or taken as given by :func:`point_particles`;
- :class:`TetMesh` (FEM, PBD solids): nodes, positively oriented tetrahedra, outward boundary triangles, edges;
- :class:`Surface` (cloth, PBD cloth): vertices, triangles and edges of a manifold surface;
- :class:`CablePath` (cables): nodes along a path and the segments between them.

Samplers work in the shape's local frame; :func:`place` moves a record into the world. Coordinates are
metres (``float64``), indices ``int64``, volumes m^3, areas m^2. The same inputs and ``seed`` always give
the same arrays.

Tetrahedra
----------
The default ``method='voxel'`` needs nothing beyond NumPy: a structured grid of cubes of edge ``spacing``
is laid over the shape's bounds, every cube whose centre is inside is kept and split into six tetrahedra
along its main diagonal (the Kuhn, or Freudenthal, split, the same in every cube, so neighbouring cubes
share whole triangles). The boundary is a staircase at the grid resolution. ``method='tetgen'`` and
``method='tetwild'`` mesh the shape's surface with the optional packages ``tetgen`` or ``pytetwild`` when
they are installed. A ready tetrahedral file (``.msh``, ``.vtk``, ``.node`` + ``.ele``) is read with
``mesh_files.load_tets`` and turned into a :class:`TetMesh` by :func:`tet_mesh`.
"""

import itertools
import math
import numbers
from dataclasses import dataclass

import numpy as np

from neuron_sim.deformables import mesh_files, shapes
from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="samplers",
    summary="Sample particles, tetrahedra, surfaces and cable paths from shapes, meshes and polylines on the host.",
    reference=(),
    kernel=(),
    static=(),
    host=("SAMPLERS", "METHODS", "Particles", "TetMesh", "Surface", "CablePath", "sample_particles",
          "point_particles", "tetrahedralize", "tet_mesh", "surface_mesh", "cable_path", "surface_points", "place"),
    device_entry=None,
    status="reference",
    internal=False,
)

SAMPLERS = ('grid', 'poisson')
METHODS = ('voxel', 'tetgen', 'tetwild')

_MAX_CELLS = 20_000_000             # largest background grid a sampler lays out
_ATTEMPTS = 30                      # Poisson-disk candidates per active sample
_TET_FACES = ((1, 2, 3), (0, 3, 2), (0, 1, 3), (0, 2, 1))     # outward faces of a positive tetrahedron
_TET_EDGES = ((0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3))
_TRIANGLE_EDGES = ((0, 1), (1, 2), (2, 0))


def _scene_error(message):
    from neuron_sim.errors import SceneError
    return SceneError(message)


def _dependency_error(message):
    from neuron_sim.errors import DependencyError
    return DependencyError(message)


def _kuhn():
    """The six tetrahedra of the unit cube along its main diagonal, positively oriented: (6, 4, 3) corners."""
    out = []
    for order in itertools.permutations(range(3)):
        corner = np.zeros(3, dtype=np.int64)
        path = [corner.copy()]
        for axis in order:
            corner[axis] += 1
            path.append(corner.copy())
        path = np.array(path)
        if np.linalg.det((path[1:] - path[0]).astype(np.float64)) < 0:
            path[[2, 3]] = path[[3, 2]]
        out.append(path)
    return np.array(out, dtype=np.int64)


_KUHN = _kuhn()


def _frozen(name, array, dtype, width):
    """A read-only contiguous copy of ``array`` with shape (n, width) and the given dtype."""
    array = np.array(array, dtype=dtype)
    if array.ndim != 2 or array.shape[1] != width:
        raise _scene_error(f'{name} must have shape (n, {width}), got {array.shape}')
    array = np.ascontiguousarray(array)
    array.setflags(write=False)
    return array


@dataclass(frozen=True, eq=False)
class Particles:
    """Particles filling a solid.

    Attributes
    ----------
    points : ndarray, shape (n, 3), float64
        Particle positions, metres.
    volume : ndarray, shape (n,), float64
        Volume each particle stands for, m^3 (mass = density x volume).
    spacing : float
        Distance between neighbouring particles, metres (the largest one after a non-uniform scale).
    """

    points: np.ndarray
    volume: np.ndarray
    spacing: float

    def __post_init__(self):
        object.__setattr__(self, 'points', _frozen('Particles.points', self.points, np.float64, 3))
        volume = np.array(self.volume, dtype=np.float64).reshape(-1)
        if volume.shape != (len(self.points),):
            raise _scene_error(f'Particles.volume must have shape ({len(self.points)},), got {volume.shape}')
        volume.setflags(write=False)
        object.__setattr__(self, 'volume', volume)
        object.__setattr__(self, 'spacing', float(self.spacing))

    @property
    def edges(self):
        """None: particles have no edges."""
        return None

    @property
    def faces(self):
        """None: particles have no faces."""
        return None

    @property
    def tets(self):
        """None: particles have no tetrahedra."""
        return None


@dataclass(frozen=True, eq=False)
class TetMesh:
    """A tetrahedral mesh.

    Attributes
    ----------
    points : ndarray, shape (n, 3), float64
        Node positions, metres; every node is used by a tetrahedron.
    tets : ndarray, shape (m, 4), int64
        Corners of each tetrahedron, positively oriented: ``det(p1 - p0, p2 - p0, p3 - p0) > 0``.
    faces : ndarray, shape (k, 3), int64
        Boundary triangles (faces of exactly one tetrahedron), wound counter-clockwise seen from outside.
    edges : ndarray, shape (e, 2), int64
        Every tetrahedron edge once, each row sorted, rows in lexicographic order.
    """

    points: np.ndarray
    tets: np.ndarray
    faces: np.ndarray
    edges: np.ndarray

    def __post_init__(self):
        object.__setattr__(self, 'points', _frozen('TetMesh.points', self.points, np.float64, 3))
        object.__setattr__(self, 'tets', _frozen('TetMesh.tets', self.tets, np.int64, 4))
        object.__setattr__(self, 'faces', _frozen('TetMesh.faces', self.faces, np.int64, 3))
        object.__setattr__(self, 'edges', _frozen('TetMesh.edges', self.edges, np.int64, 2))


@dataclass(frozen=True, eq=False)
class Surface:
    """A triangle surface in which every edge belongs to one or two triangles.

    Attributes
    ----------
    points : ndarray, shape (n, 3), float64
        Vertex positions, metres; every vertex is used by a triangle.
    faces : ndarray, shape (m, 3), int64
        Triangle corners.
    edges : ndarray, shape (e, 2), int64
        Every triangle edge once, each row sorted, rows in lexicographic order.
    """

    points: np.ndarray
    faces: np.ndarray
    edges: np.ndarray

    def __post_init__(self):
        object.__setattr__(self, 'points', _frozen('Surface.points', self.points, np.float64, 3))
        object.__setattr__(self, 'faces', _frozen('Surface.faces', self.faces, np.int64, 3))
        object.__setattr__(self, 'edges', _frozen('Surface.edges', self.edges, np.int64, 2))

    @property
    def tets(self):
        """None: a surface has no tetrahedra."""
        return None


@dataclass(frozen=True, eq=False)
class CablePath:
    """Nodes along a cable.

    Attributes
    ----------
    points : ndarray, shape (n, 3), float64
        Node positions from one end to the other, metres.
    edges : ndarray, shape (n - 1, 2), int64
        Consecutive node pairs ``(i, i + 1)``.
    """

    points: np.ndarray
    edges: np.ndarray

    def __post_init__(self):
        object.__setattr__(self, 'points', _frozen('CablePath.points', self.points, np.float64, 3))
        object.__setattr__(self, 'edges', _frozen('CablePath.edges', self.edges, np.int64, 2))

    @property
    def faces(self):
        """None: a cable has no faces."""
        return None

    @property
    def tets(self):
        """None: a cable has no tetrahedra."""
        return None


def _positive(name, value):
    try:
        number = float(value)
    except (TypeError, ValueError):
        raise _scene_error(f'{name} must be a number of metres, got {value!r}') from None
    if not math.isfinite(number) or number <= 0:
        raise _scene_error(f'{name} must be finite and positive, got {value!r}')
    return number


def _solid(shape, what):
    """The shape's local bounds; a shape without an inside is refused."""
    if not (callable(getattr(shape, 'bounds', None)) and callable(getattr(shape, 'contains', None))):
        names = ', '.join(kind.__name__ for kind in shapes.SOLIDS)
        raise _scene_error(f'{what} needs a solid shape ({names}), got {type(shape).__name__}; a Sheet is a '
                           'surface (use surface_mesh) and a Polyline is a path (use cable_path)')
    lower, upper = (np.asarray(bound, dtype=np.float64).reshape(3) for bound in shape.bounds())
    if not (np.isfinite(lower).all() and np.isfinite(upper).all()) or np.any(upper < lower):
        raise _scene_error(f'{type(shape).__name__}.bounds() returned an invalid box {lower}, {upper}')
    return lower, upper


def _layout(lower, upper, spacing):
    """A grid of cells of edge ``spacing`` centred on the box: (origin (3,), counts (3,) int)."""
    counts = np.maximum(1, np.ceil((upper - lower) / spacing - 1e-9)).astype(np.int64)
    total = int(np.prod(counts))
    if total > _MAX_CELLS:
        raise _scene_error(f'spacing {spacing:g} m lays {total} grid cells over a box of {upper - lower} m, more '
                           f'than the {_MAX_CELLS} allowed; use a larger spacing')
    return (lower + upper) / 2 - counts * spacing / 2, counts


def _inside_cells(shape, origin, counts, spacing):
    """Integer indices (k, 3) of the cells whose centre the shape contains, x slowest, z fastest."""
    j, k = np.meshgrid(np.arange(counts[1]), np.arange(counts[2]), indexing='ij')
    plane = np.stack([j.reshape(-1), k.reshape(-1)], 1)
    kept = []
    for i in range(counts[0]):
        cells = np.concatenate([np.full((len(plane), 1), i), plane], 1)
        inside = np.asarray(shape.contains(origin + (cells + 0.5) * spacing), dtype=bool)
        kept.append(cells[inside])
    return np.concatenate(kept).astype(np.int64)


def _volume(shape, spacing):
    """The shape's volume in m^3: its own ``volume()`` when it has one, else a count at spacing / 2."""
    if callable(getattr(shape, 'volume', None)):
        return float(shape.volume())
    lower, upper = _solid(shape, 'a volume estimate')
    fine = spacing / 2
    origin, counts = _layout(lower, upper, fine)
    return len(_inside_cells(shape, origin, counts, fine)) * fine ** 3


def _poisson(lower, upper, radius, rng):
    """Poisson-disk points in the box [lower, upper]: no two closer than ``radius`` (Bridson's method).

    Each round picks an active sample at random and tries ``_ATTEMPTS`` candidates uniformly in the shell
    between ``radius`` and ``2 * radius`` around it; every candidate that keeps the distance is accepted. A
    sample with no accepted candidate stops being active. A background grid of cells of edge
    ``radius / sqrt(3)`` holds at most one sample per cell, so only the 5 x 5 x 5 cells around a candidate
    need checking.
    """
    extent = upper - lower
    cell = radius / math.sqrt(3.0)
    dims = np.maximum(1, np.ceil(extent / cell)).astype(np.int64)
    if int(np.prod(dims)) > _MAX_CELLS:
        raise _scene_error(f'Poisson-disk sampling at spacing {radius:g} m over a box of {extent} m needs '
                           f'{int(np.prod(dims))} background cells, more than {_MAX_CELLS}; use a larger spacing')
    grid = np.full(tuple(dims), -1, dtype=np.int64)
    points = np.empty((1024, 3))
    offsets = np.stack(np.meshgrid(*[np.arange(-2, 3)] * 3, indexing='ij'), -1).reshape(-1, 3)
    count = 0

    def cell_of(where):
        return np.minimum(((where - lower) / cell).astype(np.int64), dims - 1)

    def add(point):
        nonlocal points, count
        if count == len(points):
            points = np.concatenate([points, np.empty_like(points)])
        points[count] = point
        grid[tuple(cell_of(point))] = count
        count += 1
        return count - 1

    active = [add(lower + rng.random(3) * extent)]
    while active:
        slot = int(rng.integers(len(active)))
        centre = points[active[slot]]
        direction = rng.normal(size=(_ATTEMPTS, 3))
        direction /= np.maximum(np.linalg.norm(direction, axis=1, keepdims=True), 1e-300)
        distance = radius * np.cbrt(1.0 + 7.0 * rng.random(_ATTEMPTS))       # uniform in the shell volume
        candidates = centre + direction * distance[:, None]
        candidates = candidates[np.all((candidates >= lower) & (candidates <= upper), axis=1)]
        accepted = False
        if len(candidates):
            cells = cell_of(candidates)
            near = cells[:, None, :] + offsets[None]
            valid = np.all((near >= 0) & (near < dims), axis=-1)
            near = np.clip(near, 0, dims - 1)
            ids = np.where(valid, grid[near[..., 0], near[..., 1], near[..., 2]], -1)
            gaps = np.linalg.norm(points[np.maximum(ids, 0)] - candidates[:, None, :], axis=-1)
            free = ~np.any((ids >= 0) & (gaps < radius), axis=1)
            first = count
            for index in np.flatnonzero(free):
                point = candidates[index]
                if grid[tuple(cells[index])] >= 0:
                    continue
                if count > first and np.min(np.linalg.norm(points[first:count] - point, axis=1)) < radius:
                    continue
                active.append(add(point))
                accepted = True
        if not accepted:
            active[slot] = active[-1]
            active.pop()
    return points[:count].copy()


def sample_particles(shape, spacing, *, sampler='grid', seed=0):
    """Fill a solid shape with particles, in its local frame.

    Parameters
    ----------
    shape : Box, Sphere, Ellipsoid, Cylinder, Capsule or Mesh
        Any object with ``bounds()`` and ``contains(points)`` works.
    spacing : float
        Distance between neighbouring particles, metres.
    sampler : {'grid', 'poisson'}
        ``'grid'``: the centres of a regular grid of pitch ``spacing``, centred on the shape's bounds, kept
        where the shape contains them; each particle stands for ``spacing**3`` m^3.
        ``'poisson'``: Poisson-disk points (no two closer than ``spacing``) in the bounds, kept where the
        shape contains them; the shape's volume is shared equally among the particles.
    seed : int
        Seed of ``numpy.random.default_rng`` for ``'poisson'``, a nonnegative integer; ``'grid'`` uses no
        randomness but checks it all the same.

    Returns
    -------
    Particles
        Positions (n, 3) in metres and volumes (n,) in m^3.

    Raises
    ------
    SceneError
        An invalid argument, a shape without an inside, or no particle inside the shape.
    """
    if isinstance(seed, bool) or not isinstance(seed, numbers.Integral) or seed < 0:
        raise _scene_error(f'seed must be a nonnegative integer, got {seed!r}')
    seed = int(seed)
    spacing = _positive('spacing', spacing)
    lower, upper = _solid(shape, 'sample_particles')
    if sampler == 'grid':
        origin, counts = _layout(lower, upper, spacing)
        points = origin + (_inside_cells(shape, origin, counts, spacing) + 0.5) * spacing
        volume = np.full(len(points), spacing ** 3)
    elif sampler == 'poisson':
        candidates = _poisson(lower, upper, spacing, np.random.default_rng(seed))
        points = candidates[np.asarray(shape.contains(candidates), dtype=bool)]
        volume = np.full(len(points), _volume(shape, spacing) / max(len(points), 1))
    else:
        raise _scene_error(f'unknown sampler {sampler!r}; use one of {", ".join(map(repr, SAMPLERS))}')
    if not len(points):
        raise _scene_error(f'no particle falls inside the {type(shape).__name__} at spacing {spacing:g} m (the shape '
                           f'spans {upper - lower} m); use a smaller spacing')
    return Particles(points, volume, spacing)


_PAIR_BLOCK = 1 << 20               # point pairs compared at once by the nearest-neighbour search
_NEIGHBOUR_CELLS = np.stack(np.meshgrid(*[np.arange(-1, 2)] * 3, indexing='ij'), -1).reshape(-1, 3)


def _closest_in_cells(points, order, owners, start, stop, best):
    """Lower ``best[owners]`` to the squared distance of the nearest other point in ``order[start:stop]``.

    ``owners`` are point indices (no repeats), ``order[start[i]:stop[i]]`` the points of one cell for owner
    ``i``. Pairs are compared in blocks of at most ``_PAIR_BLOCK`` (one owner's cell may exceed it).
    """
    counts = stop - start
    kept = counts > 0
    owners, start, counts = owners[kept], start[kept], counts[kept]
    ends = np.cumsum(counts)
    begin = 0
    while begin < len(owners):
        base = int(ends[begin - 1]) if begin else 0
        end = max(begin + 1, int(np.searchsorted(ends, base + _PAIR_BLOCK, side='right')))
        size = counts[begin:end]
        offsets = np.cumsum(size) - size
        slots = np.repeat(start[begin:end] - offsets, size) + np.arange(int(size.sum()))
        mine = np.repeat(owners[begin:end], size)
        other = order[slots]
        gaps = np.einsum('ij,ij->i', points[other] - points[mine], points[other] - points[mine])
        gaps[other == mine] = np.inf
        nearest = np.minimum.reduceat(gaps, offsets)
        best[owners[begin:end]] = np.minimum(best[owners[begin:end]], nearest)
        begin = end


def _nearest_spacing(points):
    """Median distance from each point to its nearest other point, metres; at least two points.

    The points are binned into about as many cubic cells as there are points; each point first looks at the
    3 x 3 x 3 cells around its own. A neighbour found within one cell edge is the nearest (no closer point
    can lie outside those cells); a point with none that close is compared with every point. For points that
    are spread evenly the work grows about linearly with their number.
    """
    count = len(points)
    lower = points.min(0)
    extent = points.max(0) - lower
    largest = float(extent.max())
    if largest <= 0:
        raise _scene_error(f'all {count} points sit at one place, so they have no spacing; give spacing')
    spread = extent > largest * 1e-9
    cell = max((float(np.prod(extent[spread])) / count) ** (1.0 / int(spread.sum())), largest / (8 * count + 27))
    while True:
        dims = [int(item // cell) + 1 for item in extent.tolist()]
        if dims[0] * dims[1] * dims[2] <= 8 * count + 27:
            break
        cell *= 2.0
    dims = np.asarray(dims, dtype=np.int64)
    cells = np.minimum(((points - lower) / cell).astype(np.int64), dims - 1)

    def key(index):
        return (index[:, 0] * dims[1] + index[:, 1]) * dims[2] + index[:, 2]

    own = key(cells)
    order = np.argsort(own, kind='stable')
    sorted_keys = own[order]
    best = np.full(count, np.inf)
    for offset in _NEIGHBOUR_CELLS:
        near = cells + offset
        owners = np.flatnonzero(np.all((near >= 0) & (near < dims), axis=1))
        keys = key(near[owners])
        _closest_in_cells(points, order, owners, np.searchsorted(sorted_keys, keys, side='left'),
                          np.searchsorted(sorted_keys, keys, side='right'), best)
    far = np.flatnonzero(best > cell * cell)
    rows = max(1, _PAIR_BLOCK // count)
    for begin in range(0, len(far), rows):
        chosen = far[begin:begin + rows]
        difference = points[chosen][:, None, :] - points[None, :, :]
        gaps = np.einsum('ijk,ijk->ij', difference, difference)
        gaps[np.arange(len(chosen)), chosen] = np.inf
        best[chosen] = gaps.min(1)
    return float(np.median(np.sqrt(best)))


def point_particles(points, spacing=None):
    """Particles at given points, such as the points of a stage's ``Points`` prim.

    The points are used as they are (no resampling). Each particle stands for ``spacing**3`` m^3, so the
    mass of a body is its material's density times ``count * spacing**3``.

    Parameters
    ----------
    points : array_like, shape (n >= 1, 3)
        Particle positions, metres; finite.
    spacing : float, optional
        Distance between neighbouring particles, metres; finite and positive. ``None`` means the median
        distance from each point to its nearest other point, found with a cell-grid search.

    Returns
    -------
    Particles
        The points (float64), volumes ``spacing**3`` each and the spacing.

    Raises
    ------
    SceneError
        ``points`` is not an ``(n, 3)`` array of finite numbers, has no row, or holds a single point without
        ``spacing``; ``spacing`` is not finite and positive; or the median nearest distance is zero (more than
        half of the points sit on another point).
    """
    try:
        points = np.array(points, dtype=np.float64)
    except (TypeError, ValueError):
        raise _scene_error(f'points must be an (n, 3) array of numbers, got {type(points).__name__}') from None
    if points.ndim != 2 or points.shape[1] != 3:
        raise _scene_error(f'points must have shape (n, 3), got {points.shape}')
    if not len(points):
        raise _scene_error('points has no row; give at least one point')
    if not np.isfinite(points).all():
        bad = int(np.flatnonzero(~np.isfinite(points).all(1))[0])
        raise _scene_error(f'points must be finite; point {bad} is {points[bad].tolist()}')
    if spacing is not None:
        spacing = _positive('spacing', spacing)
    elif len(points) == 1:
        raise _scene_error('a single point has no neighbour to measure the spacing from; give spacing')
    else:
        spacing = _nearest_spacing(points)
        if not spacing > 0:
            raise _scene_error(f'more than half of the {len(points)} points sit on another point, so the median '
                               'nearest distance is zero; remove the repeated points or give spacing')
    return Particles(points, np.full(len(points), spacing ** 3), spacing)


def _voxel(shape, spacing):
    """Kuhn split of the cubes whose centre is inside: (nodes (n, 3), tets (m, 4)), unused nodes dropped."""
    lower, upper = _solid(shape, 'tetrahedralize')
    origin, counts = _layout(lower, upper, spacing)
    kept = _inside_cells(shape, origin, counts, spacing)
    if not len(kept):
        raise _scene_error(f'no grid cube of {spacing:g} m has its centre inside the {type(shape).__name__} (it '
                           f'spans {upper - lower} m); use a smaller spacing')
    ny, nz = counts[1] + 1, counts[2] + 1
    corners = kept[:, None, None, :] + _KUHN[None]                       # (k, 6, 4, 3)
    ids = (corners[..., 0] * ny + corners[..., 1]) * nz + corners[..., 2]
    used, tets = np.unique(ids.reshape(-1, 4), return_inverse=True)
    index = np.stack([used // (ny * nz), (used // nz) % ny, used % nz], 1)
    return origin + index * spacing, np.asarray(tets).reshape(-1, 4)


def tetrahedralize(shape, spacing, *, method='voxel'):
    """Fill a solid shape with tetrahedra, in its local frame.

    Parameters
    ----------
    shape : Box, Sphere, Ellipsoid, Cylinder, Capsule or Mesh
        For ``'voxel'`` any object with ``bounds()`` and ``contains(points)``; for ``'tetgen'`` and
        ``'tetwild'`` one with ``surface(spacing)`` as well. A :class:`~shapes.Mesh` must be closed.
    spacing : float
        Target edge length, metres. For ``'voxel'`` it is the cube edge: each tetrahedron has volume
        ``spacing**3 / 6`` and the mesh holds ``6 x`` the kept cubes.
    method : {'voxel', 'tetgen', 'tetwild'}
        ``'voxel'`` (default, NumPy only, staircase boundary), ``'tetgen'`` (package ``tetgen``, maximum
        volume ``spacing**3 / 6``) or ``'tetwild'`` (package ``pytetwild``, edge length ``spacing``).

    Returns
    -------
    TetMesh
        Positively oriented tetrahedra with their outward boundary faces and edges.

    Raises
    ------
    DependencyError
        The package that ``method`` needs is not installed.
    SceneError
        An invalid argument, an empty or degenerate result, or a mesh the method cannot fill.
    """
    spacing = _positive('spacing', spacing)
    if method == 'voxel':
        nodes, tets = _voxel(shape, spacing)
    elif method in ('tetgen', 'tetwild'):
        lower, upper = _solid(shape, f"tetrahedralize(method='{method}')")
        vertices, faces = shape.surface(spacing)
        vertices = np.asarray(vertices, dtype=np.float64)
        faces = np.asarray(faces, dtype=np.int32)
        if method == 'tetgen':
            try:
                import tetgen
            except ImportError:
                raise _dependency_error("method='tetgen' needs the optional package tetgen: pip install tetgen "
                                        "(method='voxel' needs no extra package)") from None
            try:
                result = tetgen.TetGen(vertices, faces).tetrahedralize(order=1, maxvolume=spacing ** 3 / 6)
            except Exception as error:                  # the package raises its own types
                raise _scene_error(f'tetgen could not mesh the {type(shape).__name__} ({error})') from None
        else:
            try:
                import pytetwild
            except ImportError:
                raise _dependency_error("method='tetwild' needs the optional package pytetwild: pip install "
                                        "pytetwild (method='voxel' needs no extra package)") from None
            diagonal = float(np.linalg.norm(upper - lower))
            try:
                result = pytetwild.tetrahedralize(vertices, faces, edge_length_fac=spacing / diagonal)
            except Exception as error:                  # the package raises its own types
                raise _scene_error(f'pytetwild could not mesh the {type(shape).__name__} ({error})') from None
        nodes, tets = result[0], result[1]
    else:
        raise _scene_error(f'unknown method {method!r}; use one of {", ".join(map(repr, METHODS))}')
    return tet_mesh(nodes, tets, tolerance=1e-12 * spacing ** 3)


def _unique_edges(elements, pairs):
    """Every edge of ``elements`` once: rows sorted, in lexicographic order, plus how many elements use each."""
    edges = np.concatenate([elements[:, list(pair)] for pair in pairs])
    return np.unique(np.sort(edges, axis=1), axis=0, return_counts=True)


def tet_mesh(nodes, tets, *, tolerance=None, keep_numbering=False):
    """Make a :class:`TetMesh` from node and tetrahedron arrays (for example from ``mesh_files.load_tets``).

    Unused nodes are removed (the others keep their order), every tetrahedron is turned to positive
    orientation by swapping its last two corners when needed, and the boundary faces and edges are found.
    With ``keep_numbering=True`` unused nodes are refused instead, so node ``i`` of the mesh is node ``i``
    given (``Scene.add_deformable(tets=...)`` uses the arrays as given).

    Parameters
    ----------
    nodes : array_like, shape (n, 3)
        Node positions, metres.
    tets : array_like, shape (m, 4)
        Zero-based corners.
    tolerance : float, optional
        A tetrahedron with ``|6 V|`` at or below this many m^3 is degenerate. Default ``1e-12 x L**3`` with
        ``L`` the largest extent of the nodes.
    keep_numbering : bool, optional
        Refuse nodes that no tetrahedron uses instead of removing them. Default False.

    Raises
    ------
    SceneError
        Bad shapes or indices, a degenerate tetrahedron, a triangle shared by more than two tetrahedra, or
        (``keep_numbering``) a node that no tetrahedron uses.
    """
    nodes = np.asarray(nodes, dtype=np.float64)
    if nodes.ndim != 2 or nodes.shape[1] != 3 or not np.isfinite(nodes).all():
        raise _scene_error(f'nodes must be finite with shape (n, 3), got shape {nodes.shape}')
    tets = np.asarray(tets)
    if tets.ndim != 2 or tets.shape[1] != 4 or not len(tets) or tets.dtype.kind not in 'iu':
        raise _scene_error(f'tets must be integers with shape (m >= 1, 4), got {tets.dtype} {tets.shape}')
    tets = tets.astype(np.int64)
    if tets.min() < 0 or tets.max() >= len(nodes):
        raise _scene_error(f'a tetrahedron refers to a node outside 0..{len(nodes) - 1}')
    used, inverse = np.unique(tets, return_inverse=True)
    if keep_numbering and len(used) != len(nodes):
        unused = np.setdiff1d(np.arange(len(nodes)), used)
        listed = ', '.join(str(int(node)) for node in unused[:8]) + (', ...' if len(unused) > 8 else '')
        raise _scene_error(
            f'{len(unused)} of the {len(nodes)} nodes belong to no tetrahedron (nodes {listed}); tetrahedral '
            'arrays are used as given, so node and position rows match the arrays, and a node without a '
            'tetrahedron has no mass. Drop them first: used = np.unique(tets); nodes, tets = nodes[used], '
            'np.searchsorted(used, tets)')
    nodes, tets = nodes[used], np.asarray(inverse).reshape(-1, 4)
    corners = nodes[tets]
    edge = corners[:, 1:] - corners[:, :1]
    six = np.einsum('ij,ij->i', edge[:, 0], np.cross(edge[:, 1], edge[:, 2]))
    if tolerance is None:
        tolerance = 1e-12 * float(np.max(nodes.max(0) - nodes.min(0))) ** 3
    flat = np.flatnonzero(np.abs(six) <= tolerance)
    if len(flat):
        raise _scene_error(f'{len(flat)} tetrahedra are degenerate (zero volume), the first is tetrahedron '
                           f'{int(flat[0])}; remove them or remesh')
    flip = six < 0
    tets[flip] = tets[flip][:, [0, 1, 3, 2]]
    faces = np.concatenate([tets[:, list(face)] for face in _TET_FACES], axis=0)
    faces = faces.reshape(4, -1, 3).transpose(1, 0, 2).reshape(-1, 3)        # tet order, then face order
    _, where, counts = np.unique(np.sort(faces, axis=1), axis=0, return_inverse=True, return_counts=True)
    shared = counts[np.asarray(where).reshape(-1)]
    if np.any(shared > 2):
        first = int(np.flatnonzero(shared > 2)[0])
        raise _scene_error(f'triangle {tuple(int(i) for i in np.sort(faces[first]))} is shared by '
                           f'{int(shared[first])} tetrahedra; the mesh overlaps itself')
    edges, _ = _unique_edges(tets, _TET_EDGES)
    return TetMesh(nodes, tets, faces[shared == 1], edges)


def surface_mesh(shape_or_arrays, spacing=None):
    """Make a manifold :class:`Surface` for cloth and PBD cloth.

    Parameters
    ----------
    shape_or_arrays : Sheet, solid shape, Mesh or (vertices, faces)
        A :class:`~shapes.Sheet` gives a regular grid, a solid primitive its closed triangulation, a
        :class:`~shapes.Mesh` or a pair of arrays (metres, zero-based triangles) the triangles as given.
    spacing : float, optional
        Edge length in metres for sheets and primitives; not needed for a mesh.

    Notes
    -----
    Exactly equal vertices are merged, triangles with a repeated corner or no area are dropped, repeated
    triangles are kept once and unused vertices are removed.

    Raises
    ------
    SceneError
        No triangles, or an edge shared by more than two triangles.
    """
    source = shape_or_arrays
    if isinstance(source, shapes.Polyline):
        raise _scene_error('a Polyline has no surface; use cable_path for a cable')
    if isinstance(source, shapes.Mesh):
        vertices, faces = source.vertices, source.faces
    elif callable(getattr(source, 'surface', None)):
        if spacing is None:
            raise _scene_error(f'surface_mesh of a {type(source).__name__} needs a spacing in metres')
        vertices, faces = source.surface(_positive('spacing', spacing))
    elif isinstance(source, (tuple, list)) and len(source) == 2:
        vertices, faces = source
    else:
        raise _scene_error(f'surface_mesh takes a Sheet, a solid shape, a Mesh or (vertices, faces), got '
                           f'{type(source).__name__}')
    vertices = np.asarray(vertices, dtype=np.float64)
    faces = np.asarray(faces)
    if vertices.ndim != 2 or vertices.shape[1] != 3 or not np.isfinite(vertices).all():
        raise _scene_error(f'vertices must be finite with shape (n, 3), got shape {vertices.shape}')
    if faces.ndim != 2 or faces.shape[1] != 3 or not len(faces) or faces.dtype.kind not in 'iu':
        raise _scene_error(f'faces must be integers with shape (m >= 1, 3), got {faces.dtype} {faces.shape}')
    if faces.min() < 0 or faces.max() >= len(vertices):
        raise _scene_error(f'a face refers to a vertex outside 0..{len(vertices) - 1}')
    vertices, faces = mesh_files.weld_vertices(vertices, faces.astype(np.int64))
    corners = vertices[faces]
    twice_area = np.linalg.norm(np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0]), axis=1)
    extent = float(np.max(vertices.max(0) - vertices.min(0)))
    keep = ((faces[:, 0] != faces[:, 1]) & (faces[:, 1] != faces[:, 2]) & (faces[:, 0] != faces[:, 2])
            & (twice_area > 1e-14 * extent ** 2))
    faces = faces[keep]
    if len(faces):
        _, first = np.unique(np.sort(faces, axis=1), axis=0, return_index=True)
        faces = faces[np.sort(first)]
    if not len(faces):
        raise _scene_error('the surface has no triangle with a nonzero area')
    used, inverse = np.unique(faces, return_inverse=True)
    vertices, faces = vertices[used], np.asarray(inverse).reshape(-1, 3)
    edges, counts = _unique_edges(faces, _TRIANGLE_EDGES)
    if np.any(counts > 2):
        bad = int(np.flatnonzero(counts > 2)[0])
        raise _scene_error(f'non-manifold edge {tuple(int(i) for i in edges[bad])}: it is shared by '
                           f'{int(counts[bad])} triangles; a surface edge may belong to at most two')
    return Surface(vertices, faces, edges)


def cable_path(polyline, spacing):
    """Nodes about ``spacing`` metres apart along a :class:`~shapes.Polyline` (or an (n, 3) array).

    The nodes sit at equal arc length; both end points are kept exactly.

    Parameters
    ----------
    polyline : Polyline or array_like, shape (n >= 2, 3)
        The cable's path in metres; an array is turned into a :class:`~shapes.Polyline`, so consecutive
        points must differ.
    spacing : float
        Target distance between nodes along the path, metres; finite and positive.

    Returns
    -------
    CablePath
        At least two nodes, from the first point to the last, and the edges between consecutive nodes.

    Raises
    ------
    SceneError
        ``polyline`` is not a valid path, or ``spacing`` is not finite and positive.
    """
    if not isinstance(polyline, shapes.Polyline):
        polyline = shapes.Polyline(polyline)
    points = polyline.resample(_positive('spacing', spacing))
    index = np.arange(len(points) - 1)
    return CablePath(points, np.stack([index, index + 1], 1))


def surface_points(shape, spacing):
    """Points spread over a shape's surface, with outward normals and the area each stands for.

    The surface is ``shape.surface(spacing)`` (a :class:`~shapes.Mesh` as given). A triangle longer than about
    ``spacing`` is cut into ``k x k`` equal triangles; one point sits at the centroid of each.

    Parameters
    ----------
    shape : Box, Sphere, Ellipsoid, Cylinder, Capsule, Mesh or Sheet
        A shape with a surface (not a :class:`~shapes.Polyline`).
    spacing : float
        Target distance between points, metres; finite and positive.

    Returns
    -------
    points : ndarray, shape (n, 3), float64
        Metres, in the shape's local frame.
    normals : ndarray, shape (n, 3), float64
        Unit normals, outward for closed shapes (a :class:`~shapes.Sheet` faces along +``normal_axis``).
    areas : ndarray, shape (n,), float64
        m^2; they add up to the surface area.

    Raises
    ------
    SceneError
        ``shape`` has no surface, every surface triangle has zero area, or ``spacing`` is not finite and
        positive.
    """
    spacing = _positive('spacing', spacing)
    if isinstance(shape, shapes.Polyline) or not callable(getattr(shape, 'surface', None)):
        raise _scene_error(f'surface_points needs a shape with a surface, got {type(shape).__name__}')
    vertices, faces = shape.surface(spacing)
    vertices, faces = np.asarray(vertices, dtype=np.float64), np.asarray(faces, dtype=np.int64)
    corners = vertices[faces]
    if isinstance(shape, shapes.Mesh) and shape.watertight():
        signed = np.einsum('ij,ij->i', corners[:, 0], np.cross(corners[:, 1], corners[:, 2])).sum()
        if signed < 0:                                  # wound inward: turn every face
            corners = corners[:, [0, 2, 1]]
    cross = np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0])
    twice_area = np.linalg.norm(cross, axis=1)
    keep = twice_area > 0
    corners, cross, twice_area = corners[keep], cross[keep], twice_area[keep]
    if not len(corners):
        raise _scene_error(f'the {type(shape).__name__} has no surface triangle with a nonzero area')
    longest = np.max(np.linalg.norm(corners - corners[:, [1, 2, 0]], axis=2), axis=1)
    splits = np.maximum(1, np.ceil(longest / (math.sqrt(2.0) * spacing) - 1e-9)).astype(np.int64)
    points, normals, areas = [], [], []
    for k in np.unique(splits):
        chosen = np.flatnonzero(splits == k)
        u, v = _centroids(int(k))
        a, b, c = corners[chosen, 0], corners[chosen, 1], corners[chosen, 2]
        points.append((a[:, None] + u[None, :, None] * (b - a)[:, None] + v[None, :, None] * (c - a)[:, None])
                      .reshape(-1, 3))
        unit = cross[chosen] / twice_area[chosen, None]
        normals.append(np.repeat(unit, len(u), axis=0))
        areas.append(np.repeat(twice_area[chosen] / 2 / k ** 2, len(u)))
    order = np.argsort(np.concatenate([np.repeat(np.flatnonzero(splits == k), int(k) ** 2)
                                       for k in np.unique(splits)]), kind='stable')
    return (np.concatenate(points)[order], np.concatenate(normals)[order], np.concatenate(areas)[order])


def _centroids(k):
    """Barycentric (u, v) of the centroids of the k x k equal triangles of a triangle, k**2 of each."""
    i, j = np.meshgrid(np.arange(k), np.arange(k), indexing='ij')
    up = (i + j) <= k - 1
    down = (i + j) <= k - 2
    u = np.concatenate([(i[up] + 1 / 3) / k, (i[down] + 2 / 3) / k])
    v = np.concatenate([(j[up] + 1 / 3) / k, (j[down] + 2 / 3) / k])
    return u, v


def place(record, placement):
    """Move a record from its local frame to the world with a :class:`~shapes.Placement`.

    Points become ``R @ (scale * p) + pos``. Particle volumes are multiplied by ``|sx sy sz|`` and the
    spacing by the largest ``|s|``. When the placement mirrors (an odd number of negative scale factors), the
    last two corners of every tetrahedron and of every triangle are swapped, so tetrahedra stay positively
    oriented and closed surfaces keep facing outward.

    Parameters
    ----------
    record : Particles, TetMesh, Surface or CablePath
        The record in its local frame.
    placement : Placement
        Position, orientation and scale.

    Returns
    -------
    Particles, TetMesh, Surface or CablePath
        A new record of the same type, in the world.

    Raises
    ------
    SceneError
        ``placement`` is not a Placement, or ``record`` is not one of the record types.
    """
    if not isinstance(placement, shapes.Placement):
        raise _scene_error(f'place needs a Placement, got {type(placement).__name__}')
    points = placement.apply(record.points)
    scale = np.abs(np.asarray(placement.scale))
    mirror = placement.mirrors()
    if isinstance(record, Particles):
        return Particles(points, record.volume * float(np.prod(scale)), record.spacing * float(scale.max()))
    if isinstance(record, TetMesh):
        tets, faces = record.tets, record.faces
        if mirror:
            tets, faces = tets[:, [0, 1, 3, 2]], faces[:, [0, 2, 1]]
        return TetMesh(points, tets, faces, record.edges)
    if isinstance(record, Surface):
        faces = record.faces[:, [0, 2, 1]] if mirror else record.faces
        return Surface(points, faces, record.edges)
    if isinstance(record, CablePath):
        return CablePath(points, record.edges)
    raise _scene_error(f'place takes Particles, TetMesh, Surface or CablePath, got {type(record).__name__}')
