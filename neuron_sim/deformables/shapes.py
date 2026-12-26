"""Shapes for deformable bodies, and the placement that puts a shape in the world.

Every shape is a frozen dataclass in its own local frame, centred at the origin; lengths are in metres. A
:class:`Placement` (position, unit quaternion ``w x y z`` and per-axis scale) maps local points to the world:
``world = R @ (scale * local) + pos``.

Solid shapes (:class:`Box`, :class:`Sphere`, :class:`Ellipsoid`, :class:`Cylinder`, :class:`Capsule`,
:class:`Mesh`) answer three questions that the samplers use:

- ``bounds()``: the local axis-aligned box ``(lower (3,), upper (3,))``;
- ``contains(points)``: which local points ``(n, 3)`` lie inside (a point on the boundary of a primitive counts
  as inside); a :class:`Mesh` uses the generalised winding number and must be closed;
- ``surface(spacing)``: a closed triangulation ``(vertices (n, 3), faces (m, 3))`` with edges about ``spacing``
  metres long and faces wound counter-clockwise seen from outside.

:class:`Sheet` is a flat rectangle for cloth; :class:`Polyline` is a path for a cable. Neither is solid.
Sizes that are not finite and positive raise ``SceneError``, and so does a spacing that would cut a surface or a
path into more than 20,000,000 vertices.
"""

import math
from dataclasses import dataclass

import numpy as np

from neuron_sim.deformables import mesh_files
from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="shapes",
    summary="Primitive, mesh, sheet and polyline shapes with bounds, inside tests and surface triangulations.",
    reference=(),
    kernel=(),
    static=(),
    host=("Placement", "Box", "Sphere", "Ellipsoid", "Cylinder", "Capsule", "Mesh", "Sheet", "Polyline",
          "SOLIDS"),
    device_entry=None,
    status="reference",
    internal=False,
)

_PAIRS_PER_CHUNK = 1 << 20          # point-face pairs per winding-number chunk (at most 2**22, about 100 MB)
_MIN_SEGMENTS = 8                   # fewest segments around a round shape
_MIN_STACKS = 4                     # fewest segments from pole to pole of a sphere
_MAX_VERTICES = 20_000_000          # most vertices a surface, or nodes a path, is cut into


def _scene_error(message):
    from neuron_sim.errors import SceneError
    return SceneError(message)


def _vector(owner, name, value, size, *, positive=True):
    """``value`` (a number is broadcast) as a tuple of ``size`` finite floats, positive when asked."""
    try:
        array = np.broadcast_to(np.asarray(value, dtype=np.float64), (size,))
    except (TypeError, ValueError):
        raise _scene_error(f'{owner}: {name} must be a number or {size} numbers, got {value!r}') from None
    if not np.isfinite(array).all() or (positive and np.any(array <= 0)):
        rule = 'finite and positive' if positive else 'finite'
        raise _scene_error(f'{owner}: {name} must be {rule}, got {value!r}')
    return tuple(float(item) for item in array)


def _number(owner, name, value):
    try:
        number = float(value)
    except (TypeError, ValueError):
        raise _scene_error(f'{owner}: {name} must be a number, got {value!r}') from None
    if not math.isfinite(number) or number <= 0:
        raise _scene_error(f'{owner}: {name} must be finite and positive, got {value!r}')
    return number


def _points(points):
    """Points as a float64 (n, 3) array; a single point (3,) is accepted."""
    array = np.asarray(points, dtype=np.float64)
    if array.ndim == 1 and array.shape[0] == 3:
        array = array[None]
    if array.ndim != 2 or array.shape[1] != 3:
        raise _scene_error(f'points must have shape (n, 3), got {array.shape}')
    return array


def _spacing(owner, spacing):
    return _number(owner, 'spacing', spacing)


def _too_fine(owner, spacing, count):
    return _scene_error(f'{owner}: spacing {spacing:g} m cuts the shape into {count:g} vertices or more, more than '
                        f'the {_MAX_VERTICES} allowed; use a larger spacing (resolution)')


def _segments(owner, length, spacing, least):
    """How many pieces of about ``spacing`` cut ``length``, at least ``least``; too many is a SceneError."""
    ratio = length / spacing
    if not math.isfinite(ratio) or ratio > _MAX_VERTICES:
        raise _too_fine(owner, spacing, ratio)
    return max(least, int(math.ceil(ratio - 1e-9)))


def _capped(owner, spacing, count):
    """``count`` vertices, checked against the limit before any array of that size is made."""
    if count > _MAX_VERTICES:
        raise _too_fine(owner, spacing, count)
    return count


def _grid_faces(nu, nv):
    """Triangles of a (nu + 1) x (nv + 1) vertex grid, vertex ``i * (nv + 1) + j``, counter-clockwise in (u, v).

    Neighbouring cells use alternating diagonals so the grid has no preferred direction.
    """
    i, j = np.meshgrid(np.arange(nu), np.arange(nv), indexing='ij')
    i, j = i.reshape(-1), j.reshape(-1)
    v00 = i * (nv + 1) + j
    v10, v01 = v00 + nv + 1, v00 + 1
    v11 = v10 + 1
    even = (i + j) % 2 == 0
    first = np.where(even[:, None], np.stack([v00, v10, v11], 1), np.stack([v00, v10, v01], 1))
    second = np.where(even[:, None], np.stack([v00, v11, v01], 1), np.stack([v10, v11, v01], 1))
    return np.stack([first, second], 1).reshape(-1, 3).astype(np.int64)


def _outward(vertices, faces):
    """Wind every face so its normal points away from the origin (exact for convex shapes around the origin)."""
    corners = vertices[faces]
    normal = np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0])
    inward = np.einsum('ij,ij->i', normal, corners.mean(1)) < 0
    faces = faces.copy()
    faces[inward] = faces[inward][:, [0, 2, 1]]
    return faces


def _lathe(profile, segments):
    """A closed surface of revolution about z.

    ``profile`` is (k, 2) of (radius, z) from the bottom pole (radius 0) to the top pole (radius 0); every
    point between the poles becomes a ring of ``segments`` vertices.
    """
    profile = np.asarray(profile, dtype=np.float64)
    rings = profile[1:-1]
    angle = 2 * np.pi * np.arange(segments) / segments
    circle = np.stack([np.cos(angle), np.sin(angle)], 1)
    ring_points = np.concatenate([np.concatenate([radius * circle, np.full((segments, 1), z)], 1)
                                  for radius, z in rings])
    vertices = np.concatenate([[[0.0, 0.0, profile[0, 1]]], ring_points, [[0.0, 0.0, profile[-1, 1]]]])
    top = len(vertices) - 1
    j = np.arange(segments)
    k = (j + 1) % segments
    faces = [np.stack([np.zeros(segments, np.int64), 1 + k, 1 + j], 1)]
    for ring in range(len(rings) - 1):
        a0, a1 = 1 + ring * segments + j, 1 + ring * segments + k
        b0, b1 = a0 + segments, a1 + segments
        faces += [np.stack([a0, a1, b1], 1), np.stack([a0, b1, b0], 1)]
    last = 1 + (len(rings) - 1) * segments
    faces.append(np.stack([np.full(segments, top), last + j, last + k], 1))
    faces = np.concatenate(faces).astype(np.int64)
    return vertices, _outward(vertices, faces)


def _arc(radius, start, stop, count):
    """``count + 1`` profile points on a circle of ``radius`` around the origin, angle from -z."""
    angle = np.linspace(start, stop, count + 1)
    return np.stack([radius * np.sin(angle), -radius * np.cos(angle)], 1)


@dataclass(frozen=True)
class Placement:
    """Where a shape sits in the world.

    Attributes
    ----------
    pos : (3,) floats
        Position of the shape's local origin in the world, metres.
    quat : (4,) floats
        Orientation as a quaternion ``w x y z``; normalised on creation.
    scale : float or (3,) floats
        Per-axis factor applied in the local frame before rotating. A negative factor mirrors the shape;
        zero is refused.
    """

    pos: tuple = (0.0, 0.0, 0.0)
    quat: tuple = (1.0, 0.0, 0.0, 0.0)
    scale: tuple = (1.0, 1.0, 1.0)

    def __post_init__(self):
        object.__setattr__(self, 'pos', _vector('Placement', 'pos', self.pos, 3, positive=False))
        quat = np.asarray(_vector('Placement', 'quat', self.quat, 4, positive=False))
        norm = float(np.linalg.norm(quat))
        if norm < 1e-12:
            raise _scene_error(f'Placement: quat must not be zero, got {self.quat!r}')
        object.__setattr__(self, 'quat', tuple(float(item) for item in quat / norm))
        scale = _vector('Placement', 'scale', self.scale, 3, positive=False)
        if any(item == 0 for item in scale):
            raise _scene_error(f'Placement: scale must not be zero, got {self.scale!r}')
        object.__setattr__(self, 'scale', scale)

    def rotation(self):
        """The rotation matrix of ``quat``, (3, 3) float64."""
        w, x, y, z = self.quat
        return np.array([
            [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
            [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
            [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)],
        ])

    def apply(self, points):
        """Local points to world points: ``R @ (scale * p) + pos``.

        Parameters
        ----------
        points : array_like, shape (n, 3) or (3,)
            Points in the shape's local frame, metres.

        Returns
        -------
        numpy.ndarray
            ``(n, 3)`` float64 world points, metres.
        """
        return (_points(points) * np.asarray(self.scale)) @ self.rotation().T + np.asarray(self.pos)

    def rotate(self, vectors):
        """Rotate vectors: ``R @ v``, with no scale and no shift.

        Parameters
        ----------
        vectors : array_like, shape (n, 3) or (3,)
            Vectors in the local frame.

        Returns
        -------
        numpy.ndarray
            ``(n, 3)`` float64 vectors in the world frame.
        """
        return _points(vectors) @ self.rotation().T

    def mirrors(self):
        """True when the scale has an odd number of negative factors (the placement reverses handedness)."""
        return bool(np.prod(np.sign(self.scale)) < 0)


@dataclass(frozen=True)
class Box:
    """A box centred at the origin, edges along the local axes.

    Parameters
    ----------
    size : float or (3,) floats
        Full edge lengths ``(lx, ly, lz)`` in metres; a number makes a cube.

    Raises
    ------
    SceneError
        A size is not finite and positive.
    """

    size: tuple

    def __post_init__(self):
        object.__setattr__(self, 'size', _vector('Box', 'size', self.size, 3))

    def bounds(self):
        """The local axis-aligned bounding box.

        Returns
        -------
        lower, upper : ndarray, shape (3,), float64
            Its corners in the local frame, metres: ``-size / 2`` and ``size / 2``.
        """
        half = np.asarray(self.size) / 2
        return -half, half.copy()

    def volume(self):
        """Volume in m^3."""
        return float(np.prod(self.size))

    def contains(self, points):
        """Which local points lie inside the box; a point on the boundary counts as inside.

        Parameters
        ----------
        points : array_like, shape (n, 3) or (3,)
            Points in the shape's local frame, metres.

        Returns
        -------
        ndarray, shape (n,), bool
            True for every point inside.

        Raises
        ------
        SceneError
            ``points`` does not have shape (n, 3) or (3,).
        """
        half = np.asarray(self.size) / 2
        return np.all(np.abs(_points(points)) <= half * (1 + 1e-12), axis=1)

    def surface(self, spacing):
        """A closed triangulation of the box surface.

        Each side is a grid with about ``spacing`` metres between neighbours (at least one cell per edge) and
        alternating diagonals; the sides share their edge vertices.

        Parameters
        ----------
        spacing : float
            Target edge length in metres; finite and positive.

        Returns
        -------
        vertices : ndarray, shape (n, 3), float64
            Vertex coordinates in the local frame, metres.
        faces : ndarray, shape (m, 3), int64
            Zero-based triangle corners, wound counter-clockwise seen from outside.

        Raises
        ------
        SceneError
            ``spacing`` is not finite and positive, or cuts the shape into more than 20,000,000 vertices.
        """
        spacing = _spacing('Box', spacing)
        counts = [_segments('Box', s, spacing, 1) for s in self.size]
        _capped('Box', spacing, 2 * sum((counts[a] + 1) * (counts[(a + 1) % 3] + 1) for a in range(3)))
        axes = [np.linspace(-s / 2, s / 2, n + 1) for s, n in zip(self.size, counts, strict=True)]
        parts, offset = [], 0
        for normal in range(3):
            u_axis, v_axis = (normal + 1) % 3, (normal + 2) % 3        # u x v = +normal
            u, v = np.meshgrid(axes[u_axis], axes[v_axis], indexing='ij')
            grid = _grid_faces(len(axes[u_axis]) - 1, len(axes[v_axis]) - 1)
            for side in (0, -1):
                points = np.empty((u.size, 3))
                points[:, u_axis], points[:, v_axis] = u.reshape(-1), v.reshape(-1)
                points[:, normal] = axes[normal][side]
                parts.append((points, grid + offset))
                offset += len(points)
        vertices = np.concatenate([points for points, _ in parts])
        faces = np.concatenate([faces for _, faces in parts])
        vertices, faces = mesh_files.weld_vertices(vertices, faces)
        return vertices, _outward(vertices, faces)


@dataclass(frozen=True)
class Sphere:
    """A ball centred at the origin.

    Parameters
    ----------
    radius : float
        Radius in metres.

    Raises
    ------
    SceneError
        ``radius`` is not finite and positive.
    """

    radius: float

    def __post_init__(self):
        object.__setattr__(self, 'radius', _number('Sphere', 'radius', self.radius))

    def bounds(self):
        """The local axis-aligned bounding box.

        Returns
        -------
        lower, upper : ndarray, shape (3,), float64
            Its corners in the local frame, metres: ``-radius`` and ``radius``.
        """
        return np.full(3, -self.radius), np.full(3, self.radius)

    def volume(self):
        """Volume in m^3."""
        return 4.0 / 3.0 * math.pi * self.radius ** 3

    def contains(self, points):
        """Which local points lie inside the ball; a point on the boundary counts as inside.

        Parameters
        ----------
        points : array_like, shape (n, 3) or (3,)
            Points in the shape's local frame, metres.

        Returns
        -------
        ndarray, shape (n,), bool
            True for every point inside.

        Raises
        ------
        SceneError
            ``points`` does not have shape (n, 3) or (3,).
        """
        points = _points(points)
        return np.einsum('ij,ij->i', points, points) <= self.radius ** 2 * (1 + 1e-12)

    def surface(self, spacing):
        """A UV sphere: rings of latitude, a single vertex at each pole.

        Rings are about ``spacing`` metres apart along a meridian (at least 4 segments from pole to pole); every
        ring has the same number of vertices, about one per ``spacing`` of the equator (at least 8).

        Parameters
        ----------
        spacing : float
            Target edge length in metres; finite and positive.

        Returns
        -------
        vertices : ndarray, shape (n, 3), float64
            Vertex coordinates in the local frame, metres.
        faces : ndarray, shape (m, 3), int64
            Zero-based triangle corners, wound counter-clockwise seen from outside.

        Raises
        ------
        SceneError
            ``spacing`` is not finite and positive, or cuts the shape into more than 20,000,000 vertices.
        """
        spacing = _spacing('Sphere', spacing)
        stacks = _segments('Sphere', math.pi * self.radius, spacing, _MIN_STACKS)
        segments = _segments('Sphere', 2 * math.pi * self.radius, spacing, _MIN_SEGMENTS)
        _capped('Sphere', spacing, (stacks + 1) * segments)
        return _lathe(_arc(self.radius, 0.0, math.pi, stacks), segments)


@dataclass(frozen=True)
class Ellipsoid:
    """An ellipsoid centred at the origin, semi-axes along the local axes.

    Parameters
    ----------
    radii : float or (3,) floats
        Semi-axes ``(rx, ry, rz)`` in metres; a number makes a ball.

    Raises
    ------
    SceneError
        A radius is not finite and positive.
    """

    radii: tuple

    def __post_init__(self):
        object.__setattr__(self, 'radii', _vector('Ellipsoid', 'radii', self.radii, 3))

    def bounds(self):
        """The local axis-aligned bounding box.

        Returns
        -------
        lower, upper : ndarray, shape (3,), float64
            Its corners in the local frame, metres: ``-radii`` and ``radii``.
        """
        radii = np.asarray(self.radii)
        return -radii, radii.copy()

    def volume(self):
        """Volume in m^3."""
        return 4.0 / 3.0 * math.pi * float(np.prod(self.radii))

    def contains(self, points):
        """Which local points lie inside the ellipsoid; a point on the boundary counts as inside.

        Parameters
        ----------
        points : array_like, shape (n, 3) or (3,)
            Points in the shape's local frame, metres.

        Returns
        -------
        ndarray, shape (n,), bool
            True for every point inside.

        Raises
        ------
        SceneError
            ``points`` does not have shape (n, 3) or (3,).
        """
        scaled = _points(points) / np.asarray(self.radii)
        return np.einsum('ij,ij->i', scaled, scaled) <= 1 + 1e-12

    def surface(self, spacing):
        """A UV sphere stretched to the radii.

        The ring and segment counts follow the largest radius, as for a :class:`Sphere` of that radius, so no
        edge is much longer than ``spacing``.

        Parameters
        ----------
        spacing : float
            Target edge length in metres; finite and positive.

        Returns
        -------
        vertices : ndarray, shape (n, 3), float64
            Vertex coordinates in the local frame, metres.
        faces : ndarray, shape (m, 3), int64
            Zero-based triangle corners, wound counter-clockwise seen from outside.

        Raises
        ------
        SceneError
            ``spacing`` is not finite and positive, or cuts the shape into more than 20,000,000 vertices.
        """
        spacing = _spacing('Ellipsoid', spacing)
        largest = max(self.radii)
        stacks = _segments('Ellipsoid', math.pi * largest, spacing, _MIN_STACKS)
        segments = _segments('Ellipsoid', 2 * math.pi * largest, spacing, _MIN_SEGMENTS)
        _capped('Ellipsoid', spacing, (stacks + 1) * segments)
        vertices, faces = _lathe(_arc(1.0, 0.0, math.pi, stacks), segments)
        vertices = vertices * np.asarray(self.radii)
        return vertices, _outward(vertices, faces)


@dataclass(frozen=True)
class Cylinder:
    """A solid cylinder along local z, centred at the origin.

    Parameters
    ----------
    radius : float
        Radius in metres.
    length : float
        Full length along z in metres.

    Raises
    ------
    SceneError
        ``radius`` or ``length`` is not finite and positive.
    """

    radius: float
    length: float

    def __post_init__(self):
        object.__setattr__(self, 'radius', _number('Cylinder', 'radius', self.radius))
        object.__setattr__(self, 'length', _number('Cylinder', 'length', self.length))

    def bounds(self):
        """The local axis-aligned bounding box.

        Returns
        -------
        lower, upper : ndarray, shape (3,), float64
            Its corners in the local frame, metres: ``(-radius, -radius, -length / 2)`` and
            ``(radius, radius, length / 2)``.
        """
        half = np.array([self.radius, self.radius, self.length / 2])
        return -half, half.copy()

    def volume(self):
        """Volume in m^3."""
        return math.pi * self.radius ** 2 * self.length

    def contains(self, points):
        """Which local points lie inside the cylinder; a point on the boundary counts as inside.

        Parameters
        ----------
        points : array_like, shape (n, 3) or (3,)
            Points in the shape's local frame, metres.

        Returns
        -------
        ndarray, shape (n,), bool
            True for every point inside.

        Raises
        ------
        SceneError
            ``points`` does not have shape (n, 3) or (3,).
        """
        points = _points(points)
        radial = points[:, 0] ** 2 + points[:, 1] ** 2 <= self.radius ** 2 * (1 + 1e-12)
        return radial & (np.abs(points[:, 2]) <= self.length / 2 * (1 + 1e-12))

    def surface(self, spacing):
        """Side rings plus flat caps made of concentric rings.

        Rings are about ``spacing`` metres apart along the side and across each cap; every ring has the same
        number of vertices, about one per ``spacing`` of the rim (at least 8); each cap centre is one vertex.

        Parameters
        ----------
        spacing : float
            Target edge length in metres; finite and positive.

        Returns
        -------
        vertices : ndarray, shape (n, 3), float64
            Vertex coordinates in the local frame, metres.
        faces : ndarray, shape (m, 3), int64
            Zero-based triangle corners, wound counter-clockwise seen from outside.

        Raises
        ------
        SceneError
            ``spacing`` is not finite and positive, or cuts the shape into more than 20,000,000 vertices.
        """
        spacing = _spacing('Cylinder', spacing)
        segments = _segments('Cylinder', 2 * math.pi * self.radius, spacing, _MIN_SEGMENTS)
        caps = _segments('Cylinder', self.radius, spacing, 1)
        rows = _segments('Cylinder', self.length, spacing, 1)
        _capped('Cylinder', spacing, (2 * caps + rows + 1) * segments)
        low, high = -self.length / 2, self.length / 2
        radii = np.linspace(0.0, self.radius, caps + 1)
        profile = ([(r, low) for r in radii]
                   + [(self.radius, z) for z in np.linspace(low, high, rows + 1)[1:]]
                   + [(r, high) for r in radii[::-1][1:]])
        return _lathe(profile, segments)


@dataclass(frozen=True)
class Capsule:
    """A capsule along local z, centred at the origin; the full height is ``length + 2 * radius``.

    Parameters
    ----------
    radius : float
        Radius in metres.
    length : float
        Length of the straight part in metres.

    Raises
    ------
    SceneError
        ``radius`` or ``length`` is not finite and positive.
    """

    radius: float
    length: float

    def __post_init__(self):
        object.__setattr__(self, 'radius', _number('Capsule', 'radius', self.radius))
        object.__setattr__(self, 'length', _number('Capsule', 'length', self.length))

    def bounds(self):
        """The local axis-aligned bounding box.

        Returns
        -------
        lower, upper : ndarray, shape (3,), float64
            Its corners in the local frame, metres: ``(-radius, -radius, -(length / 2 + radius))`` and
            ``(radius, radius, length / 2 + radius)``.
        """
        half = np.array([self.radius, self.radius, self.length / 2 + self.radius])
        return -half, half.copy()

    def volume(self):
        """Volume in m^3."""
        return math.pi * self.radius ** 2 * (self.length + 4.0 / 3.0 * self.radius)

    def contains(self, points):
        """Which local points lie inside the capsule; a point on the boundary counts as inside.

        Parameters
        ----------
        points : array_like, shape (n, 3) or (3,)
            Points in the shape's local frame, metres.

        Returns
        -------
        ndarray, shape (n,), bool
            True for every point inside.

        Raises
        ------
        SceneError
            ``points`` does not have shape (n, 3) or (3,).
        """
        points = _points(points)
        half = self.length / 2
        axial = np.clip(points[:, 2], -half, half)
        offset = points - np.stack([np.zeros_like(axial), np.zeros_like(axial), axial], 1)
        return np.einsum('ij,ij->i', offset, offset) <= self.radius ** 2 * (1 + 1e-12)

    def surface(self, spacing):
        """Two hemispheres joined by side rings.

        Rings are about ``spacing`` metres apart along the profile (at least 2 per quarter circle); every ring
        has the same number of vertices, about one per ``spacing`` of the side's circumference (at least 8);
        each pole is a single vertex.

        Parameters
        ----------
        spacing : float
            Target edge length in metres; finite and positive.

        Returns
        -------
        vertices : ndarray, shape (n, 3), float64
            Vertex coordinates in the local frame, metres.
        faces : ndarray, shape (m, 3), int64
            Zero-based triangle corners, wound counter-clockwise seen from outside.

        Raises
        ------
        SceneError
            ``spacing`` is not finite and positive, or cuts the shape into more than 20,000,000 vertices.
        """
        spacing = _spacing('Capsule', spacing)
        segments = _segments('Capsule', 2 * math.pi * self.radius, spacing, _MIN_SEGMENTS)
        quarter = _segments('Capsule', math.pi * self.radius / 2, spacing, _MIN_STACKS // 2)
        rows = _segments('Capsule', self.length, spacing, 1)
        _capped('Capsule', spacing, (2 * quarter + rows + 1) * segments)
        half = self.length / 2
        bottom = _arc(self.radius, 0.0, math.pi / 2, quarter) + [0.0, -half]
        top = _arc(self.radius, math.pi / 2, math.pi, quarter) + [0.0, half]
        side = [(self.radius, z) for z in np.linspace(-half, half, rows + 1)[1:-1]]
        profile = np.concatenate([bottom, np.reshape(side, (-1, 2)), top])
        return _lathe(profile, segments)


@dataclass(frozen=True, eq=False)
class Mesh:
    """A triangle surface mesh in its local frame, metres.

    Attributes
    ----------
    vertices : ndarray, shape (n, 3), float64
        Read-only copy of the vertex coordinates.
    faces : ndarray, shape (m, 3), int64
        Read-only copy of the zero-based triangle corners.

    Inside tests need a closed mesh: every edge shared by exactly two faces that run along it in opposite
    directions. Use :meth:`load` to read a file (OBJ and STL built in; other formats through ``trimesh``).
    """

    vertices: np.ndarray
    faces: np.ndarray

    def __post_init__(self):
        try:
            vertices = np.array(self.vertices, dtype=np.float64)
            faces = np.array(self.faces)
        except (TypeError, ValueError):
            raise _scene_error('Mesh: vertices must be numbers of shape (n, 3) and faces integers of shape '
                               '(m, 3)') from None
        if vertices.ndim != 2 or vertices.shape[1] != 3 or len(vertices) < 3:
            raise _scene_error(f'Mesh: vertices must have shape (n >= 3, 3), got {vertices.shape}')
        if not np.isfinite(vertices).all():
            raise _scene_error('Mesh: vertices must be finite')
        if faces.ndim != 2 or faces.shape[1] != 3 or not len(faces) or faces.dtype.kind not in 'iu':
            raise _scene_error(f'Mesh: faces must be an integer array of shape (m >= 1, 3), got {faces.shape}')
        faces = faces.astype(np.int64)
        if faces.min() < 0 or faces.max() >= len(vertices):
            raise _scene_error(f'Mesh: a face refers to a vertex outside 0..{len(vertices) - 1}')
        vertices.setflags(write=False)
        faces.setflags(write=False)
        object.__setattr__(self, 'vertices', vertices)
        object.__setattr__(self, 'faces', faces)
        object.__setattr__(self, '_problem', None)
        object.__setattr__(self, '_checked', False)

    @classmethod
    def load(cls, path, scale=1.0):
        """Read a surface mesh file into a :class:`Mesh`.

        Parameters
        ----------
        path : str or os.PathLike
            The file: ``.obj`` and ``.stl`` are read directly; any other format needs the optional ``trimesh``
            package (a file with several meshes is joined into one).
        scale : float or (3,) floats, optional
            Factor applied to every coordinate to convert the file's unit to metres, for example ``1e-3`` for
            millimetres. A mirroring scale rewinds the faces so they keep their sense.

        Returns
        -------
        Mesh
            The mesh in metres.

        Raises
        ------
        DependencyError
            The format needs ``trimesh`` and it is not installed.
        SceneError
            The file is missing, unreadable, malformed or holds no triangles, or it is a tetrahedral mesh file.
        """
        vertices, faces = mesh_files.load_surface(path, scale=scale)
        return cls(vertices, faces)

    def watertight(self):
        """True when every edge is shared by exactly two faces wound in opposite directions."""
        return self._closed_problem() is None

    def _closed_problem(self):
        if not self._checked:
            object.__setattr__(self, '_problem', _closure_problem(self.faces))
            object.__setattr__(self, '_checked', True)
        return self._problem

    def _require_closed(self, what):
        problem = self._closed_problem()
        if problem is not None:
            raise _scene_error(f'Mesh: {what} needs a closed surface, but the mesh is not watertight ({problem}); '
                               'repair it (close holes, fix the face winding) or use a primitive shape')

    def bounds(self):
        """The local axis-aligned bounding box of the vertices that faces use.

        Returns
        -------
        lower, upper : ndarray, shape (3,), float64
            Its corners in the local frame, metres.
        """
        used = self.vertices[np.unique(self.faces)]
        return used.min(0), used.max(0)

    def volume(self):
        """Enclosed volume in m^3 (divergence theorem; the mesh must be closed)."""
        self._require_closed('volume')
        corners = self.vertices[self.faces]
        signed = np.einsum('ij,ij->i', corners[:, 0], np.cross(corners[:, 1], corners[:, 2])).sum() / 6.0
        return abs(float(signed))

    def contains(self, points):
        """Which local points lie inside the mesh: generalised winding number above one half.

        Points outside the bounds are outside without further work. The rest are evaluated in chunks of at most
        2**20 point-face pairs. The sense of the winding (faces wound inward or outward) does not matter.

        Parameters
        ----------
        points : array_like, shape (n, 3) or (3,)
            Points in the mesh's local frame, metres.

        Returns
        -------
        ndarray, shape (n,), bool
            True for every point inside.

        Raises
        ------
        SceneError
            The mesh is not closed (see :meth:`watertight`), or ``points`` does not have shape (n, 3) or (3,).
        """
        self._require_closed('an inside test')
        points = _points(points)
        lower, upper = self.bounds()
        inside = np.zeros(len(points), dtype=bool)
        candidates = np.flatnonzero(np.all((points >= lower) & (points <= upper), axis=1))
        if not len(candidates):
            return inside
        corners = self.vertices[self.faces]
        step = max(1, _PAIRS_PER_CHUNK // len(corners))
        for start in range(0, len(candidates), step):
            chosen = candidates[start:start + step]
            relative = corners[None] - points[chosen][:, None, None, :]       # (k, m, 3 corners, 3)
            a, b, c = relative[:, :, 0], relative[:, :, 1], relative[:, :, 2]
            la, lb, lc = (np.linalg.norm(x, axis=-1) for x in (a, b, c))
            numerator = np.einsum('kmi,kmi->km', a, np.cross(b, c))
            denominator = (la * lb * lc + np.einsum('kmi,kmi->km', a, b) * lc
                           + np.einsum('kmi,kmi->km', a, c) * lb + np.einsum('kmi,kmi->km', b, c) * la)
            winding = np.arctan2(numerator, denominator).sum(1) / (2 * np.pi)
            inside[chosen] = np.abs(winding) > 0.5
        return inside

    def surface(self, spacing=None):
        """The mesh itself (copies).

        Parameters
        ----------
        spacing : float, optional
            Ignored; a mesh keeps its own triangles.

        Returns
        -------
        vertices : ndarray, shape (n, 3), float64
            Copy of :attr:`vertices`.
        faces : ndarray, shape (m, 3), int64
            Copy of :attr:`faces`.
        """
        return self.vertices.copy(), self.faces.copy()


def _closure_problem(faces):
    """None for a closed, consistently wound triangle set; otherwise a short description of the first fault."""
    directed = np.concatenate([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]])
    undirected = np.sort(directed, axis=1)
    keys, counts = np.unique(undirected, axis=0, return_counts=True)
    bad = np.flatnonzero(counts != 2)
    if len(bad):
        edge = tuple(int(item) for item in keys[bad[0]])
        return f'{len(bad)} edges are not shared by exactly two faces, for example edge {edge} ({counts[bad[0]]} faces)'
    _, counts = np.unique(directed, axis=0, return_counts=True)
    if np.any(counts != 1):
        return 'neighbouring faces are wound in opposite senses'
    return None


@dataclass(frozen=True)
class Sheet:
    """A flat rectangle centred at the origin, for cloth and PBD cloth. A sheet has no inside.

    Parameters
    ----------
    size : float or (2,) floats
        Full size ``(lu, lv)`` in metres; a number makes a square.
    normal_axis : {'z', 'y', 'x'}, optional
        The local axis the sheet faces: ``'z'`` (default) puts it in the xy plane (lu along x, lv along y),
        ``'y'`` in the xz plane (lu along x, lv along z), ``'x'`` in the yz plane (lu along y, lv along z).
        Faces are wound so their normals point along +``normal_axis``.

    Raises
    ------
    SceneError
        A size is not finite and positive, or ``normal_axis`` is not one of the three.
    """

    size: tuple
    normal_axis: str = 'z'

    def __post_init__(self):
        object.__setattr__(self, 'size', _vector('Sheet', 'size', self.size, 2))
        if self.normal_axis not in ('x', 'y', 'z'):
            raise _scene_error(f"Sheet: normal_axis must be 'x', 'y' or 'z', got {self.normal_axis!r}")

    def _axes(self):
        normal = 'xyz'.index(self.normal_axis)
        u_axis, v_axis = (axis for axis in range(3) if axis != normal)
        return u_axis, v_axis, normal

    def bounds(self):
        """The local box of the sheet; zero thickness along ``normal_axis``."""
        u_axis, v_axis, _ = self._axes()
        upper = np.zeros(3)
        upper[u_axis], upper[v_axis] = self.size[0] / 2, self.size[1] / 2
        return -upper, upper

    def surface(self, spacing):
        """A regular grid of about ``spacing`` metres with alternating diagonals.

        Parameters
        ----------
        spacing : float
            Target edge length in metres; finite and positive.

        Returns
        -------
        vertices : ndarray, shape (n, 3), float64
            Vertex coordinates in the local frame, metres.
        faces : ndarray, shape (m, 3), int64
            Zero-based triangle corners, wound so their normals point along +``normal_axis``.

        Raises
        ------
        SceneError
            ``spacing`` is not finite and positive, or cuts the shape into more than 20,000,000 vertices.
        """
        spacing = _spacing('Sheet', spacing)
        u_axis, v_axis, normal = self._axes()
        nu, nv = (_segments('Sheet', length, spacing, 1) for length in self.size)
        _capped('Sheet', spacing, (nu + 1) * (nv + 1))
        u, v = np.meshgrid(np.linspace(-self.size[0] / 2, self.size[0] / 2, nu + 1),
                           np.linspace(-self.size[1] / 2, self.size[1] / 2, nv + 1), indexing='ij')
        vertices = np.zeros((u.size, 3))
        vertices[:, u_axis], vertices[:, v_axis] = u.reshape(-1), v.reshape(-1)
        faces = _grid_faces(nu, nv)
        if np.cross(np.eye(3)[u_axis], np.eye(3)[v_axis])[normal] < 0:
            faces = faces[:, [0, 2, 1]]
        return vertices, faces


@dataclass(frozen=True, eq=False)
class Polyline:
    """A path through points, for cables.

    Parameters
    ----------
    points : array_like, shape (n >= 2, 3)
        The path in metres, from one end to the other; consecutive points must differ. Kept as a
        read-only float64 array.

    Raises
    ------
    SceneError
        ``points`` does not have shape (n >= 2, 3), is not finite, or repeats a point.
    """

    points: np.ndarray

    def __post_init__(self):
        try:
            points = np.array(self.points, dtype=np.float64)
        except (TypeError, ValueError):
            raise _scene_error('Polyline: points must be numbers of shape (n >= 2, 3)') from None
        if points.ndim != 2 or points.shape[1] != 3 or len(points) < 2:
            raise _scene_error(f'Polyline: points must have shape (n >= 2, 3), got {points.shape}')
        if not np.isfinite(points).all():
            raise _scene_error('Polyline: points must be finite')
        lengths = np.linalg.norm(np.diff(points, axis=0), axis=1)
        if np.any(lengths == 0):
            raise _scene_error(f'Polyline: point {int(np.flatnonzero(lengths == 0)[0]) + 1} repeats the one before it')
        points.setflags(write=False)
        object.__setattr__(self, 'points', points)

    @classmethod
    def line(cls, start, end):
        """A straight segment.

        Parameters
        ----------
        start, end : array_like, shape (3,)
            The two end points in metres; they must differ.

        Returns
        -------
        Polyline
            The two-point path.
        """
        return cls([start, end])

    def bounds(self):
        """The axis-aligned bounding box of the points.

        Returns
        -------
        lower, upper : ndarray, shape (3,), float64
            Its corners, metres.
        """
        return self.points.min(0), self.points.max(0)

    def length(self):
        """Total length in metres."""
        return float(np.linalg.norm(np.diff(self.points, axis=0), axis=1).sum())

    def resample(self, spacing):
        """Points at equal arc length, about ``spacing`` metres apart; both ends kept exactly.

        Parameters
        ----------
        spacing : float
            Target distance between points along the path, metres; finite and positive.

        Returns
        -------
        numpy.ndarray
            ``(k >= 2, 3)`` float64 points.

        Raises
        ------
        SceneError
            ``spacing`` is not finite and positive, or cuts the shape into more than 20,000,000 vertices.
        """
        spacing = _spacing('Polyline', spacing)
        cumulative = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(self.points, axis=0), axis=1))])
        total = cumulative[-1]
        count = _segments('Polyline', total, spacing, 1)
        target = total * np.arange(count + 1) / count
        out = np.stack([np.interp(target, cumulative, self.points[:, axis]) for axis in range(3)], 1)
        out[0], out[-1] = self.points[0], self.points[-1]
        return out


SOLIDS = (Box, Sphere, Ellipsoid, Cylinder, Capsule, Mesh)
