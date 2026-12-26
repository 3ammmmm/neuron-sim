"""Taxel grid layout on one face of a geom or site, and the reading it produces."""

from dataclasses import dataclass
from typing import NamedTuple

import numpy as np

_FACES = ("+x", "-x", "+y", "-y", "+z", "-z")


class TactileReading(NamedTuple):
    """Forces and pressures on the taxels of one grid, one row per selected environment.

    Attributes
    ----------
    normal : numpy.ndarray
        ``(n, rows, cols)`` normal force in N on each taxel, positive when the contact presses into the pad.
    shear : numpy.ndarray
        ``(n, rows, cols, 2)`` tangential force in N on each taxel along the pad axes ``u`` and ``v``.
    pressure : numpy.ndarray
        ``(n, rows, cols)`` normal pressure in Pa: ``normal / area``.
    total : numpy.ndarray
        ``(n, 3)`` world force in N on the pad from the contacts that were counted.
    count : numpy.ndarray
        ``(n,)`` int32, number of contacts counted.
    """

    normal: np.ndarray
    shear: np.ndarray
    pressure: np.ndarray
    total: np.ndarray
    count: np.ndarray


@dataclass(frozen=True, eq=False)
class TaxelGrid:
    """A rectangular grid of taxels on one face of a geom or site.

    The pad is the face rectangle, centred at ``center`` and spanned by the axes ``u`` and ``v``, with the
    outward normal ``n``; all three are given in the frame of the geom or site, so the grid moves with it.
    Rows run along ``v`` and columns along ``u``: taxel ``(i, j)`` covers
    ``-half[0] + j * du <= a < -half[0] + (j + 1) * du`` and ``-half[1] + i * dv <= b < -half[1] + (i + 1) * dv``
    with ``du = 2 * half[0] / cols`` and ``dv = 2 * half[1] / rows``.

    Attributes
    ----------
    name : str
        Model name of the geom or site (``"geom <id>"`` or ``"site <id>"`` when it has none).
    kind : str
        ``"geom"`` or ``"site"``.
    element : int
        Id of the geom or site whose frame carries the grid.
    body : int
        Id of the body that holds it.
    geoms : tuple of int
        Model geom ids whose contacts the grid reads: the geom itself (every piece of it when its mesh is
        decomposed), or every geom of the site's body.
    shape : tuple of int
        ``(rows, cols)``: taxels along ``v`` and along ``u``.
    center : numpy.ndarray
        ``(3,)`` centre of the pad in the geom or site frame.
    axes : numpy.ndarray
        ``(3, 3)`` rows ``u``, ``v`` and ``n`` (outward normal) in the geom or site frame; ``u x v = n``.
    half : tuple of float
        Half sizes of the pad along ``u`` and ``v`` in m.
    depth : float
        A contact is counted when its distance from the pad plane along ``n`` is at most this, in m.
    area : float
        Area of one taxel in m^2.
    """

    name: str
    kind: str
    element: int
    body: int
    geoms: tuple[int, ...]
    shape: tuple[int, int]
    center: np.ndarray
    axes: np.ndarray
    half: tuple[float, float]
    depth: float
    area: float


def _index(value):
    return isinstance(value, (int, np.integer)) and not isinstance(value, (bool, np.bool_))


def _element(model, kind, key, count):
    from neuron_sim.errors import InvalidTypeError, OutOfRangeError, UnknownNameError
    from neuron_sim.sim import model_names

    names = model_names(model, kind)
    if isinstance(key, str):
        if key and key in names:
            return names.index(key), key
        raise UnknownNameError(_unknown(kind, key, names))
    if not _index(key):
        raise InvalidTypeError(f"{kind} must be a {kind} name or id, got {type(key).__name__}")
    if not 0 <= int(key) < count:
        raise OutOfRangeError(f"{kind} id {int(key)} out of range; the model has {count} {kind}s")
    element = int(key)
    label = names[element] if element < len(names) and names[element] else f"{kind} {element}"
    return element, label


def _unknown(kind, key, names):
    from neuron_sim.errors import unknown

    return unknown(kind, key, [name for name in names if name])


def _site_half(model, site):
    from neuron_sim.errors import InvalidArgumentError
    from neuron_sim.types import GeomType

    size = np.asarray(model.site_size, dtype=np.float64).reshape(-1, 3)[site]
    kind = int(np.asarray(model.site_type).reshape(-1)[site])
    radius = size[0]
    if kind == GeomType.BOX or kind == GeomType.ELLIPSOID:
        return size.copy()
    if kind == GeomType.SPHERE:
        return np.array([radius, radius, radius])
    if kind == GeomType.CAPSULE:
        return np.array([radius, radius, radius + size[1]])
    if kind == GeomType.CYLINDER:
        return np.array([radius, radius, size[1]])
    raise InvalidArgumentError(f"site {site} has type {kind}; a taxel grid needs a box, sphere, capsule, "
                               "cylinder or ellipsoid site")


def _pieces(model, element):
    """The model geoms of the geom ``element``: itself, or on a model with decomposed meshes every convex piece
    of its source geom, in id order."""
    if "geom_source" not in model.arrays:
        return (element,)
    source = np.asarray(model.geom_source).reshape(-1)
    return tuple(int(g) for g in np.flatnonzero(source == source[element]))


def _union_box(model, element, pieces):
    """``(origin, half3)``: the box in the frame of geom ``element`` that holds the bounding box of every piece.

    Each piece has its own frame on the body (``geom_pos``, ``geom_quat``); the corners of its bounding box are
    carried into the element's frame and the box is aligned with that frame.
    """
    from neuron_sim.primitives.vector_math.reference import quat_to_mat

    aabb = np.asarray(model.geom_aabb, dtype=np.float64).reshape(-1, 6)
    pos = np.asarray(model.geom_pos, dtype=np.float64).reshape(-1, 3)
    rot = quat_to_mat(np.asarray(model.geom_quat, dtype=np.float64).reshape(-1, 4))
    signs = np.array(np.meshgrid((-1.0, 1.0), (-1.0, 1.0), (-1.0, 1.0), indexing="ij")).reshape(3, -1).T
    pieces = np.asarray(pieces, dtype=np.intp)
    corners = aabb[pieces, None, :3] + signs[None] * aabb[pieces, None, 3:]          # (pieces, 8, 3) piece frames
    body = np.einsum("pij,pkj->pki", rot[pieces], corners) + pos[pieces, None]        # body frame
    local = (body.reshape(-1, 3) - pos[element]) @ rot[element]                       # element frame
    low, high = local.min(axis=0), local.max(axis=0)
    return (low + high) / 2, (high - low) / 2


def taxel_grid(sim, *, geom=None, site=None, shape=(4, 4), face="+z", depth=None):
    """Lay a grid of taxels over one face of a geom or a site.

    Parameters
    ----------
    sim : Sim or Model
        The simulation (or its engine model) the grid belongs to.
    geom, site : str or int, optional
        Exactly one: the full model name (``"hand/pad"`` in a Scene) or the id of a geom or a site. A geom
        grid reads the contacts of that geom and covers a face of its bounding box. A site grid reads the
        contacts of every geom of the site's body and covers a face of the site's box (sphere, capsule,
        cylinder and ellipsoid sites use their bounding box). On a Sim built with contact
        ``Options(nonconvex=...)`` a mesh geom is split into convex pieces; the name names the first piece
        and ids are model (piece) ids. A geom grid on such a geom reads the contacts of every piece of the
        mesh, and its face is that of the box, in the frame of the named piece, that holds the bounding boxes
        of all pieces.
    shape : tuple of int, default (4, 4)
        ``(rows, cols)``: taxels along ``v`` and along ``u``, both at least 1.
    face : str, default "+z"
        The face, by its outward normal in the geom or site frame: ``"+x"``, ``"-x"``, ``"+y"``, ``"-y"``,
        ``"+z"`` or ``"-z"``. ``u`` and ``v`` are the two other axes in cyclic order (for ``"+z"``: ``x``
        and ``y``), with signs such that ``u x v = n``.
    depth : float, optional
        Largest distance in m of a counted contact from the face plane along the normal. Default: the half
        size of the box along the normal, so contacts on the opposite face are not counted.

    Returns
    -------
    TaxelGrid
        The layout. Pass it to ``sim.query("tactile_taxels", grid=...)``.

    Raises
    ------
    InvalidArgumentError
        Both or neither of ``geom`` and ``site``; a bad ``shape``, ``face`` or ``depth``; a site of an
        unsupported type or on a body without geoms (also a ValueError).
    InvalidTypeError
        ``geom`` or ``site`` is neither a name nor an integer id (also a TypeError).
    UnknownNameError
        No geom or site has that name (also a KeyError).
    OutOfRangeError
        The id is out of range (also an IndexError).
    """
    from neuron_sim.errors import InvalidArgumentError

    model = getattr(sim, "_model", sim)
    if (geom is None) == (site is None):
        raise InvalidArgumentError("taxel_grid: give exactly one of geom and site")
    try:
        rows, cols = shape
    except (TypeError, ValueError):
        raise InvalidArgumentError(f"taxel_grid: shape must be (rows, cols), got {shape!r}") from None
    if not (_index(rows) and _index(cols)) or rows < 1 or cols < 1:
        raise InvalidArgumentError(f"taxel_grid: shape must be two positive integers, got {shape!r}")
    rows, cols = int(rows), int(cols)
    if face not in _FACES:
        raise InvalidArgumentError(f"taxel_grid: face must be one of {', '.join(_FACES)}, got {face!r}")
    if geom is not None:
        kind = "geom"
        element, label = _element(model, kind, geom, int(model.ngeom))
        geoms = _pieces(model, element)
        aabb = np.asarray(model.geom_aabb, dtype=np.float64).reshape(-1, 6)[element]
        origin, half3 = aabb[:3].copy(), aabb[3:].copy()
        if len(geoms) > 1:
            origin, half3 = _union_box(model, element, geoms)
        body = int(np.asarray(model.geom_bodyid).reshape(-1)[element])
    else:
        kind = "site"
        element, label = _element(model, kind, site, int(model.nsite))
        origin, half3 = np.zeros(3), _site_half(model, element)
        body = int(np.asarray(model.site_bodyid).reshape(-1)[element])
        geoms = tuple(int(g) for g in np.flatnonzero(np.asarray(model.geom_bodyid).reshape(-1) == body))
        if not geoms:
            raise InvalidArgumentError(f"taxel_grid: site {label!r} is on body {body}, which has no geoms")
    normal_axis = "xyz".index(face[1])
    sign = 1.0 if face[0] == "+" else -1.0
    first, second = (normal_axis + 1) % 3, (normal_axis + 2) % 3
    eye = np.eye(3)
    axes = np.stack((eye[first], sign * eye[second], sign * eye[normal_axis]))
    half = (float(half3[first]), float(half3[second]))
    if min(half) <= 0 or not np.all(np.isfinite(half)):
        raise InvalidArgumentError(f"taxel_grid: the {face} face of {kind} {label!r} has no finite area")
    if depth is None:
        depth = float(half3[normal_axis])
    elif isinstance(depth, (bool, np.bool_)) or not isinstance(depth, (int, float, np.integer, np.floating)):
        raise InvalidArgumentError(f"taxel_grid: depth must be a number, got {depth!r}")
    depth = float(depth)
    if not np.isfinite(depth) or depth < 0:
        raise InvalidArgumentError(f"taxel_grid: depth must be finite and nonnegative, got {depth}")
    center = origin + sign * half3[normal_axis] * eye[normal_axis]
    center.flags.writeable = False
    axes.flags.writeable = False
    area = (2.0 * half[0] / cols) * (2.0 * half[1] / rows)
    return TaxelGrid(name=label, kind=kind, element=element, body=body, geoms=geoms, shape=(rows, cols),
                     center=center, axes=axes, half=half, depth=depth, area=area)
