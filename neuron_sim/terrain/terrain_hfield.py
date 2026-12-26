"""Terrains as MuJoCo height fields: the arrays, a model-spec geom, MJCF text and the contact table.

A height field in MJCF has ``nrow`` rows of ``ncol`` elevation values, row-major, the first row at
``y = -size[1]`` and the first column at ``x = -size[0]``. The loader rescales the values to ``[0, 1]``
and multiplies them by ``size[2]``; ``size[3]`` is the thickness of the solid below the lowest point.
A terrain with heights ``h`` from ``lo`` to ``hi`` therefore becomes

- ``data = (h - lo) / (hi - lo)`` (all zero when the terrain is flat),
- ``size = (size_x / 2, size_y / 2, hi - lo, base)``, with ``size[2] = 1e-3`` when the terrain is flat,
- a geom placed at ``pos + (0, 0, lo)``,

so that the surface above terrain-centred ``(x, y)`` is at ``pos_z + h`` at every sample. Between
samples the height field is made of triangles, so it can differ slightly from the bilinear
:meth:`neuron_sim.terrain.Terrain.height_at` inside a cell that is not planar.

Which shapes collide with a height field on which device is reported by :func:`contact_shapes`.
"""

from typing import NamedTuple

import numpy as np

from neuron_sim import ops
from neuron_sim.ops.operator import STATUS_DEVICES, Operator

OPERATOR = Operator(
    name="terrain_hfield",
    summary="Height-field arrays, model-spec geoms and MJCF text for terrains, and the contact table by device.",
    host=("HField", "hfield_arrays", "add_to_spec", "to_mjcf", "contact_shapes"),
    status="reference",
    pattern="host",
)

_FLAT_TOP = 1e-3
"""``size[2]`` of a flat terrain: the loader needs a positive height scale."""

_DEFAULT_FRICTION = (1.0, 0.005, 0.0001)
"""Sliding, torsional and rolling friction of a geom when nothing else is set."""

_SHAPE_OPERATORS = (
    ("sphere", "narrowphase_hfield_sphere"),
    ("capsule", "narrowphase_hfield_capsule"),
    ("box", "narrowphase_hfield_convex"),
    ("mesh", "narrowphase_hfield_convex"),
)

_NO_CONTACT = ("ellipsoid", "cylinder", "plane")


def _fail(message):
    from neuron_sim.errors import InvalidArgumentError

    return InvalidArgumentError(message)


def _finite(value, name):
    if isinstance(value, bool):
        raise _fail(f"{name} must be a number, got {value!r}")
    try:
        number = float(value)
    except (TypeError, ValueError):
        raise _fail(f"{name} must be a number, got {value!r}") from None
    if not np.isfinite(number):
        raise _fail(f"{name} must be finite, got {number}")
    return number


def _vector(value, size, name):
    try:
        values = np.asarray(value, dtype=np.float64)
    except (TypeError, ValueError):
        raise _fail(f"{name} must be {size} numbers, got {value!r}") from None
    if values.shape != (size,):
        raise _fail(f"{name} must be {size} numbers, got shape {values.shape}")
    if not np.all(np.isfinite(values)):
        raise _fail(f"{name} must be finite, got {values.tolist()}")
    return [float(item) for item in values]


def _name(name):
    if not isinstance(name, str) or not name:
        raise _fail(f"name must be a non-empty string, got {name!r}")
    return name


def _rgba(rgba):
    colour = _vector(rgba, 4, "rgba")
    if any(item < 0 or item > 1 for item in colour):
        raise _fail(f"rgba values must be between 0 and 1, got {colour}")
    return colour


def _friction(current, value):
    """Geom friction from a sliding coefficient (the other two kept from ``current``) or all three.

    None may be negative. The argument order is that of the scene's helper of the same name.
    """
    if np.ndim(value) == 0:
        values = [_finite(value, "friction"), *(float(item) for item in list(current)[1:3])]
    else:
        values = _vector(value, 3, "friction")
    if any(item < 0 for item in values):
        raise _fail(f"friction must not be negative, got {values}")
    return values


def _attribute(text):
    """Text escaped for a double-quoted XML attribute."""
    return (text.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;").replace('"', "&quot;"))


def _numbers(values):
    return " ".join(repr(float(item)) for item in values)


class HField(NamedTuple):
    """The arrays of a MuJoCo height field made from a terrain.

    Attributes
    ----------
    nrow, ncol : int
        Rows (along Y) and columns (along X) of elevation values.
    size : tuple of 4 floats
        ``(half_x, half_y, top, base)`` in metres: half extents, height of the highest point above the
        lowest, and thickness of the solid below the lowest point.
    data : numpy.ndarray
        ``float32`` elevation values in ``[0, 1]``, shape ``(nrow * ncol,)``, row-major, first row at
        ``-half_y``.
    offset : float
        Lowest terrain height in metres: the geom sits this far above the placement height.
    """

    nrow: int
    ncol: int
    size: tuple
    data: np.ndarray
    offset: float


def hfield_arrays(terrain, horizontal_scale=None, *, base=1.0):
    """Height-field arrays of a terrain.

    Parameters
    ----------
    terrain : Terrain or array_like
        A :class:`neuron_sim.terrain.Terrain` (any object with ``heights`` and ``horizontal_scale``), or a
        2-D height array in metres, row ``i`` along +Y and column ``j`` along +X.
    horizontal_scale : float, optional
        Sample spacing in metres; required for an array, not given for a terrain.
    base : float, optional
        Thickness of the solid below the lowest point in metres, positive.

    Returns
    -------
    HField
        ``data = (heights - lo) / (hi - lo)`` (zeros when flat), ``size = (size_x / 2, size_y / 2,
        hi - lo, base)`` (``size[2] = 1e-3`` when flat) and ``offset = lo``.

    Raises
    ------
    InvalidArgumentError
        ``horizontal_scale`` is missing for an array or given with a terrain, or a value is out of range.
    ShapeError
        The array is not 2-D with at least 2 rows and 2 columns.
    """
    if hasattr(terrain, "heights") and hasattr(terrain, "horizontal_scale"):
        if horizontal_scale is not None:
            raise _fail("horizontal_scale is taken from the terrain; give it only with a height array")
        values = np.asarray(terrain.heights, dtype=np.float64)
        scale = _finite(terrain.horizontal_scale, "horizontal_scale")
        if values.ndim != 2 or min(values.shape) < 2 or not np.all(np.isfinite(values)) or scale <= 0:
            raise _fail("the terrain must hold finite 2-D heights with at least 2 rows and 2 columns and a "
                        "positive horizontal_scale")
    else:
        if horizontal_scale is None:
            raise _fail("a height array needs horizontal_scale")
        from neuron_sim.terrain import terrain_grid

        checked = terrain_grid.from_heights(terrain, horizontal_scale)
        values, scale = checked.heights, checked.horizontal_scale
    thickness = _finite(base, "base")
    if thickness <= 0:
        raise _fail(f"base must be positive, got {thickness:g}")
    rows, cols = values.shape
    low, high = float(values.min()), float(values.max())
    span = high - low
    if span > 0:
        data = ((values - low) / span).astype(np.float32).ravel()
        top = span
    else:
        data = np.zeros(rows * cols, dtype=np.float32)
        top = _FLAT_TOP
    size = ((cols - 1) * scale / 2, (rows - 1) * scale / 2, top, thickness)
    return HField(int(rows), int(cols), tuple(float(item) for item in size), data, low)


def add_to_spec(spec, terrain, *, name="terrain", pos=(0, 0, 0), base=1.0, friction=None, rgba=None):
    """Add a terrain to a MuJoCo model spec: one height-field asset and one geom on the world body.

    Parameters
    ----------
    spec : mujoco.MjSpec
        The spec to add to.
    terrain : Terrain
        The terrain (any object with ``heights`` and ``horizontal_scale``).
    name : str, optional
        Name of both the height-field asset and the geom.
    pos : sequence of 3 floats, optional
        Placement point of the terrain's centre; heights are relative to ``pos[2]``.
    base : float, optional
        Thickness of the solid below the lowest point in metres, positive.
    friction : float or sequence of 3 floats, optional
        Sliding friction (the geom keeps its torsional and rolling friction), or all three.
    rgba : sequence of 4 floats, optional
        Colour, each value in ``[0, 1]``.

    Returns
    -------
    mujoco.MjsGeom
        The new geom.

    Raises
    ------
    InvalidArgumentError
        An argument is not valid.
    """
    from neuron_sim.runtime import loader

    label = _name(name)
    place = _vector(pos, 3, "pos")
    colour = None if rgba is None else _rgba(rgba)
    if friction is not None:
        _friction(_DEFAULT_FRICTION, friction)          # checked before the spec changes
    field = hfield_arrays(terrain, base=base)
    spec.add_hfield(name=label, nrow=field.nrow, ncol=field.ncol, size=list(field.size),
                    userdata=field.data.tolist())
    geom = spec.worldbody.add_geom(name=label, type=loader.mujoco.mjtGeom.mjGEOM_HFIELD, hfieldname=label,
                                   pos=[place[0], place[1], place[2] + field.offset])
    if colour is not None:
        geom.rgba = colour
    if friction is not None:
        geom.friction = _friction(geom.friction, friction)
    return geom


def to_mjcf(terrain, *, name="terrain", pos=(0, 0, 0), base=1.0, friction=None, rgba=None):
    """A complete MJCF model holding a terrain as a height-field geom.

    Parameters
    ----------
    terrain : Terrain
        The terrain (any object with ``heights`` and ``horizontal_scale``).
    name, pos, base, friction, rgba
        As in :func:`add_to_spec`; a scalar friction sets the sliding coefficient and keeps the default
        torsional and rolling coefficients.

    Returns
    -------
    str
        ``<mujoco model="terrain">`` with an ``<hfield>`` asset whose ``elevation`` attribute lists the
        normalised data row-major, last row (largest y) first, the order MuJoCo reads it in, and one
        ``hfield`` geom on the world body.

    Raises
    ------
    InvalidArgumentError
        An argument is not valid.
    """
    label = _attribute(_name(name))
    place = _vector(pos, 3, "pos")
    field = hfield_arrays(terrain, base=base)
    extras = ""
    if friction is not None:
        extras += f' friction="{_numbers(_friction(_DEFAULT_FRICTION, friction))}"'
    if rgba is not None:
        extras += f' rgba="{_numbers(_rgba(rgba))}"'
    # MuJoCo reads the elevation attribute top row first, like an image: the row of largest y comes first and the
    # compiler flips the rows into hfield_data (MjSpec userdata is taken as it is, in hfield_data order).
    rows = field.data.reshape(field.nrow, field.ncol)[::-1]
    elevation = " ".join(f"{item:.9g}" for item in rows.ravel().tolist())
    return (
        '<mujoco model="terrain">\n'
        '  <asset>\n'
        f'    <hfield name="{label}" nrow="{field.nrow}" ncol="{field.ncol}" size="{_numbers(field.size)}"\n'
        f'            elevation="{elevation}"/>\n'
        '  </asset>\n'
        '  <worldbody>\n'
        f'    <geom name="{label}" type="hfield" hfield="{label}" '
        f'pos="{_numbers((place[0], place[1], place[2] + field.offset))}"{extras}/>\n'
        '  </worldbody>\n'
        '</mujoco>\n'
    )


def contact_shapes():
    """Which geom shapes collide with a height field, and the devices on which each routine is verified.

    Spheres, capsules, boxes and meshes have a height-field routine and collide with a height field on
    every device; no device refuses them. The table says where each routine is verified. It is read
    from the status of the height-field contact operators, so it follows the engine as those operators
    are verified on more devices.

    Returns
    -------
    dict
        Shape name to the tuple of device names (``"cpu"``, ``"simulator"``, ``"trainium"``) on which its
        height-field routine is verified, for ``"sphere"``, ``"capsule"``, ``"box"``, ``"mesh"``,
        ``"ellipsoid"``, ``"cylinder"`` and ``"plane"``. An empty tuple means the shape has no routine and
        no contact on any device: a model with an ellipsoid or cylinder that can touch a height field is
        refused when it is built (set those geoms' ``contype`` and ``conaffinity`` to 0 or exclude the
        pair), and a plane never touches a height field.
    """
    table = {}
    for shape, operator in _SHAPE_OPERATORS:
        table[shape] = STATUS_DEVICES[ops.get(operator).status]
    for shape in _NO_CONTACT:
        table[shape] = ()
    return table
