"""FEM bodies: the setup tables of the tetrahedral step and the builder behind ``Scene.add_deformable("fem", ...)``.

Tables
    The tetrahedral step (``ns.fem.Options(mesh, state)``) takes a shared mesh with its material table and an
    environment-first state record. Three public functions make them from plain arrays:

    - :func:`fem_mesh`: every ``ns.fem.MODEL_FIELDS`` array (nodes, tetrahedra, identities and one row per
      material) plus the sizes ``nnode``, ``ntet`` and ``nmaterial``;
    - :func:`fem_state`: every ``ns.fem.FIELDS`` array zero-filled (identity fields ``-1``), with the fields
      given by name copied in;
    - :func:`fem_tables`: both, filled for a body at rest: environment ids, positions at the reference
      nodes, initial velocities, the body acceleration (gravity), element densities, fixed nodes, valid
      elements, the per-node step and lumped masses. The result passes the step's own check
      (``fem_step_state.validate``).

    Lumped masses: each tetrahedron gives a quarter of ``density x volume`` to each corner (``nodal_mass``);
    ``inv_mass`` is its inverse, zero for fixed nodes. The elastic advance recomputes both from the
    densities before every step (same values); the history advance reads ``inv_mass`` as given.

Builder
    ``KIND``, ``MATERIALS``, ``OPTIONS``, ``SOURCES``, :func:`make_geometry`, :func:`numerics` and :func:`build`
    follow the builder contract of ``bodies``. A body is a shape or a closed surface mesh filled with
    tetrahedra (``tetrahedralizer``: ``'voxel'`` by default, ``'tetgen'`` or ``'tetwild'`` when those
    packages are installed), a tetrahedral file (``.msh``, ``.vtk``, ``.node`` + ``.ele``) or tetrahedral
    arrays (``Scene.add_deformable(tets=...)``, such as a ``ns.usd.tet_meshes`` layout). All FEM bodies
    of a scene share one mesh and one Options; each body owns a contiguous block of nodes.

    - Materials: :class:`FemElastic` (every device) or the history materials :class:`FemPlastic` and
      :class:`FemViscoelastic` (``Options(history=True)``, cpu and simulator only). Elastic and history
      bodies cannot share a scene: the step runs one advance for the whole mesh. The history advance applies
      no body load, so gravity does not act on history bodies (a warning says so).
    - Size on the simulator and trainium: :func:`build` picks the path by size. A mesh whose step fits one
      SBUF partition of 212,984 bytes keeps today's kernels, one environment per partition: 492 bytes per
      tetrahedron and 128 per node in the simulator's fused kernel, 372 bytes per tetrahedron in trainium's
      largest stage kernel (:func:`_step_bytes` replays the kernels and gives the exact bytes they declare in
      SBUF); about 380 tetrahedra on the simulator and 570 on trainium for a voxel bar. A larger elastic mesh
      takes the wide path on both devices (``ns.fem.Options(partitions=128)``): one environment spread over the
      128 partitions of a launch, with the mesh connectivity on the matrix engine, one launch per environment.
      Its largest stage needs 372 bytes per row of 128 tetrahedra in each partition (:func:`_wide_step_bytes`),
      so up to 73,216 tetrahedra fit (fewer with more than about 86,000 nodes). A larger elastic mesh without
      ``attach=`` takes the streamed path (still ``partitions=128``): the fields stay in device memory (HBM) and
      the five stage kernels pass them through SBUF a few rows at a time, so the SBUF they need does not grow with
      the mesh (:func:`_stream_stage_bytes`); the limits are the device memory of one NeuronCore, about 12 GiB
      (est.) for the environments' fields (:func:`_stream_hbm_bytes`, about 824 bytes per tetrahedron and 184
      per node and environment), the mesh order (a group's window must fit one partition) and time. With
      ``attach=`` the wide path runs
      on the simulator (the fem-rigid link at 128 partitions per environment) and is refused on trainium. History
      materials have no wide path: on the simulator their one kernel keeps one environment per partition, and a
      mesh whose tables alone pass one partition (at least 204 bytes per tetrahedron and 48 per node,
      :func:`_history_table_bytes`) is refused. :func:`build` refuses these with the sizes and the bytes they need;
      cpu has no such limit.
    - ``pin`` fixes nodes (``fixed``, zero inverse mass).
    - ``attach=[(selector, name), ...]`` ties the selected nodes to a rigid body through the fem-rigid link
      of ``ns.coupling``: one link per node, at the node's rest position, on the body named (an entity
      with a single root body, or a model body). The declaration is made by the ``scene_fem_rigid_links``
      tool from the scene at its initial pose. Each link is a spring and damper between the node and its
      anchor on the body; the defaults are listed in :func:`build`, and
      ``sim.solver('coupling').write(stiffness=..., damping=..., active=...)`` changes them.

Positions and velocities of a body are read and written through ``sim.solver('fem')``, or through
``sim.solver('coupling')`` when the scene attaches FEM nodes to a rigid body.
"""

import math
import os
import warnings
from types import MappingProxyType, SimpleNamespace

import numpy as np

from neuron_sim.deformables import mesh_files, samplers, shapes
from neuron_sim.deformables.bodies import Built, DeferredOptions, SliceView, check_devices
from neuron_sim.deformables.materials import FemElastic, FemPlastic, FemViscoelastic, lame
from neuron_sim.ops.operator import Operator
from neuron_sim.runtime import layout

OPERATOR = Operator(
    name="build_fem",
    summary="FEM setup tables (mesh, material table and state) and the FEM builder of Scene.add_deformable, "
            "with pinned nodes and rigid attachments.",
    reference=(),
    kernel=(),
    static=(),
    host=("KIND", "MATERIALS", "OPTIONS", "SOURCES", "fem_state", "fem_mesh", "fem_tables", "make_geometry",
          "numerics", "build"),
    device_entry=None,
    status="reference",
    internal=False,
)

KIND = "fem"
"""The deformable kind this module builds."""

MATERIALS = (FemElastic, FemPlastic, FemViscoelastic)
"""Accepted material classes; the first is the default."""

OPTIONS = MappingProxyType({"tetrahedralizer": "voxel"})
"""Kind-specific ``add_deformable`` keywords and their defaults: ``tetrahedralizer`` is a ``samplers.METHODS``
name (``'voxel'``, ``'tetgen'`` or ``'tetwild'``)."""

SOURCES = ("shape", "mesh", "file", "tets")
"""Accepted sources: a solid shape, a closed surface mesh, a tetrahedral file, or tetrahedral arrays
(``('tets', (nodes, tets))``, from ``Scene.add_deformable(tets=...)``)."""

_DEFAULT_DIVISIONS = 6          # default resolution: the smallest world extent of the shape / this
_ASSET = "fem"                  # asset name of the merged FEM mesh in the scene given to scene_fem_rigid_links
_LINK_LIMIT = 0.25              # attachment spring: (omega dt)^2 of the node-body pair, a quarter of the explicit limit
_PARTITION_BYTES = 212984       # bytes of one SBUF partition (runtime.conv.CAPACITY): one environment on device
_KERNEL_DEVICES = ("sim", "trn")    # devices whose elastic FEM step is the NKI kernel, one environment per partition
_WIDE_PARTITIONS = 128          # partitions per environment of the wide FEM path: one environment per launch
_BLOCK = 128                    # partitions of one launch (runtime.exchange_ops.static.BLOCK)
_IDENTITY_BYTES = 4 * _BLOCK    # the transpose identity a gather reads (runtime.exchange_ops.kernel.IDENTITY_BYTES)
_WIDE_IDENTITY = (_IDENTITY_BYTES, 0, _IDENTITY_BYTES, 0)    # per wide stage: deform and reduce gather
_STREAM_STAGES = ("stream_deform", "stream_material", "stream_load", "stream_reduce", "stream_advance")
_STREAM_IDENTITY = (_IDENTITY_BYTES, 0, _IDENTITY_BYTES, 0, 0)  # per streamed stage: deform and load gather
# Streamed blocks tried in turn (element rows per gather group, node rows per sum group, rows per material and
# advance group), each with the window slacks of _STREAM_SLACKS and, for each, two SBUF buffers and then one: the
# first whose five stage kernels fit one partition.
_STREAM_TRIES = ((4, 2, 64), (2, 1, 32), (1, 1, 16))
# Window slacks tried per blocks (fem_stream_layout.Blocks.slack): the default, whose wider windows cut the loop
# segments, then 0, the narrowest windows, which need the least SBUF.
_STREAM_SLACKS = (256, 0)
# HBM of one NeuronCore (est.): 96 GiB per trn2 chip over its 8 cores. A chip run must confirm one core's share.
_HBM_BYTES = 12 * 1024 ** 3
# Words the streamed path keeps in HBM per slot (one of 128 partitions x one row) of one environment: the FEM
# fields stored wide on the device (124 per element, the gradient scratch included; 26 per node) and the
# values the five stages hand on (82 per element: gradients 18, stresses and forces 51, element mass and load
# 13; 20 per node: the node sums 11, the new motion and reaction 9).
_STREAM_ELEMENT_WORDS = 124 + 82
_STREAM_NODE_WORDS = 26 + 20
# Words per element slot of the mesh tables the five stage kernels embed (corner table 4 in three stages, shape
# gradients 9, geometry 13, material 4, corner coordinates 12): held once, whatever the environments.
_STREAM_TABLE_WORDS = 3 * 4 + 9 + 13 + 4 + 12
# The tables the simulator's history kernel (fem_step_entry.emit_history) loads before it computes anything, in
# words: per tetrahedron valid, history (9), plastic strain (9), equivalent strain, geometry and inverse (23),
# parameters (5) and three masks; per node position (3), velocity (3), fixed, dt, inverse mass and reference (3).
_HISTORY_TET_WORDS = 1 + 9 + 9 + 1 + 23 + 5 + 3
_HISTORY_NODE_WORDS = 3 + 3 + 1 + 1 + 1 + 3

def _refuse(message):
    from neuron_sim.errors import SceneError

    raise SceneError(message)


# --------------------------------------------------------------------------------------------- tables

def fem_state(mesh, nenv, dtype, **fields):
    """The FEM state record with every ``ns.fem.FIELDS`` array, zero-filled, and the given fields copied in.

    Parameters
    ----------
    mesh : object
        The mesh (:func:`fem_mesh`): its sizes ``nnode``, ``ntet`` and ``nmaterial`` size the arrays.
    nenv : int
        Number of environments (the leading axis of every array).
    dtype : numpy dtype
        Real dtype (``float32`` or ``float64``); integer fields are ``int64``, flags ``bool``.
    **fields
        Field name -> value, assigned into the zero-filled array with NumPy broadcasting and casting (a
        ``(nnode, 3)`` array fills every environment).

    Returns
    -------
    FemData
        ``ns.fem.FemData(nenv, dtype, ...)``. Real fields start at 0, integer fields (``env_id``) at -1 and
        flags at False before ``fields`` are applied.

    Raises
    ------
    SceneError
        A field name that is not one of ``ns.fem.FIELDS``, or a value that does not fit its field.
    """
    from neuron_sim.fem.core import fem_step_state as fem

    kinds = dict(real=dtype, int=np.int64, bool=bool)
    arrays = {spec.name: np.full((nenv, *layout.field_shapes(spec, mesh)[0]), spec.zero, kinds[spec.kind])
              for spec in fem.FIELDS}
    unknown = sorted(set(fields) - arrays.keys())
    if unknown:
        _refuse(f"fem_state: unknown field(s) {unknown}; the FEM state fields are {', '.join(arrays)}")
    for name, value in fields.items():
        target = arrays[name]
        try:
            target[...] = value
        except (TypeError, ValueError) as error:
            _refuse(f"fem_state: field {name!r} has shape {target.shape} and dtype {target.dtype}; the value of "
                    f"shape {np.shape(value)} does not fit ({error})")
    return fem.FemData(nenv, dtype, **arrays)


def _material_tuple(materials, what):
    """``materials`` as a non-empty tuple of objects with ``table_row``; one object is accepted alone."""
    if hasattr(materials, "table_row"):
        materials = (materials,)
    try:
        materials = tuple(materials)
    except TypeError:
        _refuse(f"{what}: materials must be a FEM material or a sequence of them, got {type(materials).__name__}")
    if not materials:
        _refuse(f"{what}: at least one material is needed")
    for material in materials:
        if not callable(getattr(material, "table_row", None)):
            _refuse(f"{what}: {type(material).__name__} is not a FEM material; use FemElastic, FemPlastic or "
                    "FemViscoelastic")
    history = {bool(getattr(material, "history", False)) for material in materials}
    if len(history) > 1:
        names = sorted({type(material).__name__ for material in materials})
        _refuse(f"{what}: the materials {names} mix elastic and history models; the FEM step runs one advance "
                "for the whole mesh, so use either FemElastic only or FemPlastic and FemViscoelastic only")
    return materials


def _identities(what, values, count):
    if values is None:
        return np.arange(count, dtype=np.int64)
    array = np.asarray(values)
    if array.shape != (count,) or (array.size and array.dtype.kind not in "iu"):
        _refuse(f"fem_mesh: {what} must be {count} integers, got dtype {array.dtype} and shape {array.shape}")
    return array.astype(np.int64)


def fem_mesh(nodes, tets, materials, material_index=None, *, node_id=None, element_id=None, material_key=None,
             dtype=np.float32):
    """The shared tetrahedral mesh and material table that ``ns.fem.Options`` takes.

    Parameters
    ----------
    nodes : array_like, shape (n, 3)
        Reference node positions, metres.
    tets : array_like, shape (m, 4)
        Zero-based node indices of each tetrahedron (non-degenerate).
    materials : FEM material or sequence of them
        :class:`FemElastic`, :class:`FemPlastic` or :class:`FemViscoelastic`; elastic and history materials
        cannot be mixed. Each material gives one row of the table (``table_row``): ``lame_lambda``,
        ``lame_mu``, the damping viscosities ``bulk`` and ``shear``, ``plastic`` and the five
        ``parameters`` (zero for elastic, the J2 or Maxwell row for history materials).
    material_index : array_like, shape (m,), optional
        Row of each tetrahedron in ``materials``; may be omitted when there is one material.
    node_id, element_id, material_key : array_like, optional
        Unique nonnegative identities of the nodes, tetrahedra and materials; default ``arange``.
        ``source_id`` is ``node_id`` and ``material_id`` is ``material_key[material_index]``.
    dtype : numpy dtype, optional
        Real dtype of the arrays; it must be the dtype of the state the mesh goes with.

    Returns
    -------
    types.SimpleNamespace
        ``nnode``, ``ntet``, ``nmaterial`` and one array per ``ns.fem.MODEL_FIELDS`` spec.

    Raises
    ------
    SceneError
        Bad shapes, indices out of range, non-finite nodes or mixed elastic and history materials.
    """
    materials = _material_tuple(materials, "fem_mesh")
    try:
        nodes = np.asarray(nodes, dtype=np.float64)
        tets = np.asarray(tets)
    except (TypeError, ValueError):
        _refuse("fem_mesh: nodes must be numbers of shape (n, 3) and tets integers of shape (m, 4)")
    if nodes.ndim != 2 or nodes.shape[1] != 3 or not len(nodes) or not np.isfinite(nodes).all():
        _refuse(f"fem_mesh: nodes must be finite with shape (n >= 1, 3), got shape {nodes.shape}")
    if tets.ndim != 2 or tets.shape[1] != 4 or not len(tets) or tets.dtype.kind not in "iu":
        _refuse(f"fem_mesh: tets must be integers of shape (m >= 1, 4), got dtype {tets.dtype} and shape "
                f"{tets.shape}")
    tets = tets.astype(np.int64)
    if tets.min() < 0 or tets.max() >= len(nodes):
        _refuse(f"fem_mesh: a tetrahedron refers to a node outside 0..{len(nodes) - 1}")
    nnode, ntet, nmaterial = len(nodes), len(tets), len(materials)
    if material_index is None:
        if nmaterial != 1:
            _refuse(f"fem_mesh: {nmaterial} materials need a material_index for each of the {ntet} tetrahedra")
        material_index = np.zeros(ntet, dtype=np.int64)
    index = np.asarray(material_index)
    if index.shape != (ntet,) or index.dtype.kind not in "iu":
        _refuse(f"fem_mesh: material_index must be {ntet} integers, got dtype {index.dtype} and shape {index.shape}")
    index = index.astype(np.int64)
    if index.min() < 0 or index.max() >= nmaterial:
        _refuse(f"fem_mesh: material_index must be in 0..{nmaterial - 1}")
    node_id = _identities("node_id", node_id, nnode)
    element_id = _identities("element_id", element_id, ntet)
    material_key = _identities("material_key", material_key, nmaterial)
    rows = [material.table_row() for material in materials]

    def column(name, kind):
        return np.array([row[name] for row in rows], dtype=kind)

    return SimpleNamespace(
        nnode=nnode, ntet=ntet, nmaterial=nmaterial,
        node_id=node_id, source_id=node_id.copy(), reference=nodes.astype(dtype), tets=tets,
        element_id=element_id, material_index=index, material_id=material_key[index], material_key=material_key,
        lame_lambda=column("lame_lambda", dtype), lame_mu=column("lame_mu", dtype), bulk=column("bulk", dtype),
        shear=column("shear", dtype), plastic=column("plastic", bool),
        parameters=np.array([row["parameters"] for row in rows], dtype=dtype).reshape(nmaterial, 5),
    )


def _volumes(reference, tets):
    """Unsigned tetrahedron volumes (m,), float64, m^3."""
    corners = np.asarray(reference, dtype=np.float64)[tets]
    edges = corners[:, 1:] - corners[:, :1]
    return np.abs(np.einsum("ij,ij->i", edges[:, 0], np.cross(edges[:, 1], edges[:, 2]))) / 6.0


def _lumped(reference, tets, density):
    """Lumped node masses (n,), float64: a quarter of each tetrahedron's mass to each corner."""
    mass = np.zeros(len(reference), dtype=np.float64)
    np.add.at(mass, tets.reshape(-1), np.repeat(density * _volumes(reference, tets) / 4.0, 4))
    return mass


def fem_tables(nodes, tets, materials, material_index=None, *, nenv=1, dtype=np.float32, fixed=None,
               velocity=None, acceleration=(0.0, 0.0, -9.81), dt=1 / 500):
    """The mesh and initial state of the tetrahedral step for a body at rest at its reference nodes.

    Parameters
    ----------
    nodes, tets, materials, material_index
        As for :func:`fem_mesh` (default identities).
    nenv : int, optional
        Number of environments; every environment starts the same.
    dtype : numpy dtype, optional
        Real dtype of mesh and state (the simulation dtype).
    fixed : array_like of bool, optional
        ``(n,)`` or ``(nenv, n)``: nodes that do not move (zero inverse mass). Default none.
    velocity : array_like, optional
        Initial node velocity, m/s: ``(3,)``, ``(n, 3)`` or ``(nenv, n, 3)``. Default zero.
    acceleration : array_like, optional
        Body acceleration of every node, m/s^2 (gravity): ``(3,)``, ``(n, 3)`` or ``(nenv, n, 3)``.
    dt : float or array_like, optional
        Step of every node, s: a positive number or an array broadcast to ``(nenv, n)``. FEM terms, step
        options and queries take one step per environment, so with any of them the step must be uniform
        within each environment (hold a node with ``fixed``, not a zero step).

    Returns
    -------
    (mesh, state)
        ``mesh`` from :func:`fem_mesh` and ``state`` from :func:`fem_state` with ``env_id = arange(nenv)``,
        ``position`` = the reference nodes, ``velocity``, ``acceleration``, ``density`` of each element from
        its material, ``fixed``, ``valid = True``, ``dt``, the lumped ``nodal_mass`` and ``inv_mass`` (zero
        where fixed). Every other field is zero. The pair passes ``fem_step_state.validate``.

    Raises
    ------
    SceneError
        Invalid arguments (see :func:`fem_mesh`), a non-boolean ``fixed``, a step that is not positive and
        finite, or tables the step's check refuses (the message gives its reason).
    """
    from neuron_sim.fem.core import fem_step_state as fem

    materials = _material_tuple(materials, "fem_tables")
    mesh = fem_mesh(nodes, tets, materials, material_index, dtype=dtype)
    if isinstance(nenv, bool) or not isinstance(nenv, (int, np.integer)) or nenv < 0:
        _refuse(f"fem_tables: nenv must be a nonnegative integer, got {nenv!r}")
    shape = (int(nenv), mesh.nnode)
    if fixed is None:
        fixed = np.zeros(mesh.nnode, dtype=bool)
    fixed = np.asarray(fixed)
    if fixed.dtype != np.bool_:
        _refuse(f"fem_tables: fixed must be a boolean mask, got dtype {fixed.dtype}")
    try:
        fixed = np.broadcast_to(fixed, shape)
    except ValueError:
        _refuse(f"fem_tables: fixed must have shape ({mesh.nnode},) or {shape}, got {fixed.shape}")
    steps = np.asarray(dt, dtype=np.float64)
    if not np.all(np.isfinite(steps)) or np.any(steps <= 0):
        _refuse(f"fem_tables: dt must be positive and finite, got {dt!r}")
    density = np.array([float(material.density) for material in materials], dtype=np.float64)
    element_density = density[mesh.material_index]
    nodal_mass = _lumped(mesh.reference, mesh.tets, element_density)
    nodal = np.broadcast_to(nodal_mass, shape)
    inv_mass = np.zeros(shape, dtype=np.float64)
    np.divide(1.0, nodal, out=inv_mass, where=~fixed & (nodal > 0))
    state = fem_state(
        mesh, int(nenv), dtype,
        env_id=np.arange(nenv), position=mesh.reference, velocity=0.0 if velocity is None else velocity,
        acceleration=acceleration, density=element_density, fixed=fixed, valid=True, dt=steps,
        nodal_mass=nodal_mass, inv_mass=inv_mass,
    )
    try:
        fem.validate(mesh, state)
    except (TypeError, ValueError) as error:
        _refuse(f"fem_tables: the tables fail the FEM step's check: {error}")
    return mesh, state


# --------------------------------------------------------------------------------------------- geometry

def _solid(kind, value):
    """The solid to tetrahedralise for source ``kind`` ('shape' or 'mesh')."""
    if kind == "mesh":
        if isinstance(value, shapes.Mesh):
            return value
        if isinstance(value, (str, os.PathLike)):
            return shapes.Mesh.load(value)
        if isinstance(value, tuple) and len(value) == 2:
            return shapes.Mesh(*value)
        _refuse(f"fem: mesh must be a Mesh, a surface mesh file or (vertices, faces), got {type(value).__name__}")
    if isinstance(value, shapes.Sheet):
        _refuse("fem: a Sheet is a surface, not a solid; use kind 'cloth', or kind 'pbd' with PbdCloth")
    if isinstance(value, shapes.Polyline):
        _refuse("fem: a Polyline is a path, not a solid; use kind 'cable'")
    if not isinstance(value, shapes.SOLIDS):
        _refuse(f"fem: shape must be one of {', '.join(cls.__name__ for cls in shapes.SOLIDS)}, got "
                f"{type(value).__name__}")
    return value


def _spacing(solid, placement, resolution):
    """The tetrahedralisation spacing in the shape's own frame for a world ``resolution`` (None: the default)."""
    scale = np.abs(np.asarray(placement.scale, dtype=np.float64))
    if resolution is None:
        lower, upper = (np.asarray(corner, dtype=np.float64) for corner in solid.bounds())
        world = float(np.min((upper - lower) * scale)) / _DEFAULT_DIVISIONS
    else:
        if isinstance(resolution, bool):
            _refuse(f"fem: resolution must be a positive number of metres, got {resolution!r}")
        try:
            world = float(resolution)
        except (TypeError, ValueError):
            _refuse(f"fem: resolution must be a positive number of metres, got {resolution!r}")
        if not math.isfinite(world) or world <= 0:
            _refuse(f"fem: resolution must be a positive number of metres, got {resolution!r}")
    if not math.isfinite(world) or world <= 0:
        _refuse("fem: the shape has a zero extent, so no default resolution exists; pass resolution=")
    return world / float(scale.max())


def make_geometry(source, material, placement, *, resolution, sampler, seed, options):
    """Tetrahedralise or read one FEM body and place it in the world.

    Parameters
    ----------
    source : tuple
        ``('shape', shape)`` with a solid shape (``Box``, ``Sphere``, ``Ellipsoid``, ``Cylinder``,
        ``Capsule``, ``Mesh``); ``('mesh', mesh)`` with a closed ``Mesh``, a surface mesh file or
        ``(vertices, faces)``; ``('file', path)`` with a tetrahedral file (``.msh``, ``.vtk``, ``.node`` /
        ``.ele``); or ``('tets', (nodes, tets))`` with node positions ``(n, 3)`` and zero-based tetrahedra
        ``(m, 4)`` in the body's own frame. Tetrahedral arrays keep their node numbering: every node must be
        a corner of a tetrahedron (a file's unused nodes are dropped instead).
    material : object
        The body's material (not used for the geometry).
    placement : shapes.Placement
        Where the body sits: ``world = R @ (scale * local) + pos``.
    resolution : float or None
        Voxel (cube) edge in the world, metres. ``None`` gives the smallest world extent of the shape
        divided by 6. The shape is filled with cubes of edge ``resolution / max |scale|`` in its own frame,
        so no world cube edge is longer than ``resolution``. Each cube is split into six tetrahedra, whose
        edges are the cube edge, a face diagonal (``sqrt(2)`` x) and the body diagonal (``sqrt(3)`` x): with
        a uniform scale the tetrahedron edges run from ``resolution`` up to ``sqrt(3) * resolution``. For
        ``'tetgen'`` and ``'tetwild'`` it is the target size of the package. A tetrahedral file and
        tetrahedral arrays are used as they are: ``resolution`` must be ``None``.
    sampler, seed
        Particle sampler settings; FEM bodies take only the default ``sampler='grid'`` (or ``None``), and
        ``seed`` is not used (every method here is deterministic).
    options : Mapping
        ``tetrahedralizer``: ``'voxel'`` (default), ``'tetgen'`` or ``'tetwild'``.

    Returns
    -------
    samplers.TetMesh
        Positively oriented tetrahedra in world coordinates.

    Raises
    ------
    SceneError
        An unknown source, a non-solid shape, a bad resolution, a sampler other than ``'grid'``, an unknown
        tetrahedralizer, an unreadable file, or tetrahedral arrays that are not a valid mesh or have a node
        that no tetrahedron uses.
    DependencyError
        ``tetrahedralizer`` names a package that is not installed.
    """
    try:
        kind, value = source
    except (TypeError, ValueError):
        _refuse(f"fem: source must be ('shape' | 'mesh' | 'file' | 'tets', value), got {source!r}")
    if kind not in SOURCES:
        _refuse(f"fem: unknown source {kind!r}; FEM bodies come from {', '.join(SOURCES)}")
    if not isinstance(placement, shapes.Placement):
        _refuse(f"fem: placement must be a Placement, got {type(placement).__name__}")
    if sampler not in (None, "grid"):
        _refuse(f"fem: sampler={sampler!r} picks how particles are sampled; FEM bodies are filled with "
                "tetrahedra (choose the method with tetrahedralizer=)")
    method = dict(options or {}).get("tetrahedralizer", OPTIONS["tetrahedralizer"])
    if method not in samplers.METHODS:
        _refuse(f"fem: unknown tetrahedralizer {method!r}; use one of {', '.join(map(repr, samplers.METHODS))}")
    if kind == "file":
        if resolution is not None:
            _refuse("fem: a tetrahedral file is used as it is; resolution applies to shapes and surface meshes "
                    "only (remesh the file to change its resolution)")
        nodes, tets = mesh_files.load_tets(value)
        record = samplers.tet_mesh(nodes, tets)
    elif kind == "tets":
        if resolution is not None:
            _refuse("fem: tetrahedral arrays are used as they are; resolution applies to shapes and surface meshes "
                    "only (remesh the arrays to change their resolution)")
        if not isinstance(value, (tuple, list)) or len(value) != 2:
            _refuse(f"fem: a tets source is (nodes (n, 3), tets (m, 4)), got {type(value).__name__}")
        record = samplers.tet_mesh(*value, keep_numbering=True)
    else:
        solid = _solid(kind, value)
        record = samplers.tetrahedralize(solid, _spacing(solid, placement, resolution), method=method)
    return samplers.place(record, placement)


def numerics(bodies, context):
    """MJCF custom numerics FEM bodies need: none (the mesh sizes travel with the Options).

    Parameters
    ----------
    bodies : sequence of DeformableBody
        The FEM bodies of the scene.
    context : BuildContext
        The probe compile of the scene; not used here.

    Returns
    -------
    dict
        Numeric name -> values; empty: the model needs no custom numeric for these bodies.
    """
    return {}


# --------------------------------------------------------------------------------------------- build

def _device_check(body, context):
    material = body.material
    if not isinstance(material, MATERIALS):
        _refuse(f"fem body {body.name!r}: {type(material).__name__} is not a FEM material; use one of "
                f"{', '.join(cls.__name__ for cls in MATERIALS)}")
    check_devices((body,), context, hint=lambda body: (
        ("The history advance (FemPlastic, FemViscoelastic) runs on the host only. "
         if getattr(body.material, "history", False) else "")
        + "Use FemElastic on this device, or build the scene on a device the material runs on."))
    if not isinstance(body.geometry, samplers.TetMesh):
        _refuse(f"fem body {body.name!r}: the geometry must be a TetMesh, got {type(body.geometry).__name__}")


class _Slots:
    """Host replay of the SBUF accounting of ``runtime.conv.Context`` for one environment (G = 1).

    ``Context.temp`` reuses a released slot only for a later tile of the same shape and dtype, and
    ``Context.slot_bytes`` adds up every slot it ever made. So the number of slots of one (rows, width, dtype)
    is the most tiles of that kind live at once, and the bytes are the sum over kinds. ``temp`` and
    ``release`` mirror the kernel's calls (``binary`` and ``select`` make a ``temp`` of their operand's shape).
    """

    def __init__(self):
        self.live, self.peak = {}, {}

    def temp(self, rows, width, kind="f", count=1):
        key = (rows, width, kind)
        live = self.live.get(key, 0) + count
        self.live[key] = live
        self.peak[key] = max(self.peak.get(key, 0), live)
        return key

    def release(self, *tiles):
        for tile in tiles:
            self.live[tile] -= 1

    def transient(self, rows, width, kind="f"):
        self.release(self.temp(rows, width, kind))

    @property
    def bytes(self):
        return 4 * sum(rows * width * count for (rows, width, _), count in self.peak.items())

    def product(self, rows, width):             # vector_math: a result of rows x width, then one term at a time
        result = self.temp(rows, width)
        self.transient(rows, 1)
        return result


def _fem_gradient(t, T):
    """``fem_viscous_force._gradient``: corner coordinates, edges, their transpose, times the shape gradients."""
    vertices = t.temp(T, 12)
    edges = t.temp(T, 9)
    t.release(vertices)
    moved = t.temp(T, 9)                                # emit_mat_t
    t.release(edges)
    result = t.product(T, 9)
    t.release(moved)
    return result


def _fem_rate(t, T, tangent):
    """``fem_viscous_force._rate``, which releases ``tangent`` after its last read."""
    transpose = t.temp(T, 9)
    product = t.product(T, 9)
    t.release(transpose, tangent)
    rate = t.temp(T, 9)
    t.release(product)
    return rate


def _fem_viscous_stress(t, T):
    """``fem_viscous_force._stress``: the viscous second Piola stress ``(T, 9)``."""
    small = [t.temp(T, 1) for _ in range(4)]            # trace, spherical, volume, twice
    stress = t.temp(T, 9)
    t.release(t.temp(T, 1), t.temp(T, 1), *small)       # pressure and mean, one component kind at a time
    return stress


def _fem_elastic_chain(t, T, gradient, material):
    """``fem_green_strain``, ``fem_stvk_stress`` and ``fem_piola_transform``, each output copied out and released
    by the emitter that reads it last; ``gradient`` and ``material`` are released after their last read."""
    columns = [t.temp(T, 3) for _ in range(3)]
    diagonal = t.temp(T, 1)
    strain = t.temp(T, 9)
    t.release(t.product(T, 1), *columns, diagonal)      # metric, one pair of columns at a time
    second = t.temp(T, 9)
    t.release(strain)
    small = t.temp(T, 1), t.temp(T, 1), t.temp(T, 1)    # pressure, twice_mu, trace
    t.release(*small, material)
    masked = t.temp(T, 9)
    t.release(gradient)
    other = t.temp(T, 9)
    t.release(second)
    first = t.product(T, 9)
    t.release(masked, other)
    return first


def _fem_element_force(t, T, first):
    """``fem_element_force.emit``: masked stress, then the four corner forces ``(T, 12)``; ``first`` is released."""
    stress = t.temp(T, 9)
    t.release(first)
    forces = t.temp(T, 12)
    t.release(t.product(T, 3), stress)                  # one corner column at a time
    return forces


def _fem_mass_load(t, T, N, vertices, density, acceleration):
    """``fem_mass_load.emit(diagnostics=False)``, releasing the three borrowed inputs after their last read."""
    first, second, third = t.temp(T, 3), t.temp(T, 3), t.temp(T, 3)
    normal = t.product(T, 3)                            # emit_cross
    t.release(second, third)
    signed = t.product(T, 1)                            # emit_dot3
    t.release(first, normal)
    volume = t.temp(T, 1)
    t.release(signed, vertices)
    zero, positive = t.temp(T, 1), t.temp(T, 1)
    active = t.temp(T, 1)
    t.release(positive)
    mass = t.temp(T, 1)
    t.release(density)
    quarter = t.temp(T, 1)
    local = [t.temp(T, 3) for _ in range(4)]            # gather_static of the acceleration per corner
    t.release(acceleration)
    t.transient(T, 1)                                   # inactive
    t.release(active, zero)
    t.transient(T, 3)                                   # total
    load = t.temp(4 * T, 3)
    nodal_mass, nodal_load = t.temp(N, 1), t.temp(N, 3)
    t.release(*local, quarter)
    zero, movable = t.temp(N, 1), t.temp(N, 1)
    safe, magnitude, mask = t.temp(N, 1), t.temp(N, 1), t.temp(N, 1)    # emit_recip_or with one Newton step
    t.transient(N, 1)
    t.release(magnitude)
    seed, value = t.temp(N, 1), t.temp(N, 1)
    t.transient(N, 1)
    t.release(seed)
    result = t.temp(N, 1)
    t.release(value, mask, safe)
    inverse = t.temp(N, 1)
    t.release(result, zero, movable)
    return volume, mass, nodal_mass, inverse, load, nodal_load


def _step_bytes(ntet, nnode, device="sim"):
    """SBUF bytes of one environment of the elastic FEM step on the simulator or trainium, as the build counts them.

    Replays, in order, every tile of the kernels each device builds, with the slot reuse of
    ``runtime.conv.Context`` (:class:`_Slots`), so the result equals ``Context.slot_bytes`` (the kernel's
    ``sbuf_estimate``): the sum of every distinct slot, all of which the kernel declares in SBUF at launch.
    The kernels copy each output out as soon as it is final and release every tile after its last read.

    - ``"sim"``: the one fused kernel ``fem_step_entry._build``: inputs (position, velocity, valid, fixed,
      dt, density, acceleration), the constant tables (shape gradients and volume ``(T, 13)``, corner
      coordinates ``(4 T, 3)``, material ``(T, 4)``), then ``fem_step_entry.emit``: ``fem_mass_load`` first,
      the viscous stress, ``fem_green_strain``, ``fem_stvk_stress``, ``fem_piola_transform``,
      ``fem_element_force``, the viscous corner forces, ``_clear_inactive``, ``fem_nodal_step`` and the
      reaction. 492 bytes per tetrahedron and 128 per node.
    - ``"trn"``: ``fem_resident``'s four stage kernels (``deform`` 164 T + 24 N, ``material`` 372 T,
      ``reduce`` 280 T + 72 N, ``advance`` 80 N bytes), each with its ports and constant tables; one runs at
      a time, so this is the largest of the four.

    A tile of one shape and dtype counts once for the most of them live at the same time, so the bytes drop
    a little where two shapes meet (``ntet == nnode`` and the like).

    Parameters
    ----------
    ntet, nnode : int
        Tetrahedra and nodes of one environment.
    device : {'sim', 'trn'}

    Returns
    -------
    int
        Bytes per environment.
    """
    T, N = int(ntet), int(nnode)
    if device == "trn":
        return max(_resident_stage_bytes(T, N))
    t = _Slots()
    position, velocity = t.temp(N, 3), t.temp(N, 3)
    valid, fixed, dt = t.temp(T, 1, "i"), t.temp(N, 1, "i"), t.temp(N, 1)
    density, acceleration = t.temp(T, 1), t.temp(N, 3)
    geometry, vertices, material = t.temp(T, 13), t.temp(4 * T, 3), t.temp(T, 4)
    volume, mass, nodal_mass, inverse, load, nodal_load = _fem_mass_load(t, T, N, vertices, density, acceleration)
    t.release(volume, mass, load, nodal_mass)
    gradient = _fem_gradient(t, T)
    rate = _fem_rate(t, T, _fem_gradient(t, T))
    stress = _fem_viscous_stress(t, T)
    t.release(rate)
    viscous_first = t.product(T, 9)
    t.release(stress)
    elastic = _fem_element_force(t, T, _fem_elastic_chain(t, T, gradient, material))
    viscous = t.temp(T, 12)
    t.release(t.product(T, 3), t.temp(T, 3), viscous_first, geometry)    # column and force, one corner at a time
    combined = t.temp(T, 12)
    t.release(t.temp(T, 1), t.temp(T, 1), elastic, viscous)            # _clear_inactive: inactive and zero
    # fem_nodal_step.emit
    internal = t.temp(N, 3)
    t.transient(T, 12)                                  # local
    total, moved, speed = t.temp(N, 3), t.temp(N, 3), t.temp(N, 3)
    t.release(t.temp(N, 1), t.temp(N, 1, "i"), combined, valid, position, velocity, dt)    # magnitude, hold
    t.release(inverse, nodal_load, internal, moved, speed)
    opposite = t.temp(N, 3)
    t.release(t.temp(N, 3), opposite, fixed, total)     # the reaction
    return t.bytes


def _resident_stage_bytes(T, N):
    """Bytes of the four ``fem_resident`` stage kernels: ``deform``, ``material``, ``reduce``, ``advance``."""
    deform = _Slots()
    position, velocity = deform.temp(N, 3), deform.temp(N, 3)
    valid, inverse = deform.temp(T, 1, "i"), deform.temp(T, 9)
    deform.release(_fem_gradient(deform, T), position)
    deform.release(_fem_gradient(deform, T), velocity, valid, inverse)

    material = _Slots()
    gradient, tangent = material.temp(T, 9), material.temp(T, 9)
    valid, geometry, coefficients = material.temp(T, 1, "i"), material.temp(T, 13), material.temp(T, 4)
    rate = _fem_rate(material, T, tangent)
    stress = _fem_viscous_stress(material, T)
    material.release(rate)
    viscous_first = material.product(T, 9)
    material.release(stress)
    elastic = _fem_element_force(material, T, _fem_elastic_chain(material, T, gradient, coefficients))
    viscous = _fem_element_force(material, T, viscous_first)
    material.release(geometry, material.temp(T, 1), material.temp(T, 1), valid, elastic, viscous)

    reduce = _Slots()
    reduce.temp(T, 12, count=2)                         # elastic_force, viscous_force
    density, acceleration = reduce.temp(T, 1), reduce.temp(N, 3)
    reduce.temp(T, 1, "i")                              # valid
    reduce.temp(N, 1, "i")                              # fixed
    vertices = reduce.temp(4 * T, 3)                    # corner coordinates
    reduce.release(_fem_mass_load(reduce, T, N, vertices, density, acceleration)[0])
    local = reduce.temp(T, 12)
    reduce.temp(N, 3)                                   # internal
    reduce.release(local)
    reduce.temp(N, 3)                                   # total; every output is copied after the last operation

    advance = _Slots()
    advance.temp(N, 3, count=3)                         # position, velocity, total_force
    advance.temp(N, 1)                                  # inv_mass
    advance.temp(N, 1, "i")                             # fixed
    advance.temp(N, 1)                                  # dt
    opposite = advance.temp(N, 3)
    advance.release(advance.temp(N, 3), opposite)       # the reaction, copied out
    advance.release(advance.temp(N, 1))                 # the dt magnitude
    advance.temp(N, 1, "i")                             # hold
    advance.release(advance.temp(N, 3), advance.temp(N, 3))     # moved and speed, copied out
    return deform.bytes, material.bytes, reduce.bytes, advance.bytes


def _most_tets(nnode, device):
    """Most tetrahedra whose step kernels fit one partition on ``device`` with ``nnode`` nodes (0 if none).

    The count scans upwards, because the bytes can drop by a little where two tile shapes meet.
    """
    best, ntet = 0, 1
    while True:
        need = _step_bytes(ntet, nnode, device)
        if need <= _PARTITION_BYTES:
            best = ntet
        elif need > 1.25 * _PARTITION_BYTES:
            return best
        ntet += 1


# --------------------------------------------------------------------------------------------- wide path

def _gather(t):
    """``exchange_ops.kernel.emit_gather``: its iota row, one-hot row and stationary row, released by the op."""
    t.release(t.temp(1, _BLOCK), t.temp(1, _BLOCK), t.temp(1, _BLOCK))


def _scatter(t):
    """``exchange_ops.kernel.emit_scatter``: its iota row and one-hot row, released by the op."""
    t.release(t.temp(1, _BLOCK), t.temp(1, _BLOCK))


def _wide_corners(t, rows, width):
    """``fem_resident._gather_corners`` at P = 128: a new ``(rows, 4 width)`` tile, one gather per corner."""
    corners = t.temp(rows, 4 * width)
    _gather(t)
    return corners


def _wide_nodes(t, nodes, width):
    """``fem_resident._scatter_corners`` at P = 128: a new ``(nodes, width)`` tile, one scatter of four terms."""
    total = t.temp(nodes, width)
    _scatter(t)
    return total


def _wide_gradient(t, rows):
    """``fem_resident._wide_gradient``: the gathered corners, inactive elements cleared, then the gradient."""
    vertices = _wide_corners(t, rows, 3)
    t.release(t.temp(rows, 1), t.temp(rows, 1))        # inactive and zero
    edges = t.temp(rows, 9)
    t.release(vertices)
    moved = t.temp(rows, 9)                             # emit_mat_t
    t.release(edges)
    result = t.product(rows, 9)
    t.release(moved)
    return result


def _wide_mass_load(t, rows, nodes, vertices, density, acceleration):
    """``fem_resident._wide_mass_load``: the volume from the corner columns, the corner acceleration gathered,
    the quarter masses and the corner loads summed into the nodes; ``vertices``, ``density`` and
    ``acceleration`` are released after their last read. Its element half and its node half are
    :func:`_wide_corner_loads` and :func:`_wide_node_masses`, the streamed ``load`` and ``reduce``."""
    volume, mass, quarter, load = _wide_corner_loads(t, rows, vertices, density, acceleration)
    nodal_mass, nodal_load, inverse = _wide_node_masses(t, nodes, quarter)
    return volume, mass, nodal_mass, inverse, load, nodal_load


def _wide_corner_loads(t, rows, vertices, density, acceleration):
    """``fem_resident._corner_loads``: volume, element mass, quarter mass and the corner loads ``(rows, 12)``."""
    first, second, third = t.temp(rows, 3), t.temp(rows, 3), t.temp(rows, 3)
    normal = t.product(rows, 3)                         # emit_cross
    t.release(second, third)
    signed = t.product(rows, 1)                         # emit_dot3
    t.release(first, normal)
    volume = t.temp(rows, 1)
    t.release(signed, vertices)
    zero, positive = t.temp(rows, 1), t.temp(rows, 1)
    active = t.temp(rows, 1)
    t.release(positive)
    mass = t.temp(rows, 1)
    t.release(density)
    quarter = t.temp(rows, 1)
    load = _wide_corners(t, rows, 3)                    # the acceleration of each corner, then the corner load
    t.release(acceleration)
    t.transient(rows, 1)                                # inactive
    t.release(active, zero)
    t.transient(rows, 3)                                # total
    return volume, mass, quarter, load


def _wide_node_masses(t, nodes, quarter):
    """``fem_resident._node_masses``: the quarter masses and the corner loads summed into the nodes (``quarter``
    released after its sum), then the inverse mass."""
    nodal_mass = _wide_nodes(t, nodes, 1)
    t.release(quarter)
    nodal_load = _wide_nodes(t, nodes, 3)
    zero, movable = t.temp(nodes, 1), t.temp(nodes, 1)
    safe, magnitude, mask = t.temp(nodes, 1), t.temp(nodes, 1), t.temp(nodes, 1)    # emit_recip_or
    t.transient(nodes, 1)
    t.release(magnitude)
    seed, value = t.temp(nodes, 1), t.temp(nodes, 1)
    t.transient(nodes, 1)
    t.release(seed)
    result = t.temp(nodes, 1)
    t.release(value, mask, safe)
    inverse = t.temp(nodes, 1)
    t.release(result, zero, movable)
    return nodal_mass, nodal_load, inverse


def _material_slots(T):
    """The ``material`` stage kernel on ``T`` element rows (``fem_resident._material``), ports and tables included:
    the same on one partition, on the wide path and per group of the streamed path."""
    material = _Slots()
    gradient, tangent = material.temp(T, 9), material.temp(T, 9)
    valid, geometry, coefficients = material.temp(T, 1, "i"), material.temp(T, 13), material.temp(T, 4)
    rate = _fem_rate(material, T, tangent)
    stress = _fem_viscous_stress(material, T)
    material.release(rate)
    viscous_first = material.product(T, 9)
    material.release(stress)
    elastic = _fem_element_force(material, T, _fem_elastic_chain(material, T, gradient, coefficients))
    viscous = _fem_element_force(material, T, viscous_first)
    material.release(geometry, material.temp(T, 1), material.temp(T, 1), valid, elastic, viscous)
    return material


def _advance_slots(N):
    """The ``advance`` stage kernel on ``N`` node rows (``fem_resident._advance``), ports included."""
    advance = _Slots()
    advance.temp(N, 3, count=3)                         # position, velocity, total_force
    advance.temp(N, 1)                                  # inv_mass
    advance.temp(N, 1, "i")                             # fixed
    advance.temp(N, 1)                                  # dt
    opposite = advance.temp(N, 3)
    advance.release(advance.temp(N, 3), opposite)       # the reaction, copied out
    advance.release(advance.temp(N, 1))                 # the dt magnitude
    advance.temp(N, 1, "i")                             # hold
    advance.release(advance.temp(N, 3), advance.temp(N, 3))     # moved and speed, copied out
    return advance


def _wide_stage_bytes(ntet, nnode):
    """SBUF bytes per partition the four wide ``fem_resident`` stage kernels declare (``deform``, ``material``,
    ``reduce``, ``advance``), one environment over ``_WIDE_PARTITIONS`` partitions.

    The wide stages spread one environment's ``ntet`` tetrahedra and ``nnode`` nodes over the 128 partitions
    of a launch (element ``k`` in partition ``k % 128``, row ``k // 128``), so every per-element tile has
    ``t = ceil(ntet / 128)`` rows and every per-node tile ``n = ceil(nnode / 128)``. Each stage declares every
    slot of its ``Context`` (``slot_bytes``) and, when it gathers, the transpose identity of
    ``runtime.exchange_ops`` (``_IDENTITY_BYTES``): that is the kernel's ``sbuf_peak`` (its ``sbuf_estimate``
    is ``slot_bytes`` alone), and the stage refuses to build when it passes one partition. The replay follows
    ``fem_resident._build_wide`` tile by tile:

    - ``deform``: ports position, velocity, valid; constants the corner table ``(t, 4)`` and the shape
      gradients; the corner positions and velocities gathered on the matrix engine.
    - ``material``: today's emitters on ``t`` rows (the ``material`` stage of :func:`_resident_stage_bytes`).
    - ``reduce``: ports the element forces, density, acceleration, valid and fixed; constants the corner table
      and the corner coordinates ``(t, 12)``; the corner acceleration gathered, the quarter masses, the corner
      loads and the corner forces summed into the nodes; ``element_load`` is ``(t, 12)``.
    - ``advance``: today's emitters on ``n`` rows.

    With 12 element rows and 4 node rows (the 0.025 m beam) the bytes are a few kilobytes; ``material``, 372
    bytes per element row, is the largest stage from a few hundred rows on.
    """
    T, N = -(-int(ntet) // _WIDE_PARTITIONS), -(-int(nnode) // _WIDE_PARTITIONS)
    deform = _Slots()
    position, velocity = deform.temp(N, 3), deform.temp(N, 3)
    valid, corners, inverse = deform.temp(T, 1, "i"), deform.temp(T, 4), deform.temp(T, 9)
    deform.release(position, _wide_gradient(deform, T))
    deform.release(_wide_gradient(deform, T), velocity, valid, corners, inverse)

    material = _material_slots(T)

    reduce = _Slots()
    reduce.temp(T, 12, count=2)                         # elastic_force, viscous_force
    density, acceleration = reduce.temp(T, 1), reduce.temp(N, 3)
    reduce.temp(T, 1, "i")                              # valid
    reduce.temp(N, 1, "i")                              # fixed
    reduce.temp(T, 4)                                   # corner table
    vertices = reduce.temp(T, 12)                       # corner coordinates
    reduce.release(_wide_mass_load(reduce, T, N, vertices, density, acceleration)[0])
    local = reduce.temp(T, 12)
    _wide_nodes(reduce, N, 3)                           # internal
    reduce.release(local)
    reduce.temp(N, 3)                                   # total; every output is copied after the last operation

    advance = _advance_slots(N)
    return tuple(stage.bytes + extra for stage, extra in zip((deform, material, reduce, advance), _WIDE_IDENTITY,
                                                             strict=True))


def _wide_step_bytes(ntet, nnode):
    """SBUF bytes per partition of the elastic FEM step on the wide path: the largest wide stage kernel
    (:func:`_wide_stage_bytes`). The simulator and trainium run the same wide stages, so this holds on both."""
    return max(_wide_stage_bytes(ntet, nnode))


def _most_wide_tets(nnode):
    """Most tetrahedra whose wide stage kernels fit one partition with ``nnode`` nodes (0 if none).

    The bytes change only when ``ceil(ntet / 128)`` does, so the scan goes by rows of 128 tetrahedra.
    """
    best, rows = 0, 1
    while True:
        need = _wide_step_bytes(rows * _WIDE_PARTITIONS, nnode)
        if need <= _PARTITION_BYTES:
            best = rows * _WIDE_PARTITIONS
        elif need > 1.25 * _PARTITION_BYTES:
            return best
        rows += 1


# ----------------------------------------------------------------------------------------- streamed path

def _stream_stage_bytes(elements, node_window, rows, nodes, element_window, node_group_rows=None, buffers=1):
    """SBUF bytes per partition the five streamed ``fem_resident`` stage kernels declare (``stream_deform``,
    ``stream_material``, ``stream_load``, ``stream_reduce``, ``stream_advance``).

    Each stage holds the tiles of one group (``buffers`` sets of them) and declares every slot of its
    ``Context`` times ``buffers``, plus the transpose identity in the two stages that gather: that is the kernel's
    ``sbuf_peak``, and the stage refuses to build above one partition. None of it grows with the mesh, only with
    the groups and windows ``fem_stream_layout`` plans:

    - ``stream_deform``: a group of ``elements`` element rows (valid, corner table, shape gradients) and its
      window of ``node_window`` node rows (position, velocity), a counter, ``fem_resident._wide_deform``.
    - ``stream_material``: ``fem_resident._material`` on ``rows`` element rows.
    - ``stream_load``: density, valid, corner table and corner coordinates of ``elements`` rows, the acceleration
      window, a counter, ``fem_resident._corner_loads``.
    - ``stream_reduce``: a group of ``nodes`` node rows (fixed) and its window of ``element_window`` element rows
      (element mass, element load, elastic and viscous forces, corner table), a counter, the node sums.
    - ``stream_advance``: ``fem_resident._advance`` on ``node_group_rows`` node rows (default ``rows``).
    """
    B, W = int(elements), int(node_window)
    deform = _Slots()
    position, velocity = deform.temp(W, 3), deform.temp(W, 3)
    valid, corners, inverse = deform.temp(B, 1, "i"), deform.temp(B, 4), deform.temp(B, 9)
    deform.temp(1, 1)                                   # counter
    deform.release(position, _wide_gradient(deform, B))
    deform.release(_wide_gradient(deform, B), velocity, valid, corners, inverse)

    material = _material_slots(int(rows))

    load = _Slots()
    density, acceleration, valid = load.temp(B, 1), load.temp(W, 3), load.temp(B, 1, "i")
    corners, vertices = load.temp(B, 4), load.temp(B, 12)
    load.temp(1, 1)                                     # counter
    volume, mass, quarter, local = _wide_corner_loads(load, B, vertices, density, acceleration)
    load.release(volume, quarter, valid, corners, mass, local)

    B, W = int(nodes), int(element_window)
    reduce = _Slots()
    mass, element_load = reduce.temp(W, 1), reduce.temp(W, 12)
    elastic, viscous = reduce.temp(W, 12), reduce.temp(W, 12)
    fixed, corners = reduce.temp(B, 1, "i"), reduce.temp(W, 4)
    reduce.temp(1, 1)                                   # counter
    _wide_node_masses(reduce, B, mass)                  # the quarter mass in place, then the node sums
    reduce.release(element_load, viscous)               # the force sum, in place in elastic
    _wide_nodes(reduce, B, 3)                           # internal
    reduce.release(elastic, corners, fixed)
    reduce.temp(B, 3)                                   # total

    advance = _advance_slots(int(rows if node_group_rows is None else node_group_rows))
    return tuple(buffers * stage.bytes + extra
                 for stage, extra in zip((deform, material, load, reduce, advance), _STREAM_IDENTITY, strict=True))


def _stream_plan_bytes(stream, buffers=None):
    """:func:`_stream_stage_bytes` of a ``fem_stream_layout.FemStreamPlan`` (its own buffers by default)."""
    return _stream_stage_bytes(stream.elements.block, stream.elements.window, stream.material.block,
                               stream.nodes.block, stream.nodes.window, stream.advance.block,
                               stream.blocks.buffers if buffers is None else buffers)


def _stream_choice(tets, nnode):
    """``(blocks, plan, stage bytes)`` of the streamed stages of the mesh ``tets`` over ``nnode`` nodes.

    The blocks are the first of ``_STREAM_TRIES`` whose five stage kernels fit one partition
    (:func:`_stream_stage_bytes`), each tried with the window slacks of ``_STREAM_SLACKS`` (the default, then the
    narrowest windows) and, for each, two buffers before one. ``blocks`` is None when none fits, and the plan and
    bytes are then the last try's (the smallest groups, the narrowest windows, one buffer), which the refusal
    quotes. The groups and windows come from ``fem_stream_layout.mesh_plan`` on the mesh in its own order, so the
    windows follow how far apart the mesh numbers neighbours: the voxel mesher numbers them close. ``mesh_plan``
    keeps the plans, so ``step_fem`` and the kernel build reuse them.
    """
    from neuron_sim.fem.core import fem_stream_layout

    choice = None
    for elements, nodes, rows in _STREAM_TRIES:
        for slack in _STREAM_SLACKS:
            stream = fem_stream_layout.mesh_plan(tets, nnode, fem_stream_layout.Blocks(elements, nodes, rows, 1, slack))
            for buffers in (2, 1):
                stages = _stream_plan_bytes(stream, buffers)
                blocks = stream.blocks._replace(buffers=buffers)
                if max(stages) <= _PARTITION_BYTES:
                    return blocks, stream._replace(blocks=blocks), stages
                choice = None, stream, stages
    return choice


def _stream_hbm_bytes(ntet, nnode):
    """``(per environment, tables)``: bytes of device memory (HBM) the streamed path holds for one environment of
    ``ntet`` tetrahedra and ``nnode`` nodes, and once for the mesh tables the stage kernels embed.

    Per environment: every FEM field stored wide and the values the stages hand on (``_STREAM_ELEMENT_WORDS`` and
    ``_STREAM_NODE_WORDS`` per slot: the 128 partitions of a launch times the rows of 128 elements or nodes), and
    ``env_id`` (one row of 128). The fields of the rest of the scene are not counted.
    """
    rows, node_rows = -(-int(ntet) // _BLOCK), -(-int(nnode) // _BLOCK)
    per_env = 4 * _BLOCK * (rows * _STREAM_ELEMENT_WORDS + node_rows * _STREAM_NODE_WORDS + 1)
    return per_env, 4 * _BLOCK * rows * _STREAM_TABLE_WORDS


def _stream_envs(ntet, nnode):
    """Most environments whose streamed fields fit the HBM of one NeuronCore (``_HBM_BYTES``), 0 if none."""
    per_env, tables = _stream_hbm_bytes(ntet, nnode)
    return max(0, (_HBM_BYTES - tables) // per_env)


def _stream_sbuf_text(stream, stages):
    """Why the streamed stages of ``stream`` (the last try of :func:`_stream_choice`) do not fit one partition."""
    largest = int(np.argmax(stages))
    return (f"the streamed path keeps the mesh in device memory and passes it through SBUF a few rows at a time, "
            f"and in the mesh's own order a group of {stream.elements.block:,} rows of tetrahedra meets "
            f"{stream.elements.window:,} rows of nodes and a group of {stream.nodes.block:,} rows of nodes meets "
            f"{stream.nodes.window:,} rows of tetrahedra, so its largest stage ({_STREAM_STAGES[largest]}) needs "
            f"{stages[largest]:,} bytes in each partition, more than {_PARTITION_BYTES:,}. Number the nodes and "
            "tetrahedra so that neighbours get close numbers (the voxel mesher does)")


def _stream_hbm_text(ntet, nnode, nenv):
    """Why ``nenv`` environments do not fit HBM on the streamed path, or None when they do."""
    per_env, tables = _stream_hbm_bytes(ntet, nnode)
    need = int(nenv) * per_env + tables
    if need <= _HBM_BYTES:
        return None
    most = _stream_envs(ntet, nnode)
    fit = f"at most {most:,} environments fit" if most else "not even one environment fits"
    return (f"the streamed path keeps {int(nenv):,} environments in device memory: {need:,} bytes ({per_env:,} per "
            f"environment and {tables:,} of mesh tables), more than the {_HBM_BYTES:,} bytes of HBM of one "
            f"NeuronCore (est.); {fit}")


def _sizes(need, grow_tet, grow_node, what="tetrahedron", node_what="node"):
    """``about X bytes per <what> and Y per <node_what>`` from the bytes one more element (or row of elements)
    and one more node (or row of nodes) add."""
    return f"about {grow_tet - need:,} bytes per {what}" + (f" and {grow_node - need:,} per {node_what}"
                                                            if grow_node - need else "")


def _path(ntet, nnode, device):
    """The path of the elastic FEM step of a mesh on ``device``: ``"one"``, ``"wide"`` or ``"stream"``.

    ``"one"`` on cpu and for a mesh whose step fits one SBUF partition on the simulator or trainium
    (:func:`_step_bytes`): today's kernels. ``"wide"`` for a larger mesh whose wide stage kernels fit
    (:func:`_wide_step_bytes`). ``"stream"`` beyond that: the streamed stages, whose SBUF does not grow with the
    mesh; :func:`_stream_choice` says whether the mesh's order lets them fit, and :func:`_stream_hbm_text`
    whether its environments fit the device memory.
    """
    if device not in _KERNEL_DEVICES or _step_bytes(ntet, nnode, device) <= _PARTITION_BYTES:
        return "one"
    return "wide" if _wide_step_bytes(ntet, nnode) <= _PARTITION_BYTES else "stream"


def _path_partitions(ntet, nnode, device):
    """Partitions per environment of the elastic FEM step of a mesh on ``device``: 1 or ``_WIDE_PARTITIONS``.

    1 for the path ``"one"`` of :func:`_path`; ``_WIDE_PARTITIONS`` (128) for ``"wide"`` and ``"stream"``, which
    store the fields the same way (``step_fem`` records the stream blocks of ``"stream"``). :func:`build` passes
    128 to ``ns.fem.Options``; ``ns.fem.Options`` made by hand keep 1 unless they give ``partitions``.
    ``step_fem.enable`` applies this same rule (``step_fem._partitions`` calls it).
    """
    return 1 if _path(ntet, nnode, device) == "one" else _WIDE_PARTITIONS


def _history_table_bytes(ntet, nnode):
    """SBUF bytes per partition of the tables the simulator's history kernel loads before its first operation:
    ``_HISTORY_TET_WORDS`` words per tetrahedron and ``_HISTORY_NODE_WORDS`` per node (204 and 48 bytes).

    They are all live at once, so the kernel declares at least this many bytes and needs at least this many live:
    a mesh above one partition cannot build. A mesh below it may still fail when the kernel is built, since the
    kernel's temporaries come on top (not replayed).
    """
    return 4 * (_HISTORY_TET_WORDS * ntet + _HISTORY_NODE_WORDS * nnode)


def _check_history(bodies, context):
    """Refuse history bodies on the simulator whose history kernel cannot fit one SBUF partition.

    The history advance has no wide path: on the simulator it is one kernel with one environment per partition
    (``fem_step_entry.emit_history``), so a mesh whose tables alone pass one partition (:func:`_history_table_bytes`)
    is refused with the sizes. cpu runs the NumPy history advance and is not limited; trainium refuses history
    materials before this check. Returns 1, the partitions per environment of the history step.
    """
    ntet = sum(len(body.geometry.tets) for body in bodies)
    nnode = sum(body.count for body in bodies)
    need = _history_table_bytes(ntet, nnode)
    if context.device != "sim" or need <= _PARTITION_BYTES:
        return 1
    most = max(0, (_PARTITION_BYTES // 4 - _HISTORY_NODE_WORDS * nnode) // _HISTORY_TET_WORDS)
    fit = f"at most {most:,} tetrahedra" if most else "no mesh"
    _refuse(f"fem bodies {[body.name for body in bodies]}: the history advance (FemPlastic, FemViscoelastic) runs on "
            "device 'simulator' as one kernel with one environment per SBUF partition and has no wide path. The "
            f"tables it loads for {ntet:,} tetrahedra and {nnode:,} nodes alone need {need:,} bytes "
            f"({4 * _HISTORY_TET_WORDS} per tetrahedron and {4 * _HISTORY_NODE_WORDS} per node), more than the "
            f"{_PARTITION_BYTES:,} bytes of one partition; with {nnode:,} nodes {fit} could fit, before the kernel's "
            "temporaries. Use FemElastic (whose larger meshes take the wide path), a coarser resolution or a "
            "smaller body, or build on 'cpu', which has no such limit")


_TRAINIUM_ATTACH = ("Nodes attached to a rigid body (attach=) are advanced by the fem-rigid link, whose trainium "
                    "program keeps the mesh in one partition: it reads the rigid bodies, stored one partition per "
                    "environment, together with the wide FEM fields, and the runtime cannot yet mix the two layouts "
                    "in one program, so the wide path is not available on trainium. Use a coarser resolution or a "
                    "smaller body, leave out attach=, or build on 'simulator' or 'cpu'")


def _check_memory(bodies, context, attached=False):
    """The partitions per environment of the elastic FEM step on the scene's device: 1 or ``_WIDE_PARTITIONS``.

    On the simulator and trainium the elastic FEM step keeps an environment's per-tetrahedron and per-node
    tables and the kernel's temporaries in SBUF. A mesh whose step fits one partition of 212,984 bytes
    (:func:`_step_bytes`, the bytes the kernel declares in SBUF on that device, its ``sbuf_estimate``) keeps
    today's kernels: the result is 1. A larger mesh takes the wide path, one environment over the 128
    partitions of a launch, when its wide stage kernels fit (:func:`_wide_step_bytes`): the result is 128.
    With ``attached`` (nodes attached to a rigid body) the wide path is the fem-rigid link at 128 partitions on
    the simulator, when its node update fits too (:func:`_check_wide_commit`); on trainium the link's resident
    program keeps one partition, so such a mesh is refused there.
    A larger mesh without ``attached`` takes the streamed path, also 128, when the streamed stage kernels fit
    one partition in the mesh's order (:func:`_stream_choice`) and ``context.nenv`` environments fit the HBM of
    one NeuronCore (:func:`_stream_hbm_text`). A mesh beyond every path is refused with the sizes and the bytes
    they need.

    The kernel build itself refuses only on its live bytes, which are lower, and the trn2 compile checks its
    own allocation, so this check is the stricter one. History materials are checked by :func:`_check_history`
    and are not passed here; cpu is never limited and always gets 1.
    """
    ntet = sum(len(body.geometry.tets) for body in bodies)
    nnode = sum(body.count for body in bodies)
    path = _path(ntet, nnode, context.device)
    if path == "one":
        return 1
    if path == "wide" and not (attached and context.device == "trn"):
        if attached:
            _check_wide_commit(bodies, ntet, nnode)
        return _WIDE_PARTITIONS
    need = _step_bytes(ntet, nnode, context.device)
    wide = _wide_step_bytes(ntet, nnode)
    from neuron_sim.runtime.device_names import LONG_NAMES

    device = LONG_NAMES.get(context.device, context.device)
    names = [body.name for body in bodies]
    sizes = _sizes(need, _step_bytes(ntet + 1, nnode, context.device), _step_bytes(ntet, nnode + 1, context.device))
    most = _most_tets(nnode, context.device)
    fit = f"at most {most:,} tetrahedra fit" if most else "no mesh fits"
    single = (f"one environment needs {need:,} bytes on device {device!r}, more than the {_PARTITION_BYTES:,} "
              f"bytes of one SBUF partition: {ntet:,} tetrahedra and {nnode:,} nodes ({sizes}, temporaries "
              f"included). With {nnode:,} nodes {fit} in one partition")
    if attached and context.device == "trn":
        _refuse(f"fem bodies {names}: {single}. {_TRAINIUM_ATTACH}")
    if attached:
        beyond = ("nodes attached to a rigid body (attach=) are advanced by the fem-rigid link, which has the wide "
                  "path but not the streamed one")
        blocks = None
    else:
        tets, start = [], 0
        for body in bodies:
            tets.append(np.asarray(body.geometry.tets, dtype=np.int64) + start)
            start += body.count
        blocks, stream, stages = _stream_choice(np.concatenate(tets), nnode)
        beyond = (_stream_sbuf_text(stream, stages) if blocks is None
                  else _stream_hbm_text(ntet, nnode, getattr(context, "nenv", 1)))
        if beyond is None:
            return _WIDE_PARTITIONS
    P = _WIDE_PARTITIONS
    rows, node_rows = -(-ntet // P), -(-nnode // P)
    grow = _sizes(wide, _wide_step_bytes(ntet + P, nnode), _wide_step_bytes(ntet, nnode + P),
                  what=f"{P} tetrahedra", node_what=f"{P} nodes")
    most = _most_wide_tets(nnode)
    wide_fit = f"at most {most:,} tetrahedra fit" if most else "no mesh fits"
    _refuse(f"fem bodies {names}: {single}. The wide path spreads one environment over the {P} partitions of "
            f"a launch ({rows:,} rows of tetrahedra and {node_rows:,} rows of nodes in each partition) and needs "
            f"{wide:,} bytes in each, also more than {_PARTITION_BYTES:,} ({grow}). With {nnode:,} nodes "
            f"{wide_fit} on the wide path. Beyond it, {beyond}. Use a coarser resolution or a smaller body, "
            + ("fewer environments, " if blocks is not None else "") + "or build on 'cpu', which has no such limit")


def _stability(bodies, dt):
    """Warn about bodies whose shortest edge is crossed by sound in less than one step (explicit limit)."""
    for body in bodies:
        material, mesh = body.material, body.geometry
        lam, mu = lame(material.youngs_modulus, material.poisson_ratio)
        speed = math.sqrt((lam + 2.0 * mu) / material.density)
        edges = np.asarray(mesh.edges)
        if not len(edges) or speed <= 0:
            continue
        shortest = float(np.min(np.linalg.norm(mesh.points[edges[:, 1]] - mesh.points[edges[:, 0]], axis=1)))
        limit = shortest / speed
        if dt > limit:
            warnings.warn(
                f"fem body {body.name!r}: the step {dt:g} s is longer than the time sound takes to cross its "
                f"shortest edge ({shortest:g} m at {speed:g} m/s, {limit:g} s); the explicit step is likely to "
                "be unstable. Use a smaller timestep, a coarser resolution or a softer material; "
                "sim.query('fem_stable_step') gives the stable step of the built mesh.", stacklevel=3)


def _target(body, name, rigid, parents):
    """The ``RigidBody`` an attachment of ``body`` names: an entity with one root body, or a model body."""
    by_name = {record.name: record for record in rigid.bodies if record.name}
    what = f"fem body {body.name!r}: attach to {name!r}"
    if name in rigid.entities:
        members = set(rigid.entities[name])
        roots = sorted(member for member in members if int(parents[member]) not in members)
        if len(roots) != 1:
            names = [rigid.bodies[root].name or f"body {root}" for root in roots]
            _refuse(f"{what}: the entity has {len(roots)} root bodies {names}; attach to one of them by body name")
        record = rigid.bodies[roots[0]]
    elif name in by_name:
        record = by_name[name]
    else:
        _refuse(f"{what}: unknown entity or body name; entities: {sorted(rigid.entities)}; bodies: "
                f"{sorted(by_name)}")
    if record.body == 0 or (record.static and not record.mocap):
        _refuse(f"{what}: body {record.name or record.body!r} is fixed to the world; use pin= for points that "
                "do not move")
    if not record.name:
        _refuse(f"{what}: body {record.body} has no name, and the fem-rigid link finds bodies by name; name it "
                "in the model")
    if not record.mocap_driven and not record.mass > 0:
        _refuse(f"{what}: body {record.name!r} has no mass of its own; attach to a body with mass")
    return record


def _com(record):
    """World centre of mass of a rigid body at the initial pose."""
    rotation = shapes.Placement(quat=tuple(float(value) for value in record.xquat)).rotation()
    return np.asarray(record.xpos, dtype=np.float64) + rotation @ np.asarray(record.ipos, dtype=np.float64)


def _attachments(bodies, starts, context, mesh):
    """The scene of attachments for scene_fem_rigid_links and the stiffness and damping of every link.

    One link per attached node, in body order, then attachment order, then node order. A link of node ``i``
    and body ``b`` gets ``k = 0.25 mu / dt^2`` and ``c = mu / dt`` with ``mu = 1 / (1 / m_i + w_b)``: ``m_i``
    the lumped node mass, ``w_b = n_b (1 / M_b + |r|^2 / I_min)`` the body's share (``n_b`` links on the body,
    ``r`` the arm from its centre of mass, ``I_min`` its smallest principal inertia; 0 for a mocap body or a
    body fixed to one with no joint between them).
    That is a critically damped spring at a quarter of the explicit step limit of the node-body pair.
    """
    rigid = context.rigid
    if rigid.nv == 0:
        names = [body.name for body in bodies if body.attach]
        _refuse(f"fem bodies {names}: attach= ties nodes to a rigid body that moves, and the scene has no "
                "degree of freedom; use pin= to fix the nodes")
    dt = float(context.timestep)
    if not math.isfinite(dt) or dt <= 0:
        _refuse(f"fem: the model timestep must be positive to attach FEM nodes, got {dt!r}")
    parents = np.asarray(context.mjmodel.body_parentid)
    first = np.full(mesh.nnode, mesh.ntet, dtype=np.int64)
    np.minimum.at(first, mesh.tets.reshape(-1), np.repeat(np.arange(mesh.ntet, dtype=np.int64), 4))
    rows = []
    for body, start in zip(bodies, starts, strict=True):
        for mask, name in body.attach:
            overlap = np.flatnonzero(mask & body.pin)
            if overlap.size:
                _refuse(f"fem body {body.name!r}: point {int(overlap[0])} is both pinned and attached to {name!r}; "
                        "a pinned point does not move, so leave it out of one of the two selectors")
            record = _target(body, name, rigid, parents)
            rows.extend((start + int(node), record) for node in np.flatnonzero(mask))
    rest = np.asarray(mesh.reference, dtype=np.float64)
    count = {}
    for _, record in rows:
        count[record.body] = count.get(record.body, 0) + 1
    centres = {record.body: _com(record) for _, record in rows}
    density = np.array([float(body.material.density) for body in bodies], dtype=np.float64)
    owner = np.searchsorted(np.asarray(starts), np.arange(mesh.nnode), side="right") - 1
    node_mass = _lumped(rest, mesh.tets, density[owner[mesh.tets[:, 0]]])
    links, stiffness, damping = [], [], []
    for node, record in rows:
        tet = int(first[node])
        weights = (mesh.tets[tet] == node).astype(np.float64)
        links.append({"body": record.name, "asset": _ASSET, "tet": tet, "weights": weights})
        share = 0.0
        if not record.mocap_driven:      # the step holds a mocap body, and a body fixed to one, as fixed
            arm = rest[node] - centres[record.body]
            smallest = float(np.min(record.inertia))
            rotation = float(arm @ arm) / smallest if smallest > 0 else 0.0
            share = count[record.body] * (1.0 / record.mass + rotation)
        reduced = 1.0 / (1.0 / float(node_mass[node]) + share)
        stiffness.append(_LINK_LIMIT * reduced / dt ** 2)
        damping.append(reduced / dt)
    named = {}
    for _, record in rows:
        quat = np.asarray(record.xquat, dtype=np.float64)
        named[record.name] = {"xpos": centres[record.body], "xquat": quat / np.linalg.norm(quat)}
    # The tool keeps its static arrays in float32: give it nodes that are exact in float32 so the node points
    # it computes fall exactly on the nodes of the mesh in either simulation dtype.
    scene = {"bodies": named, "assets": {_ASSET: {"reference": rest.astype(np.float32), "tets": mesh.tets}},
             "links": links}
    return scene, np.array(stiffness), np.array(damping)


def _coupled(bodies, starts, context, mesh, state, history, partitions=1):
    """DeferredOptions of the fem-rigid link: the declaration needs the live Sim's bodies and dtype.

    With ``partitions`` 128 (the wide path, simulator only) the link gets ``partitions=128``, and links too many
    for its wide exchange (which keeps every link in each partition) are refused when a simulator Sim attaches; a
    cpu Sim ignores the partitions and is not checked.
    """
    from neuron_sim.coupling import solver as coupling

    scene, stiffness, damping = _attachments(bodies, starts, context, mesh)
    names = [body.name for body in bodies if body.attach]
    wide = {} if partitions == 1 else {"partitions": partitions}

    def make(sim):
        from neuron_sim.coupling.fem_rigid.fem_rigid_exchange import static as exchange
        from neuron_sim.coupling.wiring import scene_fem_rigid_links

        try:
            declared = scene_fem_rigid_links.run(sim, scene, asset=_ASSET, node_id=mesh.node_id,
                                                 element_id=mesh.element_id)
        except (IndexError, TypeError, ValueError) as error:
            _refuse(f"fem bodies {names}: the fem-rigid link refuses the attachments ({error}); check that every "
                    "attached body is a named body of the model and that the mesh has no inverted or flat "
                    "tetrahedra")
        declaration = declared.declaration
        unbound = np.flatnonzero(np.asarray(declaration.owner) < 0)
        if unbound.size:
            _refuse(f"fem bodies {names}: {unbound.size} attached nodes could not be bound to their tetrahedra "
                    "by the fem-rigid link")
        if wide and sim._device == "sim":                       # cpu ignores the partitions; trainium refuses
            _check_wide_links(names, sim, mesh, declaration)
        controls = exchange.make_data(declaration, state.nenv)
        controls.active[:] = True
        controls.stiffness[:] = stiffness.astype(state.dtype)
        controls.damping[:] = damping.astype(state.dtype)
        return coupling.Options(coupling.Link("fem", "rigid", mesh=mesh, data=state, declaration=declaration,
                                              controls=controls, history=history, **wide))

    return DeferredOptions("coupling", make, links=(coupling.Link("fem", "rigid"),))


def _wide_commit_bytes(ntet, nnode):
    """SBUF bytes per partition the commit kernel of the wide fem-rigid link declares
    (``fem_rigid_step._wide_nodal``, its ``sbuf_peak``), one environment over ``_WIDE_PARTITIONS`` partitions.

    The replay follows the kernel tile by tile: ports element_force ``(t, 12)``, valid ``(t, 1)``, external_force,
    inv_mass, fixed, position, velocity and dt on ``n`` node rows; the corner table ``(t, 4)``; the masked corner
    forces ``(t, 12)``; the corner sums (one scatter, no transpose identity); then the total force and the node
    update. That is ``116 t + 104 n + 1024`` bytes with ``t = ceil(ntet / 128)`` and ``n = ceil(nnode / 128)``.
    """
    T, N = -(-int(ntet) // _WIDE_PARTITIONS), -(-int(nnode) // _WIDE_PARTITIONS)
    commit = _Slots()
    commit.temp(T, 12)                                  # element_force
    commit.temp(T, 1, "i")                              # valid
    commit.temp(N, 3)                                   # external_force
    commit.temp(N, 1)                                   # inv_mass
    commit.temp(N, 1, "i")                              # fixed
    commit.temp(N, 3, count=2)                          # position, velocity
    commit.temp(N, 1)                                   # dt
    commit.temp(T, 4)                                   # corner table
    local = commit.temp(T, 12)                          # the corner forces masked by valid
    _wide_nodes(commit, N, 3)                           # internal
    commit.release(local)
    commit.temp(N, 3, count=3)                          # total, moved, speed
    commit.release(commit.temp(N, 1))                   # the dt magnitude
    commit.temp(N, 1, "i")                              # hold
    return commit.bytes


def _check_wide_commit(bodies, ntet, nnode):
    """Refuse an attached mesh on the wide path whose link commit kernel (:func:`_wide_commit_bytes`) passes one
    SBUF partition. Its bytes pass those of the wide stages only for a mesh with far more node rows than element
    rows, so a mesh that passed :func:`_path` almost always fits."""
    need = _wide_commit_bytes(ntet, nnode)
    if need <= _PARTITION_BYTES:
        return
    _refuse(f"fem bodies {[body.name for body in bodies]}: {ntet:,} tetrahedra and {nnode:,} nodes take the wide "
            "path, and the node update of the fem-rigid link (attach=) on it needs "
            f"{need:,} bytes in each SBUF partition, more than {_PARTITION_BYTES:,}. Use fewer nodes, a coarser "
            "resolution or a smaller body, or build on 'cpu', which has no such limit")


def _check_wide_links(names, sim, mesh, declaration):
    """Refuse links too many for the wide exchange of the fem-rigid link, which keeps every link in each of the
    128 partitions (``fem_rigid_step._wide_link_bytes``, the bytes its kernel declares)."""
    from neuron_sim.coupling.fem_rigid import fem_rigid_step

    need = fem_rigid_step._wide_link_bytes(sim._model, mesh, declaration)
    if need is not None and need <= _PARTITION_BYTES:
        return
    count = f"more than {_PARTITION_BYTES:,}" if need is None else f"{need:,}"
    _refuse(f"fem bodies {names}: {declaration.nlink:,} attached nodes need {count} bytes in each SBUF partition on "
            "the wide path, whose fem-rigid exchange keeps every link in each of the 128 partitions of a launch, more "
            f"than {_PARTITION_BYTES:,}. Attach fewer nodes, use a coarser resolution, or build on 'cpu', which has "
            "no such limit")


def build(bodies, context):
    """One FEM Options (or one fem-rigid link) for every FEM body of a scene, and a view per body.

    Parameters
    ----------
    bodies : sequence of DeformableBody
        The FEM bodies in index order; each geometry is a placed ``TetMesh``.
    context : BuildContext
        The compiled scene: device, environments, dtype, timestep, gravity and rigid bodies.

    Returns
    -------
    Built
        Without attachments: ``ns.fem.Options(mesh, state, history=...)`` and views on
        ``sim.solver('fem')``. With attachments: a ``DeferredOptions`` that builds
        ``ns.coupling.Options(Link('fem', 'rigid', ...))`` when the Sim attaches (``coupled=True``) and views
        on ``sim.solver('coupling')``. The views read and write ``position`` and ``velocity``.

    Notes
    -----
    - The bodies' nodes are concatenated in order into one mesh; equal materials share a table row.
    - Every node starts at rest position with its body's ``velocity``, except pinned nodes, which start at
      rest; the step of every node is the model timestep and the body acceleration is the model gravity.
    - Attachment links (one per attached node, in body, attachment and node order) start active. Link ``i``
      between node mass ``m`` and body ``b`` gets stiffness ``k = 0.25 mu / dt^2`` (N/m) and damping
      ``c = mu / dt`` (N s/m) with ``mu = 1 / (1 / m + n_b (1 / M_b + |r|^2 / I_min))``: ``n_b`` links on
      the body, ``M_b`` its mass, ``r`` the arm from its centre of mass, ``I_min`` its smallest principal
      inertia (the body term is 0 for a mocap body, or a body fixed to one with no joint between them). That
      is a critically damped spring at a quarter of the explicit step limit of the node-body pair. The anchors
      are fixed on the bodies at the scene's initial pose. Change the links with
      ``sim.solver('coupling').write(stiffness=..., damping=..., active=...)`` ((nenv, nlink) arrays).
    - Warnings: a timestep beyond the explicit estimate of a body; gravity with history materials (the
      history advance applies no body load).
    - Path on the simulator and trainium (elastic bodies, :func:`_path_partitions`): a mesh whose step fits one
      SBUF partition gets ``ns.fem.Options(mesh, state)`` as on cpu, today's kernels with one environment per
      partition. A larger one gets ``ns.fem.Options(mesh, state, partitions=128)``: the wide path, one environment
      over the 128 partitions of a launch, so each environment is one launch; a mesh whose wide stages do not fit
      one partition either gets the same options and runs the streamed stages (``step_fem`` records their blocks).
      With ``attach=`` the larger mesh gets the fem-rigid link with ``partitions=128`` on the simulator, up to the
      wide bound, and is refused on trainium. History bodies and every body on cpu get the first form.

    Raises
    ------
    SceneError
        A material on a device it does not run on (history materials on trainium), elastic and history
        materials in one scene, an attachment to an unknown, static, nameless or massless body, a point both
        pinned and attached, attachments in a scene without degrees of freedom, tables the step refuses, or,
        on the simulator and trainium, bodies too large for the step: elastic bodies beyond the 212,984 bytes of
        one SBUF partition (492 bytes per tetrahedron and 128 per node on the simulator, 372 per tetrahedron on
        trainium) with ``attach=`` on trainium, attached elastic bodies beyond the same bytes per partition on the
        wide path (372 per row of 128 tetrahedra; at most 73,216 tetrahedra), unattached elastic bodies beyond the
        streamed path too (a mesh order whose windows pass one partition, or more environments than the HBM of
        one NeuronCore holds), attached nodes too many for the wide fem-rigid exchange, or history bodies on the
        simulator whose tables alone pass one partition; the message gives the sizes.
    """
    from neuron_sim.fem.solver import Options as FemOptions

    bodies = tuple(bodies)
    if not bodies:
        _refuse("fem: build needs at least one FEM body")
    for body in bodies:
        _device_check(body, context)
    history = {bool(getattr(body.material, "history", False)) for body in bodies}
    if len(history) > 1:
        elastic = [body.name for body in bodies if not getattr(body.material, "history", False)]
        held = [body.name for body in bodies if getattr(body.material, "history", False)]
        _refuse(f"fem bodies {elastic} are elastic and {held} use history materials; one scene cannot mix them, "
                "because the FEM step runs one advance for the whole mesh. Use FemElastic for all, or FemPlastic "
                "and FemViscoelastic for all.")
    history = history.pop()
    attached = any(body.attach for body in bodies)
    partitions = _check_history(bodies, context) if history else _check_memory(bodies, context, attached)
    rows, index = {}, []
    nodes, tets, fixed, velocity, starts = [], [], [], [], []
    start = 0
    for body in bodies:
        mesh = body.geometry
        row = rows.setdefault(body.material, len(rows))
        starts.append(start)
        nodes.append(np.asarray(mesh.points, dtype=np.float64))
        tets.append(np.asarray(mesh.tets, dtype=np.int64) + start)
        index.append(np.full(len(mesh.tets), row, dtype=np.int64))
        pinned = np.asarray(body.pin, dtype=bool)
        fixed.append(pinned)
        # A pinned node starts at rest: the step keeps a fixed node's velocity as it is, so a nonzero value
        # would be reported forever and would drive the material damping of the free neighbours.
        velocity.append(np.where(pinned[:, None], 0.0,
                                 np.broadcast_to(np.asarray(body.velocity, dtype=np.float64), (body.count, 3))))
        start += body.count
    dt = float(context.timestep)
    gravity = np.asarray(context.gravity, dtype=np.float64)
    mesh, state = fem_tables(np.concatenate(nodes), np.concatenate(tets), tuple(rows), np.concatenate(index),
                             nenv=context.nenv, dtype=context.dtype, fixed=np.concatenate(fixed),
                             velocity=np.concatenate(velocity), acceleration=gravity, dt=dt)
    _stability(bodies, dt)
    if history and np.any(gravity != 0):
        warnings.warn(f"fem bodies {[body.name for body in bodies]}: the history advance of FemPlastic and "
                      "FemViscoelastic applies no body load, so gravity does not act on them", stacklevel=2)
    if attached:
        option, topic = _coupled(bodies, starts, context, mesh, state, history, partitions), "coupling"
    elif partitions > 1:
        option, topic = FemOptions(mesh, state, history=history, partitions=partitions), "fem"
    else:
        option, topic = FemOptions(mesh, state, history=history), "fem"
    views = {body.name: SliceView(KIND, topic, "position", "velocity",
                                  np.arange(first, first + body.count, dtype=np.int64), write="solver")
             for body, first in zip(bodies, starts, strict=True)}
    return Built(options=(option,), views=views, coupled=attached)
