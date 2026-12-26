"""PBD builder: position-based solids, cloth and free particles from one ``add_deformable("pbd", ...)`` call each.

Every PBD body of a scene goes into one ``ns.pbd.Options`` (or, with ``attach=``, into one pbd-rigid coupling
link). The bodies are concatenated in the order they were added; each body owns a contiguous slice of the
node axis, which its handle reads and writes.

What each material becomes
==========================  ======================================================  ==========================
material                    geometry and rows                                        default ``resolution``
==========================  ======================================================  ==========================
``PbdElastic`` (default)    tetrahedra (``samplers.tetrahedralize`` of a shape or     smallest extent / 6
                            mesh, a ``.msh`` / ``.vtk`` / ``.node`` + ``.ele``
                            file, or ``tets=`` arrays); one ``distance`` row per
                            tetrahedron edge
``PbdCloth``                a surface (``samplers.surface_mesh``: a ``Sheet`` grid,   largest extent / 20
                            a solid's closed surface, or a mesh as given); one
                            ``distance`` row per edge (stretch), then one
                            ``distance`` row between the two opposite corners of
                            each interior edge (bending), one ``area`` row per
                            triangle
``PbdParticles``            particles (``samplers.sample_particles``, or the          smallest extent / 10
                            ``points=`` as given); no rows
==========================  ======================================================  ==========================

Rest values are the built geometry: a distance row's rest length is the distance between its two nodes, an
area row's rest value is the triangle area (m^2). Bending uses distance rows rather than the plan's ``angle``
family: an ``angle`` row keeps the cosine of the angle at a middle node, which in-plane shear changes as much
as folding does, while the distance across an interior edge changes only when the two triangles fold.

Masses
    ``PbdElastic``: ``density x`` tetrahedron volume, a quarter to each corner. ``PbdCloth``: ``areal_density
    x`` triangle area, a third to each corner. ``PbdParticles``: ``density x`` sampled volume. ``inv_mass`` is
    the inverse, 0 for a pinned node (``pin=``); a pinned node also starts at rest.

One plan for all bodies
    The PBD step runs one ``ns.pbd.Plan`` per simulation, so every PBD body with rows must use the same mode
    and the same iteration counts: ``PbdElastic`` runs in mode ``'compliant'`` (default; rows projected one
    after the other with ``stretch_compliance``) or ``'distance'`` (rigid rows, all rows of a round together);
    ``PbdCloth`` runs in mode ``'mixed'`` (each of ``iterations`` rounds projects the distance rows together,
    then the area rows together). A PbdElastic body and a PbdCloth body therefore cannot share a scene.
    ``PbdParticles`` carry no rows and take the mode of the other bodies. The body acceleration is the model
    gravity. PBD bodies meet nothing: no ground, no rigid contact, no self-collision.

Attachments (``attach=``)
    Nodes selected by ``attach=[(selector, name), ...]`` are tied to rigid bodies through the pbd-rigid
    coupling link (``ns.coupling.Link("pbd", "rigid")``): one rigid tie per node, with the anchor at the node's
    rest position in the body frame at the initial pose. The link needs the Euler integrator, no actuator
    activation state, a float32 simulation, and bodies that hang directly from the world with their centre of
    mass at the body origin and either a free joint or no joint (a fixed support); mocap bodies are refused. A
    free body must carry no other bodies: the link moves it with its own mass and inertia alone.
    On trainium the link runs only one free body in a model with a single free joint and keeps its nodes in a
    resident layout that the body handle cannot reach, so ``attach=`` is refused there. The link runs
    ``max(1, iterations)`` attachment rounds per step.

Handles
    Positions and velocities are read through ``sim.solver("pbd")`` (``sim.solver("coupling")`` with
    attachments). Writes replace the stored node state (``pbd_position``, ``pbd_velocity``) for the following
    steps; a pinned node written to a new place stays fixed there.
"""

from types import MappingProxyType

import numpy as np

from neuron_sim.deformables import mesh_files, samplers, shapes
from neuron_sim.deformables.bodies import Built, SliceView, check_devices
from neuron_sim.deformables.materials import PbdCloth, PbdElastic, PbdParticles
from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="build_pbd",
    summary="Build the PBD Options, or the pbd-rigid link, and the handle views of the PBD bodies of a scene.",
    reference=(),
    kernel=(),
    static=(),
    host=("KIND", "MATERIALS", "OPTIONS", "SOURCES", "make_geometry", "numerics", "build"),
    device_entry=None,
    status="reference",
    internal=False,
)

KIND = "pbd"
"""The deformable kind this module builds."""

MATERIALS = (PbdElastic, PbdCloth, PbdParticles)
"""Accepted material classes; the first is the default."""

OPTIONS = MappingProxyType({"tetrahedralizer": "voxel"})
"""Kind keywords of ``add_deformable("pbd", ...)``: ``tetrahedralizer`` (``'voxel'``, ``'tetgen'`` or
``'tetwild'``) fills a ``PbdElastic`` shape or mesh with tetrahedra (see ``samplers.tetrahedralize``)."""

SOURCES = ("shape", "mesh", "file", "tets", "points")
"""Accepted sources: a shape, a surface mesh, a tetrahedral file or tetrahedral arrays (``PbdElastic`` only), or
particle positions (``PbdParticles`` only); ``Scene.add_deformable`` gives the arrays as ``('tets', (nodes,
tets))`` and ``('points', (points, spacing))``."""

_STORED = MappingProxyType({"position": "pbd_position", "velocity": "pbd_velocity"})
_DEFAULT_DIVISIONS = {PbdElastic: 6.0, PbdCloth: 20.0, PbdParticles: 10.0}
_TRIANGLE_SIDES = (0, 1, 1, 2, 2, 0)        # corners of the sides (0, 1), (1, 2), (2, 0) of a triangle
_TRIANGLE_OPPOSITE = (2, 0, 1)             # the corner opposite each of those sides


def _refuse(message):
    from neuron_sim.errors import SceneError

    raise SceneError(message)


# --------------------------------------------------------------------------------------------- geometry

def _spacing(material, shape, resolution):
    """The sampling spacing in metres: ``resolution``, or the default of the material from the shape size."""
    name = type(material).__name__
    if resolution is not None:
        try:
            value = float(resolution)
        except (TypeError, ValueError):
            value = None
        if value is None or not np.isfinite(value) or value <= 0:
            _refuse(f"pbd {name}: resolution must be a finite positive number of metres, got {resolution!r}")
        return value
    lower, upper = (np.asarray(bound, dtype=np.float64).reshape(3) for bound in shape.bounds())
    extent = upper - lower
    divisions = _DEFAULT_DIVISIONS[type(material)]
    if isinstance(material, PbdCloth):
        return float(extent.max()) / divisions
    positive = extent[extent > 0]
    if not len(positive):
        _refuse(f"pbd {name}: the {type(shape).__name__} has no extent; give resolution=")
    return float(positive.min()) / divisions


def _shape_spacing(material, shape, placement, resolution):
    """The sampling spacing in the shape's own frame.

    An explicit ``resolution`` is a world spacing, as for mpm, sph and fem: it is divided by the largest
    stretch of ``placement`` because ``samplers.place`` multiplies the spacing by that stretch. The default
    is taken from the shape's own bounds and is left as it is.
    """
    spacing = _spacing(material, shape, resolution)
    if resolution is None:
        return spacing
    return spacing / float(np.max(np.abs(np.asarray(placement.scale, dtype=np.float64))))


def _not_solid(material, shape):
    """Refuse a sheet or a path where a solid is needed."""
    if isinstance(shape, (shapes.Sheet, shapes.Polyline)):
        name = type(material).__name__
        what = "a Sheet is a surface" if isinstance(shape, shapes.Sheet) else "a Polyline is a path"
        _refuse(f"pbd {name} needs a solid shape or a closed mesh; {what}: use PbdCloth for a sheet, the "
                "cable kind for a path")


def make_geometry(source, material, placement, *, resolution, sampler, seed, options):
    """Sample one PBD body and place it in the world.

    Parameters
    ----------
    source : tuple
        ``("shape", shape)``, ``("mesh", Mesh)``, ``("file", path)`` (a tetrahedral file, ``PbdElastic``
        only), ``("tets", (nodes (n, 3), tets (m, 4)))`` (``PbdElastic`` only, in the body's own frame) or
        ``("points", (points (n, 3), spacing or None))`` (``PbdParticles`` only, in the body's own frame).
    material : PbdElastic, PbdCloth or PbdParticles
        Decides the record: tetrahedra, a surface or particles (module docstring).
    placement : shapes.Placement
        Where the body sits in the world.
    resolution : float or None
        Tetrahedron cube edge (``PbdElastic``), edge length (``PbdCloth``; a mesh is used as given) or particle
        spacing (``PbdParticles``), metres in the world (a scaled placement does not stretch it). ``None``:
        the smallest extent of the shape's bounds over 6 (``PbdElastic``) or 10 (``PbdParticles``), the
        largest extent over 20 (``PbdCloth``). Tetrahedral
        arrays are used as given (``resolution`` must be ``None``; every node must be a corner of a
        tetrahedron, so node rows match the arrays); with given points it is the spacing each
        particle stands for (``spacing**3`` of volume), else the source's spacing, else the median nearest
        distance between the points (``samplers.point_particles``).
    sampler, seed :
        ``PbdParticles`` from a shape or mesh only: ``'grid'`` or ``'poisson'`` and the seed of ``'poisson'``;
        given points take only ``'grid'`` (or ``None``).
    options : Mapping
        Kind keywords (``OPTIONS``): ``tetrahedralizer`` for ``PbdElastic``.

    Returns
    -------
    samplers.TetMesh, samplers.Surface or samplers.Particles
        In world coordinates.

    Raises
    ------
    SceneError
        A material of another kind, a source the material cannot use, or an invalid resolution (and every
        sampler refusal).
    """
    if not isinstance(material, MATERIALS):
        _refuse(f"pbd bodies take {', '.join(cls.__name__ for cls in MATERIALS)}, got {type(material).__name__}")
    if not isinstance(source, (tuple, list)) or len(source) != 2:
        _refuse(f"pbd: source must be ('shape', shape), ('mesh', Mesh), ('file', path), ('tets', (nodes, tets)) or "
                f"('points', (points, spacing)), got {source!r}")
    kind, value = source
    if kind not in SOURCES:
        _refuse(f"pbd: unknown source {kind!r}; use one of {', '.join(SOURCES)}")
    name = type(material).__name__
    options = dict(options or {})
    if kind == "file":
        if not isinstance(material, PbdElastic):
            _refuse(f"pbd {name}: a tetrahedral file holds a solid mesh, which only PbdElastic uses; give a shape "
                    "or a surface mesh instead")
        record = samplers.tet_mesh(*mesh_files.load_tets(value))
    elif kind == "tets":
        if not isinstance(material, PbdElastic):
            _refuse(f"pbd {name}: tetrahedral arrays hold a solid mesh, which only PbdElastic uses; give a shape "
                    "or a surface mesh instead")
        if resolution is not None:
            _refuse("pbd PbdElastic: tetrahedral arrays are used as they are; resolution applies to shapes and "
                    "surface meshes only")
        if not isinstance(value, (tuple, list)) or len(value) != 2:
            _refuse(f"pbd PbdElastic: a tets source is (nodes (n, 3), tets (m, 4)), got {type(value).__name__}")
        record = samplers.tet_mesh(*value, keep_numbering=True)
    elif kind == "points":
        if not isinstance(material, PbdParticles):
            _refuse(f"pbd {name}: given points are free particles, which only PbdParticles uses; give a shape or a "
                    "surface mesh instead")
        if sampler not in (None, "grid"):
            _refuse(f"pbd PbdParticles: sampler={sampler!r} picks how a shape is filled; given points are used as "
                    "they are")
        if not isinstance(value, (tuple, list)) or len(value) != 2:
            _refuse(f"pbd PbdParticles: a points source is (points (n, 3), spacing or None), got "
                    f"{type(value).__name__}")
        points, spacing = value
        if resolution is not None:
            # resolution is a world spacing, as for mpm and sph: undo the stretch that place() applies.
            stretch = float(np.max(np.abs(np.asarray(placement.scale, dtype=np.float64))))
            spacing = _spacing(material, None, resolution) / stretch
        record = samplers.point_particles(points, spacing)
    elif isinstance(material, PbdElastic):
        _not_solid(material, value)
        method = options.get("tetrahedralizer", OPTIONS["tetrahedralizer"])
        record = samplers.tetrahedralize(value, _shape_spacing(material, value, placement, resolution), method=method)
    elif isinstance(material, PbdCloth):
        if isinstance(value, shapes.Polyline):
            _refuse("pbd PbdCloth needs a Sheet, a solid shape or a surface mesh; a Polyline is a path: use the "
                    "cable kind")
        if isinstance(value, shapes.Mesh):
            record = samplers.surface_mesh(value)
        else:
            record = samplers.surface_mesh(value, _shape_spacing(material, value, placement, resolution))
    else:
        _not_solid(material, value)
        spacing = _shape_spacing(material, value, placement, resolution)
        record = samplers.sample_particles(value, spacing, sampler=sampler, seed=seed)
    return samplers.place(record, placement)


def numerics(bodies, context):
    """MJCF custom numerics of the PBD bodies: none (the PBD step sizes its arrays from the plan).

    Parameters
    ----------
    bodies : sequence of DeformableBody
        The PBD bodies of the scene.
    context : BuildContext
        The probe compile of the scene; not used here.

    Returns
    -------
    dict
        Numeric name -> values; empty: the model needs no custom numeric for these bodies.
    """
    return {}


# --------------------------------------------------------------------------------------------- rows

def _node_mass(body):
    """``(n,)`` lumped node masses in kg, float64."""
    geometry, material = body.geometry, body.material
    points = np.asarray(geometry.points, dtype=np.float64)
    mass = np.zeros(len(points))
    if isinstance(material, PbdElastic):
        tets = np.asarray(geometry.tets, dtype=np.int64)
        corners = points[tets]
        edge = corners[:, 1:] - corners[:, :1]
        volume = np.abs(np.einsum("ij,ij->i", edge[:, 0], np.cross(edge[:, 1], edge[:, 2]))) / 6.0
        np.add.at(mass, tets.reshape(-1), np.repeat(np.asarray(material.particle_mass(volume)) / 4.0, 4))
    elif isinstance(material, PbdCloth):
        faces = np.asarray(geometry.faces, dtype=np.int64)
        area = _triangle_area(points, faces)
        np.add.at(mass, faces.reshape(-1), np.repeat(np.asarray(material.node_mass(area)) / 3.0, 3))
    else:
        mass[:] = np.asarray(material.particle_mass(np.asarray(geometry.volume, dtype=np.float64)))
    if not np.all(np.isfinite(mass) & (mass > 0)):
        bad = int(np.flatnonzero(~(np.isfinite(mass) & (mass > 0)))[0])
        _refuse(f"pbd body {body.name!r}: node {bad} has no mass; every node must belong to an element of "
                "nonzero size")
    return mass


def _triangle_area(points, faces):
    corners = points[faces]
    return np.linalg.norm(np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0]), axis=1) / 2.0


def _length(points, pairs):
    return np.linalg.norm(points[pairs[:, 0]] - points[pairs[:, 1]], axis=1)


def _bending_pairs(faces, edges, count):
    """Sorted ``(k, 2)`` pairs of the corners opposite each interior edge, without repeats or mesh edges."""
    sides = faces[:, list(_TRIANGLE_SIDES)].reshape(-1, 2)
    opposite = faces[:, list(_TRIANGLE_OPPOSITE)].reshape(-1)
    keys = np.sort(sides, axis=1)
    order = np.lexsort((keys[:, 1], keys[:, 0]))
    keys, opposite = keys[order], opposite[order]
    shared = np.flatnonzero(np.all(keys[1:] == keys[:-1], axis=1))
    pairs = np.sort(np.stack([opposite[shared], opposite[shared + 1]], axis=1), axis=1)
    pairs = pairs[pairs[:, 0] != pairs[:, 1]]
    if not len(pairs):
        return np.zeros((0, 2), dtype=np.int64)
    pairs = np.unique(pairs, axis=0)
    code = pairs[:, 0] * count + pairs[:, 1]
    known = edges[:, 0] * count + edges[:, 1]
    return pairs[~np.isin(code, known)].astype(np.int64)


def _rows(body, offset):
    """The rows of one body in global node numbers: {family: (nodes, rest, compliance)} (float64)."""
    geometry, material = body.geometry, body.material
    points = np.asarray(geometry.points, dtype=np.float64)
    if isinstance(material, PbdParticles):
        return {}
    edges = np.asarray(geometry.edges, dtype=np.int64)
    if isinstance(material, PbdElastic):
        return {"distance": (edges + offset, _length(points, edges),
                             np.full(len(edges), material.stretch_compliance))}
    faces = np.asarray(geometry.faces, dtype=np.int64)
    bend = _bending_pairs(faces, edges, len(points))
    pairs = np.concatenate([edges, bend])
    compliance = np.concatenate([np.full(len(edges), material.stretch_compliance),
                                 np.full(len(bend), material.bend_compliance)])
    return {"distance": (pairs + offset, _length(points, pairs), compliance),
            "area": (faces + offset, _triangle_area(points, faces), np.full(len(faces), material.area_compliance))}


def _settings(bodies):
    """``(mode, rounds, substeps)`` shared by every body with rows; refuses bodies that disagree."""
    chosen = None
    for body in bodies:
        material = body.material
        if isinstance(material, PbdParticles):
            continue
        substeps = getattr(material, "substeps", 1)
        current = (material.mode, material.iterations, substeps)
        if chosen is None:
            chosen, first = current, body
            continue
        if current[0] != chosen[0]:
            _refuse(f"pbd bodies {first.name!r} ({type(first.material).__name__}, mode {chosen[0]!r}) and "
                    f"{body.name!r} ({type(material).__name__}, mode {current[0]!r}) must share one mode: one PBD "
                    "step runs every PBD body of a scene. PbdCloth runs only in mode 'mixed' and PbdElastic in "
                    "'compliant' or 'distance', so they cannot share a scene; use one material kind, or the cloth "
                    "kind for the sheet")
        if current[1:] != chosen[1:]:
            _refuse(f"pbd bodies {first.name!r} (iterations {chosen[1]}, substeps {chosen[2]}) and {body.name!r} "
                    f"(iterations {current[1]}, substeps {current[2]}) must share iterations and substeps: one "
                    "PBD step runs every PBD body of a scene; give their materials the same values")
    if chosen is None:
        return PbdParticles().mode, 0, 1
    return chosen


def _plan(bodies, offsets, count, mode, rounds, substeps):
    """The Plan and the family rows ``{family: (nodes, rest, compliance)}`` of every body."""
    from neuron_sim.pbd import solver as pbd

    per_body = [_rows(body, offset) for body, offset in zip(bodies, offsets, strict=True)]
    families, tables = {}, {}
    for name, width in (("distance", 2), ("angle", 3), ("area", 3)):
        parts = [rows[name] for rows in per_body if name in rows and len(rows[name][0])]
        if not parts:
            tables[name] = np.zeros((0, width), dtype=np.int64)
            continue
        ids, rest, compliance = (np.concatenate([part[index] for part in parts]) for index in range(3))
        tables[name] = ids.astype(np.int64).reshape(-1, width)
        families[name] = (tables[name], rest, compliance)
    if mode == "mixed":
        groups = tuple((name,) for name in ("distance", "area") if name in families)
        schedule = tuple(groups for _ in range(rounds)) if groups else ()
        plan = pbd.Plan(tuple(range(count)), tables["distance"], tables["angle"], tables["area"], schedule,
                        mode="mixed", iterations=0)
    else:
        plan = pbd.Plan(tuple(range(count)), tables["distance"], mode=mode, iterations=rounds, substeps=substeps)
    return plan, families


def _node_inputs(bodies, context, count):
    """Node arrays of the step: position, velocity, acceleration, inv_mass, valid."""
    dtype, nenv = np.dtype(context.dtype), int(context.nenv)
    position = np.concatenate([np.asarray(body.geometry.points, dtype=np.float64) for body in bodies])
    velocity = np.concatenate([np.broadcast_to(body.velocity, (body.count, 3)) for body in bodies])
    pinned = np.concatenate([np.asarray(body.pin, dtype=bool) for body in bodies])
    inv_mass = 1.0 / np.concatenate([_node_mass(body) for body in bodies])
    inv_mass[pinned] = 0.0
    velocity = np.where(pinned[:, None], 0.0, velocity)
    gravity = np.asarray(context.gravity, dtype=np.float64).reshape(3)

    def batch(values):
        return np.ascontiguousarray(np.broadcast_to(values.astype(dtype), (nenv, *values.shape)))

    return dict(position=batch(position), velocity=batch(velocity),
                acceleration=batch(np.broadcast_to(gravity, (count, 3)).copy()), inv_mass=batch(inv_mass),
                valid=np.ones((nenv, count), dtype=bool))


def _family_inputs(families, context):
    """``{family: (ids (C,), rest, compliance, valid (nenv, C))}`` as ``ns.pbd.Options`` takes them."""
    dtype, nenv = np.dtype(context.dtype), int(context.nenv)
    result = {}
    for name, (_, rest, compliance) in families.items():
        rows = len(rest)
        result[name] = (np.arange(rows, dtype=np.int64),
                        np.ascontiguousarray(np.broadcast_to(rest.astype(dtype), (nenv, rows))),
                        np.ascontiguousarray(np.broadcast_to(compliance.astype(dtype), (nenv, rows))),
                        np.ones((nenv, rows), dtype=bool))
    return result


# --------------------------------------------------------------------------------------------- attachments

def _rotation(quat):
    w, x, y, z = np.asarray(quat, dtype=np.float64) / np.linalg.norm(quat)
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
        [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
        [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)],
    ])


def _link_requirements(body, context):
    """Refuse attachments when the scene does not meet what the pbd-rigid link needs."""
    what = f"pbd body {body.name!r}: attach="
    if context.device == "trn":
        _refuse(f"{what} is not available on trainium: the pbd-rigid link there runs one free body in a model "
                "with a single free joint and keeps its nodes in a resident layout the body handle cannot read; "
                "build on cpu or simulator, or use pin=")
    if np.dtype(context.dtype) != np.dtype(np.float32):
        _refuse(f"{what} needs a float32 simulation (the pbd-rigid link runs in float32); build with "
                "dtype=np.float32")
    if context.integrator != "euler":
        _refuse(f"{what} needs the Euler integrator (the pbd-rigid link integrates the bodies with Euler); the "
                f"scene uses {context.integrator!r}: make the Scene with integrator='euler'")
    if context.rigid.na:
        _refuse(f"{what} needs a model without actuator activation state (the pbd-rigid link does not advance "
                f"it); the model has {context.rigid.na} activation values")


def _attachment_body(body, target, rigid):
    """The model body ``target`` names (an entity with one root, or a body), checked against the link."""
    what = f"pbd body {body.name!r}: attach to {target!r}"
    by_name = {item.name: item.body for item in rigid.bodies if item.name}
    if target in rigid.entities:
        roots = [index for index in rigid.entities[target] if rigid.bodies[index].root == index]
        if len(roots) != 1:
            _refuse(f"{what}: the entity has {len(roots)} bodies hanging from the world; name one body instead "
                    f"(bodies: {sorted(rigid.bodies[index].name for index in rigid.entities[target])})")
        index = roots[0]
    elif target in by_name:
        index = by_name[target]
    else:
        _refuse(f"{what}: no entity or body of that name; entities: {sorted(rigid.entities)}; bodies: "
                f"{sorted(by_name)}")
    item = rigid.bodies[index]
    if index and item.root != index:
        _refuse(f"{what}: the body hangs from another body; the pbd-rigid link moves only bodies that hang "
                "directly from the world (a free body or a fixed support)")
    if item.mocap:
        _refuse(f"{what}: the body is a mocap body (a scene camera, for example); the pbd-rigid link takes free "
                "bodies and fixed supports only")
    if not item.static and not item.free:
        _refuse(f"{what}: the body has a joint that is not a free joint; the pbd-rigid link takes free bodies "
                "and fixed supports (no joint) only")
    if item.free:
        carried = sorted(other.name or str(other.body) for other in rigid.bodies
                         if other.root == index and other.body != index)
        if carried:
            _refuse(f"{what}: the free body carries other bodies ({carried}); the pbd-rigid link moves one body "
                    "alone, with its own mass and inertia: tie to a single free body, or use the fem, cloth or "
                    "cable link")
    if np.any(np.asarray(item.ipos) != 0):
        _refuse(f"{what}: the body's centre of mass {np.asarray(item.ipos).tolist()} is not at its origin; the "
                "pbd-rigid link needs it there (centre the geoms on the body, or give <inertial pos='0 0 0'>)")
    if item.free and not item.mass > 0:
        _refuse(f"{what}: the free body has no mass")
    return item


def _link(bodies, context, offsets, iterations):
    """Keyword arrays of ``ns.coupling.Link("pbd", "rigid", ...)`` besides the plan and the node inputs."""
    from neuron_sim.deformables.rigid_surfaces import to_body_frame

    rigid = context.rigid
    dtype, nenv = np.dtype(context.dtype), int(context.nenv)
    targets, ties = [], {}
    for body, offset in zip(bodies, offsets, strict=True):
        if body.attach:
            _link_requirements(body, context)
        points = np.asarray(body.geometry.points, dtype=np.float64)
        for mask, name in body.attach:
            item = _attachment_body(body, name, rigid)
            if item.body not in targets:
                targets.append(item.body)
            for node in np.flatnonzero(mask):
                ties.setdefault((int(offset + node), item.body), points[node])
    order = sorted(ties)
    link_nodes = np.array([[node] for node, _ in order], dtype=np.int64).reshape(-1, 1)
    link_bodies = np.array([index for _, index in order], dtype=np.int64)
    anchors = np.zeros((len(order), 3))
    for row, (node, index) in enumerate(order):
        anchors[row] = to_body_frame(rigid.bodies[index], ties[node, index])[0]
    count = len(order)
    inv_mass = np.zeros((len(targets),))
    inv_inertia = np.zeros((len(targets), 3, 3))
    for slot, index in enumerate(targets):
        item = rigid.bodies[index]
        if item.free:
            inertia = np.asarray(item.inertia, dtype=np.float64)
            inverse = np.divide(1.0, inertia, out=np.zeros(3), where=inertia > 0)
            turn = _rotation(item.iquat)                    # principal axes in the body frame
            inv_mass[slot] = 1.0 / item.mass
            inv_inertia[slot] = turn @ np.diag(inverse) @ turn.T
    links = dict(link_id=np.arange(count, dtype=np.int64), link_nodes=link_nodes, link_bodies=link_bodies,
                 generation=np.zeros((nenv, count), dtype=np.int64),
                 weights=np.ones((nenv, count, 1), dtype=dtype),
                 local_anchor=np.ascontiguousarray(np.broadcast_to(anchors.astype(dtype), (nenv, count, 3))),
                 compliance=np.zeros((nenv, count), dtype=dtype),
                 constraint_valid=np.ones((nenv, count), dtype=bool))
    return dict(bodies=tuple(targets), rigid_id=np.asarray(targets, dtype=np.int64), iterations=max(1, iterations),
                body_inv_mass=np.ascontiguousarray(np.broadcast_to(inv_mass.astype(dtype), (nenv, len(targets)))),
                inv_inertia=np.ascontiguousarray(np.broadcast_to(inv_inertia.astype(dtype),
                                                                 (nenv, len(targets), 3, 3))),
                body_valid=np.ones((nenv, len(targets)), dtype=bool), links=links)


# --------------------------------------------------------------------------------------------- build

def build(bodies, context):
    """Build one PBD Options (or one pbd-rigid link) for every PBD body of a scene, and a view per body.

    Parameters
    ----------
    bodies : sequence of bodies.DeformableBody
        The PBD bodies in ``index`` order.
    context : bodies.BuildContext
        The compiled scene.

    Returns
    -------
    bodies.Built
        ``options`` holds ``ns.pbd.Options`` or, when a body has attachments, ``ns.coupling.Options`` with one
        ``Link("pbd", "rigid")`` (``coupled=True``). ``views`` maps each body name to a ``SliceView`` on its
        slice of the node axis.

    Raises
    ------
    SceneError
        A material that does not run on the device, bodies that do not share one mode or iteration count, a
        node without mass, or attachments the pbd-rigid link cannot take (module docstring).
    """
    bodies = sorted(bodies, key=lambda body: body.index)
    if not bodies:
        return Built((), {})
    for body in bodies:
        if body.kind != KIND or not isinstance(body.material, MATERIALS):
            _refuse(f"body {body.name!r}: the pbd builder takes pbd bodies with "
                    f"{', '.join(cls.__name__ for cls in MATERIALS)}, got kind {body.kind!r} and "
                    f"{type(body.material).__name__}")
    check_devices(bodies, context, hint="Build the scene on a device the material runs on.")
    mode, rounds, substeps = _settings(bodies)
    counts = [body.count for body in bodies]
    offsets = np.concatenate([[0], np.cumsum(counts)[:-1]]).astype(np.int64)
    count = int(sum(counts))
    plan, families = _plan(bodies, offsets, count, mode, rounds, substeps)
    nodes = _node_inputs(bodies, context, count)
    nodes["families"] = _family_inputs(families, context)
    coupled = any(body.attach for body in bodies)
    topic = "coupling" if coupled else "pbd"
    if coupled:
        from neuron_sim.coupling import solver as coupling

        arrays = _link(bodies, context, offsets, rounds)
        options = coupling.Options(coupling.Link("pbd", "rigid", plan=plan, **arrays, **nodes))
    else:
        from neuron_sim.pbd import solver as pbd

        options = pbd.Options(plan, **nodes)
    views = {body.name: SliceView(KIND, topic, "position", "velocity", np.arange(offset, offset + body.count),
                                  write="state", stored=_STORED)
             for body, offset in zip(bodies, offsets, strict=True)}
    return Built((options,), views, coupled=coupled)
