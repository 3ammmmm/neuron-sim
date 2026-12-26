"""Rigid geoms of a compiled model as surfaces that deformable bodies can touch.

``scan`` reads a compiled MuJoCo model once, at its initial pose (``qpos0``), and returns a ``RigidScene``:
every geom with its world pose, size, friction and whether it collides or is fixed to the world; every body
with its mass, inertia and world pose; and the model settings the coupling links check (timestep, gravity,
integrator, counts). The deformable builders derive boundary planes, contact slots and boundary samples from
this table, so the rigid scene is never declared twice.

``signed_distance`` gives the distance from world points to one geom, the closest surface point and the
outward unit normal there. ``sample_geom`` covers the surface of one geom with points, outward normals and
the area each point stands for. ``to_body_frame`` turns world points into the frame of a body at its initial
pose, which is how a contact point is attached to a body that will move.

Conventions
    Lengths are in metres, positions and normals in the world frame unless a name says otherwise. Sizes
    follow MuJoCo: a sphere has its radius in ``size[0]``; a capsule and a cylinder have the radius and the
    half-length along their local z axis; a box has its three half-extents; an ellipsoid its three radii; a
    plane is the local xy plane with its normal along local +z. A plane is infinite for contact, as in the
    rigid solver; its ``size`` only sets how it is drawn.

Mesh, height-field and SDF geoms are listed by ``scan`` but are not surfaces for deformable contact:
``signed_distance`` and ``sample_geom`` refuse them. Give such a body a primitive collision geom.

Example::

    from neuron_sim.deformables import rigid_surfaces
    from neuron_sim.runtime import loader

    model = loader.compile_source("scene.xml")
    scene = rigid_surfaces.scan(model, {"crate": ("crate",)})
    floor = scene.static_geoms()[0]
    distance, closest, normal = rigid_surfaces.signed_distance(floor, [[0.0, 0.0, 0.1]])
"""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from math import ceil, pi, sqrt
from types import MappingProxyType

import numpy as np

from neuron_sim.ops.operator import Operator
from neuron_sim.runtime import loader

OPERATOR = Operator(
    name="rigid_surfaces",
    summary="Rigid geom table of a compiled model at its initial pose, with signed distances, outward normals "
            "and surface samples for deformable contact.",
    reference=(),
    kernel=(),
    static=(),
    host=("GEOM_TYPES", "RigidGeom", "RigidBody", "RigidScene", "scan", "signed_distance", "sample_geom",
          "to_body_frame"),
    device_entry=None,
    status="reference",
    internal=False,
)

GEOM_TYPES = ("plane", "hfield", "sphere", "capsule", "ellipsoid", "cylinder", "box", "mesh", "sdf")

_INTEGRATORS = ("euler", "rk4", "implicit", "implicitfast", "discrete")
_FREE_JOINT = 0                       # MuJoCo joint type of a free joint
_REFUSED = ("hfield", "mesh", "sdf")
_MAX_SAMPLES = 1 << 22                # one sample_geom call; about 100 MB of float64 output
_NO_ENTITIES: Mapping[str, Sequence[str]] = MappingProxyType({})


def _frozen(values, shape=None) -> np.ndarray:
    """A read-only float64 copy of ``values``, reshaped when ``shape`` is given."""
    array = np.array(values, dtype=np.float64)
    if shape is not None:
        array = array.reshape(shape)
    array.setflags(write=False)
    return array


@dataclass(frozen=True, eq=False)
class RigidGeom:
    """One geom of the model at the initial pose.

    Attributes
    ----------
    geom, body:
        Geom id and the id of the body that carries it (0 for the world body).
    name:
        Model name of the geom, ``""`` when it has none.
    type:
        One of ``GEOM_TYPES``.
    size:
        ``(3,)`` MuJoCo size of the geom (see the module docstring for what each entry means per type).
    pos, rot:
        World position ``(3,)`` and world rotation ``(3, 3)`` of the geom frame; the columns of ``rot`` are
        the geom's local axes, so ``world = rot @ local + pos``.
    friction:
        Sliding friction coefficient (first entry of the model's geom friction).
    collides:
        True when the geom's contact type or contact affinity is nonzero.
    static:
        True when its body is welded to the world (no joint on the path to the world body) and neither the
        body nor any body above it is a mocap body.
    """

    geom: int
    body: int
    name: str
    type: str
    size: np.ndarray
    pos: np.ndarray
    rot: np.ndarray
    friction: float
    collides: bool
    static: bool


@dataclass(frozen=True, eq=False)
class RigidBody:
    """One body of the model at the initial pose.

    Attributes
    ----------
    body, name, root:
        Body id, model name (``""`` when it has none) and the id of its root body (the child of the world
        body it hangs from; the world body is its own root).
    mass, inertia:
        Mass in kg and the ``(3,)`` principal moments of inertia in kg m^2.
    ipos, iquat:
        Centre of mass ``(3,)`` and principal inertia orientation ``(4,)`` (w, x, y, z) in the body frame.
    xpos, xquat:
        World position ``(3,)`` and orientation ``(4,)`` (w, x, y, z) of the body frame at ``qpos0``.
    static:
        True when no joint lies between the body and the world and no body on that path is a mocap body.
    mocap:
        True when the body is a mocap body.
    free:
        True when the body's first joint is a free joint.
    mocap_driven:
        True when the body is a mocap body or hangs from one with no joint between them. Such a body moves
        only as the mocap body is moved, and the rigid state carries no velocity for it (its ``cvel`` is
        zero), so a link that damps relative velocity against it would resist its motion.
    """

    body: int
    name: str
    root: int
    mass: float
    inertia: np.ndarray
    ipos: np.ndarray
    iquat: np.ndarray
    xpos: np.ndarray
    xquat: np.ndarray
    static: bool
    mocap: bool
    free: bool
    mocap_driven: bool = False


@dataclass(frozen=True, eq=False)
class RigidScene:
    """Every geom and body of a compiled model at its initial pose, and the settings coupling links check.

    Attributes
    ----------
    geoms : tuple of RigidGeom
        Every geom, ``geoms[i].geom == i``.
    bodies : tuple of RigidBody
        Every body, ``bodies[i].body == i``.
    timestep : float
        Model timestep, s.
    gravity : numpy.ndarray
        ``(3,)`` model gravity, m/s^2, read-only.
    integrator : str
        The lower-case MuJoCo integrator name (``"euler"``, ``"rk4"``, ``"implicit"``, ``"implicitfast"``).
    nmocap : int
        Number of mocap bodies.
    na : int
        Number of actuator activation states.
    nv : int
        Number of degrees of freedom.
    neq : int
        Number of equality constraints.
    njnt_limited : int
        Number of joints with limits.
    entities : Mapping[str, tuple of int]
        Scene entity name -> the sorted ids of every body in its subtree.
    """

    geoms: tuple[RigidGeom, ...]
    bodies: tuple[RigidBody, ...]
    timestep: float
    gravity: np.ndarray
    integrator: str
    nmocap: int
    na: int
    nv: int
    neq: int
    njnt_limited: int
    entities: Mapping[str, tuple[int, ...]]

    def geoms_of(self, selection) -> tuple[RigidGeom, ...]:
        """The colliding geoms of the selected bodies, in geom order.

        Parameters
        ----------
        selection : None, str or sequence of str
            ``None`` selects nothing. ``"all"`` selects every body but the world body. A name or a sequence
            of names selects, for an entity name, every body of the entity's subtree and, for a body name,
            that body alone. Entity names are looked up first.

        Raises
        ------
        SceneError
            A name is neither an entity nor a body of the model; the message lists the known names.
        """
        from neuron_sim.errors import SceneError

        if selection is None:
            return ()
        if isinstance(selection, str) and selection == "all":
            chosen = {body.body for body in self.bodies if body.body != 0}
        else:
            names = (selection,) if isinstance(selection, str) else tuple(selection)
            by_name = {body.name: body.body for body in self.bodies if body.name}
            chosen, missing = set(), []
            for name in names:
                if not isinstance(name, str):
                    raise SceneError(f"a rigid selection holds entity or body names, got {name!r}")
                if name in self.entities:
                    chosen.update(self.entities[name])
                elif name in by_name:
                    chosen.add(by_name[name])
                else:
                    missing.append(name)
            if missing:
                raise SceneError(f"unknown entity or body name(s) {missing}; entities: {sorted(self.entities)}; "
                                 f"bodies: {sorted(by_name)}")
        return tuple(geom for geom in self.geoms if geom.collides and geom.body in chosen)

    def static_geoms(self) -> tuple[RigidGeom, ...]:
        """The colliding geoms of static bodies, the geoms of the world body (floor planes) included."""
        return tuple(geom for geom in self.geoms if geom.collides and geom.static)


def scan(mjmodel, entity_roots: Mapping[str, Sequence[str]] = _NO_ENTITIES) -> RigidScene:
    """Read the geoms, bodies and settings of a compiled model at its initial pose.

    A fresh ``MjData`` is made, ``qpos`` is set to ``qpos0`` and the forward pass is run once, so world
    poses are those of the initial configuration (mocap bodies at their model positions). The model is not
    changed.

    Parameters
    ----------
    mjmodel:
        A compiled ``mujoco.MjModel``.
    entity_roots:
        Scene entity name -> full model names of its root bodies (a single name is accepted). The subtree of
        every root is listed in ``RigidScene.entities``.

    Raises
    ------
    InvalidTypeError
        ``mjmodel`` is not a compiled MuJoCo model.
    SceneError
        A root body is not in the model, or is the world body.
    """
    from neuron_sim.errors import InvalidTypeError, SceneError

    mujoco = loader.mujoco
    if not isinstance(mjmodel, mujoco.MjModel):
        raise InvalidTypeError(f"scan needs a compiled mujoco.MjModel, got {type(mjmodel).__name__}")
    model = mjmodel
    data = mujoco.MjData(model)
    data.qpos[:] = model.qpos0
    mujoco.mj_forward(model, data)

    nbody = int(model.nbody)
    parent = np.asarray(model.body_parentid, dtype=np.int64)
    jntnum = np.asarray(model.body_jntnum, dtype=np.int64)
    jntadr = np.asarray(model.body_jntadr, dtype=np.int64)
    mocapid = np.asarray(model.body_mocapid, dtype=np.int64)
    jnt_type = np.asarray(model.jnt_type, dtype=np.int64)

    # Bodies are stored parents first, so one pass settles every flag.
    static = np.zeros(nbody, dtype=bool)
    static[0] = True
    driven = np.zeros(nbody, dtype=bool)
    for body in range(1, nbody):
        static[body] = jntnum[body] == 0 and mocapid[body] < 0 and static[parent[body]]
        driven[body] = mocapid[body] >= 0 or (jntnum[body] == 0 and driven[parent[body]])

    body_names = [model.body(body).name for body in range(nbody)]
    bodies = []
    for body in range(nbody):
        bodies.append(RigidBody(
            body=body,
            name=body_names[body],
            root=int(model.body_rootid[body]),
            mass=float(model.body_mass[body]),
            inertia=_frozen(model.body_inertia[body]),
            ipos=_frozen(model.body_ipos[body]),
            iquat=_frozen(model.body_iquat[body]),
            xpos=_frozen(data.xpos[body]),
            xquat=_frozen(data.xquat[body]),
            static=bool(static[body]),
            mocap=bool(mocapid[body] >= 0),
            free=bool(jntnum[body] > 0 and jnt_type[jntadr[body]] == _FREE_JOINT),
            mocap_driven=bool(driven[body]),
        ))

    geoms = []
    for geom in range(int(model.ngeom)):
        kind = int(model.geom_type[geom])
        body = int(model.geom_bodyid[geom])
        geoms.append(RigidGeom(
            geom=geom,
            body=body,
            name=model.geom(geom).name,
            type=GEOM_TYPES[kind] if 0 <= kind < len(GEOM_TYPES) else f"type{kind}",
            size=_frozen(model.geom_size[geom]),
            pos=_frozen(data.geom_xpos[geom]),
            rot=_frozen(data.geom_xmat[geom], (3, 3)),
            friction=float(model.geom_friction[geom, 0]),
            collides=bool(model.geom_contype[geom] != 0 or model.geom_conaffinity[geom] != 0),
            static=bool(static[body]),
        ))

    index = {name: body for body, name in enumerate(body_names) if name}
    entities = {}
    for entity, roots in entity_roots.items():
        roots = (roots,) if isinstance(roots, str) else tuple(roots)
        inside = np.zeros(nbody, dtype=bool)
        for root in roots:
            if root not in index:
                raise SceneError(f"entity {entity!r}: root body {root!r} is not in the model; bodies: "
                                 f"{sorted(index)}")
            if index[root] == 0:
                raise SceneError(f"entity {entity!r}: the world body cannot be an entity root")
            inside[index[root]] = True
        for body in range(1, nbody):
            inside[body] = inside[body] or inside[parent[body]]
        entities[entity] = tuple(int(body) for body in np.flatnonzero(inside))

    integrator = int(model.opt.integrator)
    return RigidScene(
        geoms=tuple(geoms),
        bodies=tuple(bodies),
        timestep=float(model.opt.timestep),
        gravity=_frozen(model.opt.gravity),
        integrator=_INTEGRATORS[integrator] if 0 <= integrator < len(_INTEGRATORS) else f"integrator{integrator}",
        nmocap=int(model.nmocap),
        na=int(model.na),
        nv=int(model.nv),
        neq=int(model.neq),
        njnt_limited=int(np.count_nonzero(np.asarray(model.jnt_limited))),
        entities=MappingProxyType(entities),
    )


def _refuse(geom: RigidGeom) -> None:
    """Raise SceneError for a geom type that is not a surface for deformable contact."""
    from neuron_sim.errors import SceneError

    if geom.type in _REFUSED:
        label = f"geom {geom.name!r}" if geom.name else f"geom {geom.geom}"
        raise SceneError(f"{label} is a {geom.type} geom: {geom.type} geoms are not used for deformable contact; "
                         "give the body a primitive collision geom")
    if geom.type not in GEOM_TYPES:
        raise SceneError(f"geom {geom.geom} has an unknown type {geom.type!r}")


def _points(points) -> np.ndarray:
    """World points as an ``(n, 3)`` float64 array; a single ``(3,)`` point becomes ``(1, 3)``."""
    from neuron_sim.errors import SceneError

    array = np.array(points, dtype=np.float64)
    if array.shape == (3,):
        array = array[None]
    if array.ndim != 2 or array.shape[1] != 3:
        raise SceneError(f"points must have shape (n, 3), got {array.shape}")
    if not np.isfinite(array).all():
        raise SceneError("points must be finite")
    return array


def _unit(vectors: np.ndarray, fallback: np.ndarray) -> np.ndarray:
    """Rows of ``vectors`` scaled to unit length; zero rows become ``fallback``."""
    norm = np.linalg.norm(vectors, axis=1, keepdims=True)
    safe = np.where(norm > 0.0, norm, 1.0)
    return np.where(norm > 0.0, vectors / safe, fallback)


def _round(q: np.ndarray, radius: float, fallback: np.ndarray):
    """Distance, closest point and normal of local points ``q`` to a sphere of ``radius`` at the origin."""
    normal = _unit(q, fallback)
    return np.linalg.norm(q, axis=1) - radius, normal * radius, normal


def _box_local(q: np.ndarray, half: np.ndarray):
    """Exact distance, closest point and normal of local points to a box with half-extents ``half``."""
    outside = (np.abs(q) > half).any(axis=1)
    clipped = np.clip(q, -half, half)
    diff = q - clipped
    gap = half - np.abs(q)
    axis = np.argmin(gap, axis=1)
    rows = np.arange(len(q))
    side = np.where(q[rows, axis] < 0.0, -1.0, 1.0)
    face = q.copy()
    face[rows, axis] = side * half[axis]
    face_normal = np.zeros_like(q)
    face_normal[rows, axis] = side
    distance = np.where(outside, np.linalg.norm(diff, axis=1), -gap[rows, axis])
    closest = np.where(outside[:, None], clipped, face)
    normal = np.where(outside[:, None], _unit(diff, np.array([0.0, 0.0, 1.0])), face_normal)
    return distance, closest, normal


def _cylinder_local(q: np.ndarray, radius: float, half: float):
    """Exact distance, closest point and normal of local points to a z-axis cylinder."""
    rho = np.hypot(q[:, 0], q[:, 1])
    radial = np.zeros_like(q)
    radial[:, :2] = q[:, :2]
    radial = _unit(radial, np.array([1.0, 0.0, 0.0]))
    sign = np.where(q[:, 2] < 0.0, -1.0, 1.0)
    outside = (rho > radius) | (np.abs(q[:, 2]) > half)
    # Outside: clamp radially and along the axis; the clamped point is the closest surface point. The offset
    # from it is built from the radial and axial excesses along their unit directions, not as q - clamped:
    # for a point on the side wall that rounding puts a hair outside, q - clamped is pure rounding noise
    # and its direction would be meaningless, while the radial excess keeps the exact wall normal.
    clamped = q.copy()
    clamped[:, :2] = np.where((rho > radius)[:, None], radial[:, :2] * radius, q[:, :2])
    clamped[:, 2] = np.clip(q[:, 2], -half, half)
    radial_excess = np.maximum(rho - radius, 0.0)
    axial_excess = np.maximum(np.abs(q[:, 2]) - half, 0.0)
    diff = radial * radial_excess[:, None]
    diff[:, 2] = sign * axial_excess
    # Inside: the nearer of the side wall and the cap.
    side_gap = radius - rho
    cap_gap = half - np.abs(q[:, 2])
    to_side = side_gap <= cap_gap
    side_point = q.copy()
    side_point[:, :2] = radial[:, :2] * radius
    cap_point = q.copy()
    cap_point[:, 2] = sign * half
    cap_normal = np.zeros_like(q)
    cap_normal[:, 2] = sign
    inner_point = np.where(to_side[:, None], side_point, cap_point)
    inner_normal = np.where(to_side[:, None], radial, cap_normal)
    distance = np.where(outside, np.linalg.norm(diff, axis=1), -np.minimum(side_gap, cap_gap))
    closest = np.where(outside[:, None], clamped, inner_point)
    normal = np.where(outside[:, None], _unit(diff, radial), inner_normal)
    return distance, closest, normal


def _ellipsoid_local(q: np.ndarray, radii: np.ndarray):
    """Scaled-sphere distance, radial projection and surface normal of local points to an ellipsoid."""
    scaled = np.linalg.norm(q / radii, axis=1)
    centre = scaled == 0.0
    shortest = int(np.argmin(radii))
    axis = np.zeros(3)
    axis[shortest] = 1.0
    safe = np.where(centre, 1.0, scaled)
    closest = np.where(centre[:, None], axis * radii[shortest], q / safe[:, None])
    distance = np.where(centre, -radii[shortest], np.linalg.norm(q, axis=1) * (1.0 - 1.0 / safe))
    normal = _unit(closest / radii**2, axis)
    return distance, closest, normal


def signed_distance(geom: RigidGeom, points) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Signed distance from world points to the surface of one geom, with the closest point and normal.

    Parameters
    ----------
    geom:
        A ``RigidGeom`` from ``scan``.
    points:
        World points ``(n, 3)`` (a single ``(3,)`` point is accepted).

    Returns
    -------
    distance:
        ``(n,)`` signed distance in metres, negative inside the geom.
    closest:
        ``(n, 3)`` closest point on the surface, world frame.
    normal:
        ``(n, 3)`` outward unit normal of the surface at ``closest``, world frame.

    The result is exact for a plane (the half-space below the plane, against its normal, is inside; the
    plane is infinite), a sphere, a capsule, a box and a cylinder. An ellipsoid uses the scaled-sphere
    approximation: the point is projected onto the surface along the ray from the centre (the ray is
    straight in the frame where the ellipsoid is a unit sphere), ``closest`` is that projection, the distance
    is the signed length to it and ``normal`` is the true surface normal there. The sign is always right
    and the value is exact on the surface and for equal radii; away from the surface of an elongated
    ellipsoid the magnitude can exceed the true distance. At a centre or axis point where the direction is
    undefined a fixed direction is chosen (+z for a sphere, +x for a capsule or cylinder axis, the shortest
    radius for an ellipsoid).

    Raises
    ------
    SceneError
        The geom is a mesh, height field or SDF geom, or the points are not finite ``(n, 3)`` values.
    """
    _refuse(geom)
    world = _points(points)
    q = (world - geom.pos) @ geom.rot
    size = np.asarray(geom.size, dtype=np.float64)
    kind = geom.type
    if kind == "plane":
        distance = q[:, 2].copy()
        closest = q.copy()
        closest[:, 2] = 0.0
        normal = np.broadcast_to(np.array([0.0, 0.0, 1.0]), q.shape)
    elif kind == "sphere":
        distance, closest, normal = _round(q, size[0], np.array([0.0, 0.0, 1.0]))
    elif kind == "capsule":
        axis = np.zeros_like(q)
        axis[:, 2] = np.clip(q[:, 2], -size[1], size[1])
        distance, closest, normal = _round(q - axis, size[0], np.array([1.0, 0.0, 0.0]))
        closest = closest + axis
    elif kind == "box":
        distance, closest, normal = _box_local(q, size)
    elif kind == "cylinder":
        distance, closest, normal = _cylinder_local(q, size[0], size[1])
    else:
        distance, closest, normal = _ellipsoid_local(q, size)
    return (np.ascontiguousarray(distance, dtype=np.float64),
            closest @ geom.rot.T + geom.pos,
            normal @ geom.rot.T)


def _count(n: int) -> int:
    """Raise SceneError when a sample count is too large for one call."""
    from neuron_sim.errors import SceneError

    if n > _MAX_SAMPLES:
        raise SceneError(f"this spacing gives about {n} surface samples (at most {_MAX_SAMPLES}); use a larger "
                         "spacing or smaller bounds")
    return n


def _zone(radius: float, theta0: float, theta1: float, spacing: float):
    """Samples of the zone of a sphere at the origin between polar angles ``theta0`` and ``theta1`` (from +z).

    Bands of equal polar angle keep the arc spacing near ``spacing`` up to the poles; each band carries its
    exact zone area, so the areas add up to the exact area of the zone.
    """
    nband = max(1, ceil(radius * (theta1 - theta0) / spacing))
    edges = np.linspace(theta0, theta1, nband + 1)
    points, areas = [], []
    for band in range(nband):
        theta = 0.5 * (edges[band] + edges[band + 1])
        ring, z = radius * np.sin(theta), radius * np.cos(theta)
        nphi = max(3, ceil(2.0 * pi * ring / spacing))
        phi = 2.0 * pi * (np.arange(nphi) + 0.5 * (band % 2)) / nphi
        points.append(np.stack([ring * np.cos(phi), ring * np.sin(phi), np.full(nphi, z)], axis=1))
        zone = 2.0 * pi * radius * radius * (np.cos(edges[band]) - np.cos(edges[band + 1]))
        areas.append(np.full(nphi, zone / nphi))
    points = np.concatenate(points)
    return points, points / radius, np.concatenate(areas)


def _tube(radius: float, z0: float, z1: float, spacing: float):
    """Samples of the side wall of a cylinder of ``radius`` around the z axis between ``z0`` and ``z1``."""
    nband = max(1, ceil((z1 - z0) / spacing))
    nphi = max(3, ceil(2.0 * pi * radius / spacing))
    z = z0 + (z1 - z0) * (np.arange(nband) + 0.5) / nband
    phi = 2.0 * pi * (np.arange(nphi)[None, :] + 0.5 * (np.arange(nband)[:, None] % 2)) / nphi
    normals = np.stack([np.cos(phi), np.sin(phi), np.zeros_like(phi)], axis=-1).reshape(-1, 3)
    points = normals * radius
    points[:, 2] = np.repeat(z, nphi)
    areas = np.full(len(points), 2.0 * pi * radius * (z1 - z0) / (nband * nphi))
    return points, normals, areas


def _disk(radius: float, z: float, up: float, spacing: float):
    """Samples of a disk of ``radius`` at height ``z`` with normal ``(0, 0, up)``; rings of exact area."""
    nring = max(1, ceil(radius / spacing))
    edges = radius * np.arange(nring + 1) / nring
    points, areas = [], []
    for ring in range(nring):
        inner, outer = edges[ring], edges[ring + 1]
        middle = sqrt(0.5 * (inner * inner + outer * outer))
        nphi = ceil(2.0 * pi * middle / spacing)
        if ring == 0 and nphi < 3:
            nphi, middle = 1, 0.0               # a small centre disk is one sample at the centre
        else:
            nphi = max(3, nphi)
        phi = 2.0 * pi * (np.arange(nphi) + 0.5 * (ring % 2)) / nphi
        points.append(np.stack([middle * np.cos(phi), middle * np.sin(phi), np.full(nphi, z)], axis=1))
        areas.append(np.full(nphi, pi * (outer * outer - inner * inner) / nphi))
    points = np.concatenate(points)
    normals = np.zeros_like(points)
    normals[:, 2] = up
    return points, normals, np.concatenate(areas)


def _box_faces(half: np.ndarray, spacing: float):
    """Cell centres of a regular grid on each of the six faces of a box with half-extents ``half``."""
    points, normals, areas = [], [], []
    for axis in range(3):
        u, v = (axis + 1) % 3, (axis + 2) % 3
        nu, nv = max(1, ceil(2.0 * half[u] / spacing)), max(1, ceil(2.0 * half[v] / spacing))
        gu = -half[u] + 2.0 * half[u] * (np.arange(nu) + 0.5) / nu
        gv = -half[v] + 2.0 * half[v] * (np.arange(nv) + 0.5) / nv
        grid_u, grid_v = (grid.ravel() for grid in np.meshgrid(gu, gv, indexing="ij"))
        for side in (-1.0, 1.0):
            face = np.zeros((nu * nv, 3))
            face[:, u], face[:, v], face[:, axis] = grid_u, grid_v, side * half[axis]
            normal = np.zeros((nu * nv, 3))
            normal[:, axis] = side
            points.append(face)
            normals.append(normal)
            areas.append(np.full(nu * nv, 4.0 * half[u] * half[v] / (nu * nv)))
    return np.concatenate(points), np.concatenate(normals), np.concatenate(areas)


def _plane_in_box(geom: RigidGeom, spacing: float, bounds):
    """Grid cells of the plane whose centres lie in the world box ``bounds``; world frame."""
    from neuron_sim.errors import SceneError

    if bounds is None:
        label = f"plane {geom.name!r}" if geom.name else f"plane geom {geom.geom}"
        raise SceneError(f"{label} is infinite: sample_geom needs bounds=(lower, upper) for a plane")
    try:
        lower, upper = (np.array(corner, dtype=np.float64) for corner in bounds)
    except (TypeError, ValueError):
        raise SceneError(f"bounds must be (lower, upper), two points of 3 values, got {bounds!r}") from None
    if lower.shape != (3,) or upper.shape != (3,) or not (np.isfinite(lower).all() and np.isfinite(upper).all()):
        raise SceneError(f"bounds must be (lower, upper), two finite points of 3 values, got {bounds!r}")
    if not (lower < upper).all():
        raise SceneError(f"bounds must have lower < upper on every axis, got {lower} and {upper}")
    corners = np.stack(np.meshgrid(*zip(lower, upper, strict=True), indexing="ij"), axis=-1).reshape(-1, 3)
    across = (corners - geom.pos) @ geom.rot[:, :2]
    low, high = across.min(axis=0), across.max(axis=0)
    cells = np.maximum(1, np.ceil((high - low) / spacing)).astype(np.int64)
    _count(int(cells[0] * cells[1]))
    step = (high - low) / cells
    gu = low[0] + step[0] * (np.arange(cells[0]) + 0.5)
    gv = low[1] + step[1] * (np.arange(cells[1]) + 0.5)
    grid_u, grid_v = (grid.ravel() for grid in np.meshgrid(gu, gv, indexing="ij"))
    points = geom.pos + grid_u[:, None] * geom.rot[:, 0] + grid_v[:, None] * geom.rot[:, 1]
    slack = 1e-12 * max(1.0, float(np.abs(np.concatenate([lower, upper])).max()))
    keep = ((points >= lower - slack) & (points <= upper + slack)).all(axis=1)
    points = points[keep]
    normals = np.repeat(geom.rot[:, 2][None], len(points), axis=0)
    return points, normals, np.full(len(points), float(step[0] * step[1]))


def sample_geom(geom: RigidGeom, spacing: float, *, bounds=None) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Cover the surface of one geom with points about ``spacing`` apart.

    Parameters
    ----------
    geom:
        A ``RigidGeom`` from ``scan``.
    spacing:
        Target distance between neighbouring samples, metres.
    bounds:
        ``(lower, upper)`` world corners of an axis-aligned box. Required for a plane, which is sampled
        where it crosses the box (cells of a regular grid in the plane whose centres lie in the box). Not
        used for other types, whose whole surface is sampled.

    Returns
    -------
    points:
        ``(n, 3)`` world points on the surface.
    normals:
        ``(n, 3)`` outward unit normals at the points, world frame.
    areas:
        ``(n,)`` surface area each point stands for, m^2. For a sphere, capsule, box and cylinder the areas
        add up to the exact surface area (bands of exact zone area on round parts, regular grids on flat
        faces). For an ellipsoid they add up to the area to within the sampling error, which shrinks with
        ``spacing``; for a plane to the area of its cut through the box to within about one cell row along
        the edge of the cut.

    Raises
    ------
    SceneError
        The geom is a mesh, height field or SDF geom; ``spacing`` is not a positive finite number; a plane
        has no valid ``bounds``; or the spacing would give more than about four million samples.
    """
    from neuron_sim.errors import SceneError

    _refuse(geom)
    try:
        spacing = float(spacing)
    except (TypeError, ValueError):
        raise SceneError(f"spacing must be a positive number, got {spacing!r}") from None
    if not (np.isfinite(spacing) and spacing > 0.0):
        raise SceneError(f"spacing must be a positive finite number, got {spacing!r}")
    kind = geom.type
    if kind == "plane":
        return _plane_in_box(geom, spacing, bounds)
    size = np.asarray(geom.size, dtype=np.float64)
    radius = float(size[0])
    if kind == "sphere":
        _count(ceil(8.0 * pi * radius * radius / spacing**2) + 8)
        points, normals, areas = _zone(radius, 0.0, pi, spacing)
    elif kind == "capsule":
        half = float(size[1])
        _count(ceil(4.0 * pi * radius * (2.0 * radius + 2.0 * half) / spacing**2) + 16)
        top = _zone(radius, 0.0, 0.5 * pi, spacing)
        bottom = _zone(radius, 0.5 * pi, pi, spacing)
        side = _tube(radius, -half, half, spacing)
        points = np.concatenate([top[0] + [0.0, 0.0, half], bottom[0] - [0.0, 0.0, half], side[0]])
        normals = np.concatenate([top[1], bottom[1], side[1]])
        areas = np.concatenate([top[2], bottom[2], side[2]])
    elif kind == "cylinder":
        half = float(size[1])
        _count(ceil(4.0 * pi * radius * (radius + 2.0 * half) / spacing**2) + 16)
        side = _tube(radius, -half, half, spacing)
        top = _disk(radius, half, 1.0, spacing)
        bottom = _disk(radius, -half, -1.0, spacing)
        points = np.concatenate([side[0], top[0], bottom[0]])
        normals = np.concatenate([side[1], top[1], bottom[1]])
        areas = np.concatenate([side[2], top[2], bottom[2]])
    elif kind == "box":
        cells = [max(1, ceil(2.0 * h / spacing)) for h in size]
        _count(2 * (cells[0] * cells[1] + cells[1] * cells[2] + cells[2] * cells[0]))
        points, normals, areas = _box_faces(size, spacing)
    else:
        # Ellipsoid: sample the unit sphere finely enough that the longest radius keeps the spacing, then
        # stretch. A patch of the unit sphere with normal n maps to area prod(radii) * |n / radii| times its own.
        unit_spacing = spacing / float(size.max())
        _count(ceil(8.0 * pi / unit_spacing**2) + 8)
        unit, _, unit_areas = _zone(1.0, 0.0, pi, unit_spacing)
        stretch = unit / size
        scale = np.linalg.norm(stretch, axis=1)
        points = unit * size
        normals = stretch / scale[:, None]
        areas = unit_areas * float(np.prod(size)) * scale
    return points @ geom.rot.T + geom.pos, normals @ geom.rot.T, areas


def _rotation(quat) -> np.ndarray:
    """The ``(3, 3)`` rotation matrix of a quaternion (w, x, y, z); the quaternion is normalised first."""
    w, x, y, z = np.asarray(quat, dtype=np.float64) / np.linalg.norm(quat)
    return np.array([
        [1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - w * z), 2.0 * (x * z + w * y)],
        [2.0 * (x * y + w * z), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - w * x)],
        [2.0 * (x * z - w * y), 2.0 * (y * z + w * x), 1.0 - 2.0 * (x * x + y * y)],
    ])


def to_body_frame(body: RigidBody, points) -> np.ndarray:
    """World points ``(n, 3)`` in the frame of ``body`` at its initial pose (``xpos``, ``xquat``).

    The inverse is ``world = R @ local + xpos`` with ``R`` the rotation of ``xquat``. A single ``(3,)`` point
    is accepted and returned as ``(1, 3)``.

    Parameters
    ----------
    body : RigidBody
        The body, at the initial pose of the scan.
    points : array_like, shape (n, 3) or (3,)
        World points, metres.

    Returns
    -------
    numpy.ndarray
        ``(n, 3)`` float64 points in the body frame.

    Raises
    ------
    SceneError
        The points are not finite ``(n, 3)`` values.
    """
    world = _points(points)
    return (world - body.xpos) @ _rotation(body.xquat)
