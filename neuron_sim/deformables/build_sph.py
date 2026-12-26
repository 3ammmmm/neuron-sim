"""SPH builder: every ``add_deformable("sph", ...)`` body of a scene as one weakly compressible liquid.

The bodies of a scene share one ``ns.sph.Config`` and one snapshot; each body owns a contiguous slice of the
particle axis, in the order the bodies were added. Nothing here changes the SPH step: the builder only fills
the inputs the base step (or the sph-rigid link) already takes.

Particles
    A shape or a closed surface mesh is filled with particles (``samplers.sample_particles``, grid or
    Poisson-disk) at the spacing ``resolution`` (metres, world frame). Without a resolution the spacing is a
    tenth of the shortest side of the body's scaled bounding box. Each particle stands for the volume the
    sampler gives it (``spacing**3`` on the grid), so its mass is ``rest_density x spacing**3`` on the grid.
    A body can also start from given points (``Scene.add_deformable(points=...)``, such as the particle sets
    of ``ns.usd.particles``), used as they are (``samplers.point_particles``): each stands for ``spacing**3``
    with the spacing from ``resolution``, the source, or the median nearest distance between the points.
    ``external_force = mass x gravity`` (gravity reaches SPH only through this force), ``dt`` is the model
    timestep, ``material_params[..., 0]`` the rest density and ``[..., 1]`` the stiffness of each particle's
    material, ``material_id`` the index of its body.

Support
    One support radius per scene: ``h = smoothing x spacing`` (option ``smoothing``, default 2.0, must be
    above 1), with the largest particle spacing of the scene when the bodies differ. ``cell_size = h`` and
    the cell grid starts at the lower corner of the domain. The pair capacity is ``min(npair, k x
    nparticle)`` with ``k = 64`` pairs per particle, raised when the support holds more neighbours than that
    (``1.5 x 2 pi / 3 x (h / smallest spacing)**3``).

Container and boundary samples
    The domain is the union of the bodies' ``domain=`` boxes; when no body gives one, the box around all
    particles grown on every side by the larger of half its extent and four support radii. Every particle
    must lie inside it. Boundary samples are explicit SPH inputs:

    - ``walls="box"`` (default): the five faces of the domain box (the +z face is open), a regular grid of
      samples about one spacing apart on each face; ``walls="none"``: no box;
    - the parts of the static colliding geoms and world planes of the scene that lie inside the domain
      (``rigid_surfaces.sample_geom`` at the particle spacing). A static sample within half a spacing of a
      sample already taken (a floor plane on the box floor) is dropped. Mesh, height-field and SDF geoms
      are not boundaries: they are skipped with a warning.

    A sample stands for a wall layer one spacing thick: its mass is ``rest_density x area x spacing``
    (``rest_density x spacing**3`` on a square grid), with the largest rest density of the scene. These
    static samples belong to wall 0, which is at rest. Boundary pairs list every (particle, sample) pair
    once, so they never need to be rebuilt when the particles move; the step keeps the pairs within the
    support. Their number is ``nparticle x nboundary`` per environment: above one million a warning says
    so (every step tests each pair).

Device size limit
    On the simulator and trainium the SPH step kernel keeps the whole state of one environment in one SBUF
    partition of 212,984 bytes: the particles, every particle pair (``nparticle x (nparticle - 1) / 2``)
    and every boundary pair. ``_device_need`` replays the tile allocations of that kernel and returns the
    bytes its build counts (and refuses above the partition) and its instruction count. When a coupled scene
    passes the partition or ``_INSTRUCTION_LIMIT``, the build raises SceneError with the numbers instead of
    letting the kernel build fail later. The bytes grow with particles cubed (one density tile per particle pair) and
    with particles x boundary samples: at most 32 particles fit on the simulator and 31 on trainium without
    boundary samples, and about a dozen in a small box container (13 and 12 with 66 boundary samples). A
    larger uncoupled scene takes the cell-sorted path below instead of being refused.

Cell-sorted path (a scene too large for the all-pairs step)
    With the option ``step=None`` (default), ``_path`` picks the step by size (docs/design/device-scene-size.md,
    sections 5.10 to 5.12: the SPH data contract and reference model, the stage kernels, the path by size):

    - simulator and trainium: today's all-pairs step when ``_device_need`` fits the partition and the
      instruction limit, exactly as before (same Config, kernels and numbers); otherwise the cell-sorted step;
    - cpu: today's step unless its state needs more than ``_HOST_PAIR_BYTES`` (256 MiB) per environment
      (``_pair_state_bytes``, the exact field count), then the cell-sorted step with a warning that says what
      changes (``_warn_host_switch``). The bound depends on the real dtype: about 2,800 particles in float32 and
      about 2,200 in float64 with no boundary samples, fewer with them;
    - coupled bodies (``couple=``) always keep today's step: the sph-rigid link moves and reads the boundary
      samples of the all-pairs step. A coupled scene that does not fit a device is refused, as before.

    ``step="all-pairs"`` keeps today's step at any size (a scene that does not fit a device is refused, with the
    numbers); ``step="cell-sorted"`` takes the cell-sorted step at any size (refused with ``couple=``). Every
    body of a scene gives the same ``step``.

    The cell-sorted step (``ns.sph.SortedConfig``, ``step_sph_sorted``) turns every boundary sample into a
    boundary particle (so the ``nparticle x nboundary`` pair list goes away), sorts the slots by cell on a grid
    that covers the domain box with cells as wide as the list radius ``support + _SORTED_SKIN x spacing``,
    and keeps for each fluid particle a padded list of ``sph_sorted_step.static.neighbor_width`` neighbours
    (``_sorted_dimensions``). On the simulator and trainium it runs the wide kernels of ``sph_wide_step``, one
    environment over the 128 partitions of a launch. ``_check_sorted_fit`` refuses a scene whose wide kernels
    need more than one partition (``_wide_need``, the bytes those kernels count while they are built), or whose
    ``nenv`` environments do not fit the HBM of one NeuronCore
    (``_HBM_BYTES``, estimated; ``_sorted_bytes`` per environment plus the kernels' scratch tables), or whose
    cells or slots leave the float32-exact range. The message gives the sizes, the bytes and how many
    environments fit. ``_sorted_sources`` widens the kernels' candidate blocks per target block when the initial
    state needs more than half their default.

Coupling with rigid bodies (``couple=``)
    ``couple=None`` (default) on every SPH body: the base SPH step (``ns.sph.Options``) with the static
    samples above. ``couple="all"`` or entity names: the sph-rigid link (``ns.coupling.Link("sph",
    "rigid")``). The static samples stay on wall 0, owned by the world body; every selected moving body
    gets one wall of its own, with samples on its colliding primitive geoms (whole surfaces) stored relative
    to its centre of mass in the body frame at the initial pose. The link moves these samples with the
    body and returns the fluid forces to it. The link needs, and the builder checks before anything else:
    the Euler integrator; no constraints (no possible contact between rigid geoms, no equality constraint,
    no joint or tendon limit, no friction loss); every body a direct child of the world (no joints between
    bodies); no mocap body (the cameras of a Scene are mocap bodies, so a coupled scene has no camera);
    principal inertia axes aligned with every body frame; at least one degree of freedom. Mixing coupled
    and uncoupled SPH bodies is refused: they share one fluid.

Views
    Each body's handle reads ``pos`` and ``vel`` of ``sim.solver("sph")`` (``sim.solver("coupling")``
    when coupled) at its slice and writes them back with the solver's ``write``.
"""

import itertools
import math
import warnings
from types import MappingProxyType

import numpy as np

from neuron_sim.deformables import materials, rigid_surfaces, samplers, shapes
from neuron_sim.deformables.bodies import Built, SliceView, check_devices
from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="build_sph",
    summary="Builds the SPH configuration, snapshot, container samples and sph-rigid link of the SPH bodies "
            "of a scene.",
    reference=(),
    kernel=(),
    static=(),
    host=("KIND", "MATERIALS", "OPTIONS", "SOURCES", "make_geometry", "numerics", "build"),
    device_entry=None,
    status="reference",
    internal=False,
)

KIND = "sph"
"""The deformable kind this module builds."""

MATERIALS = (materials.SphLiquid,)
"""Accepted material classes; the first is the default."""

OPTIONS = MappingProxyType({"walls": "box", "smoothing": 2.0, "step": None})
"""Keywords of ``add_deformable("sph", ...)`` and their defaults: ``walls`` (``"box"`` or ``"none"``),
``smoothing`` (support radius over particle spacing, above 1) and ``step`` (``None``: the build picks the SPH
step by size, ``_path``; ``"all-pairs"`` or ``"cell-sorted"``: that step)."""

SOURCES = ("shape", "mesh", "points")
"""Accepted sources: a solid shape, a closed surface mesh, or particle positions (``('points', (points,
spacing))``, from ``Scene.add_deformable(points=...)``)."""

_WALLS = ("box", "none")
_STEPS = (None, "all-pairs", "cell-sorted")   # the ``step`` option; the names equal _ALL_PAIRS and _SORTED
_DIVISIONS = 10                       # default spacing = shortest scaled side / _DIVISIONS
_PAIRS_PER_PARTICLE = 64              # least pair capacity per particle
_PAIR_WARNING = 1_000_000             # boundary pairs per environment above which build warns
_PAIR_LIMIT = int(np.iinfo(np.int32).max)
_PARTITION_BYTES = 212_984            # one SBUF partition; equals runtime.conv.CAPACITY, which imports nki
# Compute instructions of one SPH step kernel above which the build refuses. The kernel is unrolled per particle
# pair at build time (the density selection sum alone is about 2 c^2 instructions for c pair slots). No device
# limit is measured yet; at about 420 ns per Vector instruction (docs/design/matrix-engine-solver.md) this is
# about 0.4 s per step. Every scene that fits the partition today needs fewer (at most about 540,000), so the
# limit only binds once the kernels need less memory.
_INSTRUCTION_LIMIT = 1_000_000
_STATIC_WALL = 0                      # wall of the static samples, owned by the world body
_LINK_NEEDS = ("the Euler integrator; no constraints (no possible contact between rigid geoms, no equality "
               "constraint, no joint or tendon limit, no friction loss); every body a direct child of the "
               "world (no joints between bodies); no mocap body (scene cameras are mocap bodies); principal "
               "inertia axes aligned with each body frame; at least one degree of freedom")


# --------------------------------------------------------------------------------------------- helpers

def _error(message):
    from neuron_sim.errors import SceneError

    return SceneError(message)


def _names(group):
    return ", ".join(repr(body.name) for body in group)


def _settings(options, what):
    """The checked ``(walls, smoothing, step)`` of a body's options, defaults filled in."""
    merged = dict(OPTIONS)
    merged.update(options or {})
    unknown = sorted(set(merged) - set(OPTIONS))
    if unknown:
        raise _error(f"{what}: unknown sph option(s) {unknown}; valid: {', '.join(OPTIONS)}")
    walls = merged["walls"]
    if walls not in _WALLS:
        raise _error(f"{what}: walls must be 'box' (the domain box, open at the top) or 'none', got {walls!r}")
    smoothing = merged["smoothing"]
    try:
        value = float(smoothing)
    except (TypeError, ValueError):
        raise _error(f"{what}: smoothing must be a number, got {smoothing!r}") from None
    if isinstance(smoothing, bool) or not math.isfinite(value) or value <= 1.0:
        raise _error(f"{what}: smoothing must be a finite number above 1 (the support radius is smoothing x "
                     f"spacing; 2 is usual), got {smoothing!r}")
    step = merged["step"]
    if not (step is None or isinstance(step, str)) or step not in _STEPS:
        raise _error(f"{what}: step must be None (the build picks the SPH step by size), 'all-pairs' or "
                     f"'cell-sorted', got {step!r}")
    return walls, value, step


def _resolution(shape, placement, resolution):
    """World particle spacing: the given one, or the shortest scaled side of the bounds / _DIVISIONS."""
    if resolution is None:
        lower, upper = (np.asarray(bound, dtype=np.float64).reshape(3) for bound in shape.bounds())
        side = float(np.min((upper - lower) * np.abs(np.asarray(placement.scale, dtype=np.float64))))
        if not math.isfinite(side) or side <= 0:
            raise _error(f"cannot derive a default resolution from a {type(shape).__name__} with bounds "
                         f"{lower.tolist()}, {upper.tolist()}; pass resolution=")
        return side / _DIVISIONS
    try:
        value = float(resolution)
    except (TypeError, ValueError):
        raise _error(f"resolution must be a particle spacing in metres, got {resolution!r}") from None
    if isinstance(resolution, bool) or not math.isfinite(value) or value <= 0:
        raise _error(f"resolution must be a finite positive particle spacing in metres, got {resolution!r}")
    return value


def _box_walls(lower, upper, spacing):
    """Samples on the five faces of the box (the +z face is open): points (n, 3) and areas (n,)."""
    points, areas = [], []
    extent = upper - lower
    for axis in range(3):
        u, v = (axis + 1) % 3, (axis + 2) % 3
        counts = [max(1, math.ceil(float(extent[k]) / spacing - 1e-9)) for k in (u, v)]
        steps = [float(extent[k]) / count for k, count in zip((u, v), counts, strict=True)]
        grid_u, grid_v = np.meshgrid(lower[u] + steps[0] * (np.arange(counts[0]) + 0.5),
                                     lower[v] + steps[1] * (np.arange(counts[1]) + 0.5), indexing="ij")
        sides = (lower[axis],) if axis == 2 else (lower[axis], upper[axis])
        for side in sides:
            face = np.empty((grid_u.size, 3))
            face[:, axis] = side
            face[:, u] = grid_u.ravel()
            face[:, v] = grid_v.ravel()
            points.append(face)
            areas.append(np.full(grid_u.size, steps[0] * steps[1]))
    return np.concatenate(points), np.concatenate(areas)


def _far_from(points, taken, radius):
    """Bool (n,): the rows of ``points`` with no row of ``taken`` closer than ``radius``."""
    keep = np.ones(len(points), dtype=bool)
    if not len(points) or not len(taken):
        return keep
    cells_taken = np.floor(taken / radius).astype(np.int64)
    cells = np.floor(points / radius).astype(np.int64)
    low = np.minimum(cells_taken.min(axis=0), cells.min(axis=0)) - 1
    dims = np.maximum(cells_taken.max(axis=0), cells.max(axis=0)) + 2 - low
    limit = radius * radius
    if math.prod(int(size) for size in dims) >= 2**62:
        for start in range(0, len(points), 1024):
            chunk = points[start:start + 1024]
            nearest = np.min(np.sum((chunk[:, None] - taken[None]) ** 2, axis=-1), axis=1)
            keep[start:start + 1024] = nearest >= limit
        return keep
    dims = tuple(int(size) for size in dims)
    keys = np.ravel_multi_index(tuple((cells_taken - low).T), dims)
    order = np.argsort(keys, kind="stable")
    sorted_keys = keys[order]
    for offset in itertools.product((-1, 0, 1), repeat=3):
        probe = np.ravel_multi_index(tuple((cells - low + np.asarray(offset)).T), dims)
        left = np.searchsorted(sorted_keys, probe, side="left")
        right = np.searchsorted(sorted_keys, probe, side="right")
        for depth in range(int((right - left).max(initial=0))):
            slot = left + depth
            present = slot < right
            other = taken[order[np.minimum(slot, len(order) - 1)]]
            keep &= ~(present & (np.sum((other - points) ** 2, axis=1) < limit))
    return keep


def _inside(points, lower, upper):
    slack = 1e-9 * max(1.0, float(np.abs(np.concatenate([lower, upper])).max()))
    return np.all((points >= lower - slack) & (points <= upper + slack), axis=1)


def _geom_label(geom):
    return f"geom {geom.name!r}" if geom.name else f"geom {geom.geom}"


# --------------------------------------------------------------------------------------------- checks

def _check_bodies(group, context):
    """Kind, material, device, geometry and refused arguments of every body."""
    for body in group:
        what = f"sph body {body.name!r}"
        if body.kind != KIND:
            raise _error(f"{what}: build_sph builds sph bodies, got kind {body.kind!r}")
        material = body.material
        if not isinstance(material, MATERIALS):
            names = ", ".join(kind.__name__ for kind in MATERIALS)
            raise _error(f"{what}: the material must be {names}, got {type(material).__name__}; a material of "
                         f"kind {getattr(material, 'kind', '?')!r} belongs to add_deformable"
                         f"({getattr(material, 'kind', '?')!r}, ...)")
        check_devices((body,), context, hint="Build the scene on one of those devices.")
        if not isinstance(body.geometry, samplers.Particles):
            raise _error(f"{what}: the geometry must be particles (samplers.Particles), got "
                         f"{type(body.geometry).__name__}")
        if np.any(body.pin):
            raise _error(f"{what}: particles cannot be pinned; use a rigid body and couple=")
        if body.attach:
            raise _error(f"{what}: sph particles are not attached to rigid bodies; use couple= so that rigid "
                         "bodies push and are pushed by the liquid")
        _settings(body.options, what)


def _shared(group):
    """(walls, smoothing, viscosity, step) that every body agrees on."""
    settings = {body.name: _settings(body.options, f"sph body {body.name!r}") for body in group}
    for index, label in ((0, "walls"), (1, "smoothing"), (2, "step")):
        values = {name: value[index] for name, value in settings.items()}
        if len(set(values.values())) > 1:
            raise _error(f"sph bodies {_names(group)} disagree on {label} ({values}); the sph bodies of a scene "
                         f"share one fluid: give every sph body the same {label}=")
    viscosity = {body.name: body.material.viscosity for body in group}
    if len(set(viscosity.values())) > 1:
        raise _error(f"sph bodies {_names(group)} disagree on the viscosity ({viscosity} Pa s); the SPH step has "
                     "one viscosity per scene: give every SphLiquid the same viscosity")
    walls, smoothing, step = settings[group[0].name]
    return walls, smoothing, float(group[0].material.viscosity), step


def _selection(group):
    """None (standalone), 'all' or the union of the entity names the bodies couple with."""
    couples = [body.couple for body in group]
    if all(couple is None for couple in couples):
        return None
    if any(couple is None for couple in couples):
        loose = [body for body in group if body.couple is None]
        raise _error(f"sph bodies {_names(loose)} do not couple while other sph bodies do; the sph bodies of a "
                     "scene share one fluid, so pass the same couple= to every sph body (or None to all)")
    if any(couple == "all" for couple in couples):
        return "all"
    return tuple(dict.fromkeys(name for couple in couples for name in couple))


def _link_problems(context):
    """What keeps the sph-rigid link from running this model, in plain words (empty when nothing)."""
    from neuron_sim.runtime import plan
    from neuron_sim.types import DisableBit

    model = context.mjmodel
    problems = []

    def named(ids):
        labels = [context.rigid.bodies[int(body)].name or f"body {int(body)}" for body in ids]
        return ", ".join(map(repr, labels[:8])) + (" ..." if len(labels) > 8 else "")

    if context.integrator != "euler":
        problems.append(f"the integrator is {context.integrator!r}, not 'euler'")
    flags = int(model.opt.disableflags)
    if not flags & DisableBit.CONSTRAINT:
        listed = len(problems)
        if not flags & DisableBit.CONTACT and plan._collision_possible(model):
            problems.append("rigid geoms can touch each other (contacts are constraints): disable contacts "
                            "(MJCF <option><flag contact=\"disable\"/></option>) or give the touching geoms "
                            "contype=0 and conaffinity=0")
        if not flags & DisableBit.EQUALITY and int(model.neq) > 0:
            problems.append(f"{int(model.neq)} equality constraint(s)")
        limited = int(np.count_nonzero(np.asarray(model.jnt_limited)))
        limited += int(np.count_nonzero(np.asarray(model.tendon_limited))) if int(model.ntendon) else 0
        if not flags & DisableBit.LIMIT and limited:
            problems.append(f"{limited} joint or tendon limit(s)")
        friction = bool(np.any(np.asarray(model.dof_frictionloss) > 0))
        friction |= bool(int(model.ntendon) and np.any(np.asarray(model.tendon_frictionloss) > 0))
        if not flags & DisableBit.FRICTIONLOSS and friction:
            problems.append("joint or tendon friction loss")
        if len(problems) == listed and plan._constraint_slots(model, missing_solve=False)[1]:
            problems.append("constraints")
    if int(model.nv) == 0:
        problems.append("no degree of freedom")
    parent = np.asarray(model.body_parentid)
    nested = np.flatnonzero(parent[1:] != 0) + 1
    if nested.size:
        problems.append(f"bodies {named(nested)} are not a direct child of the world (joined to another body)")
    if int(model.nmocap):
        mocap = np.flatnonzero(np.asarray(model.body_mocapid) >= 0)
        problems.append(f"mocap bodies {named(mocap)} (scene cameras are mocap bodies: build a coupled scene "
                        "without cameras)")
    turned = np.flatnonzero(np.any(np.asarray(model.body_iquat)[:, 1:] != 0, axis=1))
    if turned.size:
        problems.append(f"bodies {named(turned)} have principal inertia axes turned from the body frame")
    return problems


def _check_link(group, context):
    problems = _link_problems(context)
    if problems:
        raise _error(f"sph bodies {_names(group)}: couple= runs the sph-rigid link, which needs {_LINK_NEEDS}. "
                     f"This scene has: {'; '.join(problems)}. Change the scene, or use couple=None so that the "
                     "liquid meets only the static geometry and the domain walls.")


# --------------------------------------------------------------------------------------------- layout

def _domain(group, support):
    """The world box of the container and the cell grid, checked against every particle."""
    given = [body.domain for body in group if body.domain is not None]
    if given:
        lower = np.min([corner for corner, _ in given], axis=0)
        upper = np.max([corner for _, corner in given], axis=0)
    else:
        points = np.concatenate([np.asarray(body.geometry.points) for body in group])
        half = 0.5 * max(body.geometry.spacing for body in group)
        low, high = points.min(axis=0) - half, points.max(axis=0) + half
        margin = np.maximum(0.5 * (high - low), 4.0 * support)
        lower, upper = low - margin, high + margin
    for body in group:
        points = np.asarray(body.geometry.points)
        if np.any(points <= lower) or np.any(points >= upper):
            raise _error(f"sph body {body.name!r}: some particles lie outside the domain {lower.tolist()} to "
                         f"{upper.tolist()}; pass a domain=((lower x, y, z), (upper x, y, z)) that holds the body")
    return lower.astype(np.float64), upper.astype(np.float64)


def _static_samples(context, walls, lower, upper, spacing):
    """World points (n, 3) and areas (n,) of the box walls and of the static geometry inside the domain."""
    points, areas = (_box_walls(lower, upper, spacing) if walls == "box"
                     else (np.zeros((0, 3)), np.zeros(0)))
    rbound = getattr(context.mjmodel, "geom_rbound", None)
    for geom in context.rigid.static_geoms():
        if geom.type != "plane":
            reach = math.inf if rbound is None else float(rbound[geom.geom])
            gap = np.linalg.norm(np.maximum(0.0, np.maximum(lower - geom.pos, geom.pos - upper)))
            if gap > reach:
                continue
        if geom.type in ("mesh", "hfield", "sdf"):
            warnings.warn(f"sph: static {geom.type} {_geom_label(geom)} is not a boundary for the liquid (only "
                          "primitive geoms are sampled); the liquid passes through it", stacklevel=3)
            continue
        found, _, found_areas = rigid_surfaces.sample_geom(geom, spacing, bounds=(lower, upper))
        kept = _inside(found, lower, upper)
        found, found_areas = found[kept], found_areas[kept]
        kept = _far_from(found, points, 0.5 * spacing)
        points = np.concatenate([points, found[kept]])
        areas = np.concatenate([areas, found_areas[kept]])
    return points, areas


def _moving_samples(group, context, selection, spacing):
    """Per moving body of the selection: (body record, world points (n, 3), areas (n,), COM-local points)."""
    chosen = [geom for geom in context.rigid.geoms_of(selection) if not geom.static]
    walls = []
    for body_id in sorted({geom.body for geom in chosen}):
        record = context.rigid.bodies[body_id]
        found, found_areas = [], []
        for geom in (geom for geom in chosen if geom.body == body_id):
            if geom.type in ("mesh", "hfield", "sdf", "plane"):
                raise _error(f"sph bodies {_names(group)}: {_geom_label(geom)} of rigid body "
                             f"{record.name or body_id!r} is a {geom.type} geom; the liquid meets coupled bodies "
                             "through samples on primitive geoms (sphere, capsule, ellipsoid, cylinder, box): "
                             "give the body a primitive collision geom")
            points, _, areas = rigid_surfaces.sample_geom(geom, spacing)
            found.append(points)
            found_areas.append(areas)
        points = np.concatenate(found)
        local = rigid_surfaces.to_body_frame(record, points) - np.asarray(record.ipos)
        walls.append((record, points, np.concatenate(found_areas), local))
    if not walls:
        raise _error(f"sph bodies {_names(group)}: couple={selection!r} selects no moving rigid body with a "
                     "colliding geom; name entities with free bodies, or use couple=None")
    return walls


def _rotation(quat):
    w, x, y, z = np.asarray(quat, dtype=np.float64) / np.linalg.norm(quat)
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
                     [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
                     [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]])


# --------------------------------------------------------------------------------------------- device fit

class _Slots:
    """Host replay of the SBUF accounting of ``runtime.conv.Context`` for one environment (G = 1).

    ``Context.temp`` reuses a released slot only for a later tile of the same shape and dtype, and
    ``Context.slot_bytes`` adds up every slot it ever made. So the number of slots of one (rows, width, dtype)
    is the most tiles of that kind live at once, and the bytes are the sum over kinds. ``temp`` and ``release``
    take the same arguments as the kernel's calls; ``instructions`` counts the compute instructions the kernel
    emits (every ``issue`` and ``binary`` is one, ``select`` two).
    """

    def __init__(self):
        self.live, self.peak, self.instructions = {}, {}, 0

    def temp(self, rows, width, kind="f", count=1):
        key = (rows, width, kind)
        live = self.live.get(key, 0) + count
        self.live[key] = live
        self.peak[key] = max(self.peak.get(key, 0), live)
        return key

    def release(self, *tiles):
        for tile in tiles:
            self.live[tile] -= 1

    def binary(self, shape, count=1):
        self.instructions += count
        return self.temp(*shape, count=count)

    def select(self, shape):
        self.instructions += 2
        return self.temp(*shape)

    def ops(self, count):
        self.instructions += count

    def repeat(self, count, body):
        """Run ``body`` once for a loop of ``count`` equal iterations that release what they make."""
        if count < 1:
            return
        before = self.instructions
        body()
        self.instructions += (count - 1) * (self.instructions - before)

    @property
    def bytes(self):
        return 4 * sum(rows * width * count for (rows, width, _), count in self.peak.items())

    # the shared emitters (primitives.vector_math, prim_recip, prim_rsqrt), as the kernels call them

    def dot3(self, rows):
        result = self.temp(rows, 1)
        self.ops(1)
        for _ in range(2):
            self.release(self.binary((rows, 1)))
            self.ops(1)
        return result

    def scale3(self, rows):
        self.ops(3)
        return self.temp(rows, 3)

    def cross(self, rows):
        result = self.temp(rows, 3)
        for _ in range(3):
            self.ops(1)
            self.release(self.binary((rows, 1)))
            self.ops(1)
        return result

    def recip(self, shape, steps=0):
        magnitude = self.binary(shape)
        mask = self.binary(shape)
        self.release(self.binary(shape))
        self.ops(1)
        self.release(magnitude)
        return self._refined(shape, mask, steps, 3)

    def rsqrt(self, shape, steps=2):
        mask = self.binary(shape)
        self.release(self.binary(shape))
        self.ops(1)
        return self._refined(shape, mask, steps, 4)

    def _refined(self, shape, mask, steps, per_step):
        safe = self.select(shape)
        value = self.binary(shape)
        for _ in range(steps):
            self.release(self.binary(shape))
            self.ops(per_step - 1)
        self.release(safe)
        result = self.binary(shape)
        self.ops(1)
        self.release(value, mask)
        return result

    def div(self, shape):
        magnitude = self.binary(shape)
        subnormal = self.binary(shape)
        self.release(magnitude)
        large = self.binary(shape)
        scale = self.select(shape)
        self.release(large, subnormal)
        denominator, numerator = self.binary(shape), self.binary(shape)
        self.release(scale)
        inverse = self.recip(shape)
        self.release(denominator)
        result = self.binary(shape)
        self.release(numerator, inverse)
        return result

    def accumulate(self, shape, count):
        """``sph_density._accumulate`` over ``count`` live terms of ``shape``: selection by repeated minimum."""
        density = self.binary(shape)
        if count >= 2:                                       # the first comparison holds two more tiles
            swap = self.binary(shape)
            self.select(shape)
            self.release(shape + ("f",), swap)               # the old least and the swap; the smaller one stays
            self.ops(-3)
        self.live[shape + ("f",)] -= count                  # every term is released by the sum
        self.ops(2 * count * (count - 1) + count)            # 4 per comparison, 1 sum per term
        return density


def _sph_gather(t, rows, packed, sources):
    """``sph_viscosity._gather``: one ``(rows, width)`` tile, matched over the ``sources`` packed rows."""
    gathered = t.temp(rows, packed)
    t.ops(1)
    t.release(t.temp(1, 1, "i"), t.temp(rows, 1, "i"))
    t.ops(3 * sources)
    return gathered


def _sph_force_accumulate(t, n, c):
    """``sph_force_accumulate.emit`` into ``n`` particle rows from ``c`` pair slots."""
    tiles = t.temp(n, 1, "i"), t.temp(n, 1, "i"), t.temp(n, 3)
    t.ops(n + 2 + 12 * c)
    t.release(*tiles)


def _sph_cache(t, n, pp):
    """``sph_neighbor_cache.emit`` (with ``_update``, ``_old_keys`` and ``_contains``)."""
    zero, active, finite = (t.binary((n, 1)) for _ in range(3))
    t.ops(2)
    t.release(finite, zero)
    changes = t.binary((1, 1))                             # _update: _different(support, ref_h)
    t.release(t.binary((1, 1)))
    t.ops(1)
    resized = t.binary((1, 1))                             # _different(skin, ref_skin)
    t.release(t.binary((1, 1)))
    t.ops(2)
    t.release(resized)
    changed = t.binary((n, 1))
    t.release(t.binary((n, 1)))
    t.ops(1)

    def mismatch():
        tile = t.binary((n, 1))
        t.release(t.binary((n, 1)))
        t.ops(3)
        t.release(tile)

    t.repeat(8, mismatch)
    delta = t.binary((n, 3))
    squared = t.dot3(n)
    t.release(delta)
    limit = t.binary((1, 1))
    t.ops(1)
    ones = t.binary((n, 1))
    limits, moved = t.binary((n, 1)), t.binary((n, 1))
    t.ops(2)
    t.release(squared, limit, limits, moved)
    t.ops(n)
    rebuild = t.binary((1, 1))
    mask = t.binary((n, 1))
    t.ops(11)
    t.release(changes, changed, mask, ones)

    clean = t.select((n, 1))
    radius2, radius3, coeff = (t.binary((1, 1)) for _ in range(3))
    peak = t.div((1, 1))
    inverse = t.recip((1, 1))
    cutoff = t.binary((1, 1))
    t.ops(1)
    t.release(radius3, coeff)
    t.binary((n, 1), count=n)                               # one Poly6 term tile per particle offset
    keys = t.binary((pp, 1))
    t.ops(1)
    packed = t.temp(1, pp)
    t.ops(pp)
    t.release(keys)
    ones = t.binary((pp, 1))
    replace = t.binary((pp, 1))
    t.release(t.binary((pp, 1)))
    t.ops(2)
    remaining = t.temp(pp, 1)
    t.ops(pp)
    flags = t.binary((pp, 1))

    def pair():
        delta = t.binary((1, 3))
        dist = t.dot3(1)
        enabled, fresh = t.binary((1, 1)), t.binary((1, 1))
        t.ops(1)
        diff = t.binary((1, pp))
        t.ops(1)
        minimum = t.temp(1, 1)
        t.ops(1)
        candidate = t.binary((1, 1))
        t.release(diff, minimum)
        t.ops(1)
        inside = t.binary((1, 1))
        t.ops(1)
        t.release(delta, enabled, fresh)
        advance, slot = t.binary((pp, 1)), t.binary((pp, 1))
        t.ops(2)
        write = t.binary((pp, 1))
        t.ops(1)
        for _ in range(2):
            t.release(t.binary((pp, 1)))
            t.ops(1)
        live = t.binary((pp, 1))
        t.ops(1)
        t.release(advance, slot, write, live, candidate)
        t.ops(3)
        base = t.select((1, 1))
        weight = t.binary((1, 1))
        t.ops(4)
        t.release(inside, dist, base, weight)

    t.repeat(n * (n - 1) // 2, pair)
    candidates = t.binary((pp, 1))
    t.release(clean, radius2, peak, inverse, cutoff, packed, ones, replace, remaining)
    density = t.accumulate((n, 1), n)
    return active, rebuild, candidates, flags, density


def _sph_neighbors(t, n, c):
    """``sph_step_entry._neighbors`` (with ``sph_cell_neighbors._cells``, ``_compare`` and ``_bucket_ids``)."""
    enabled = t.binary((n, 1))
    exponent, finite = t.binary((n, 3)), t.binary((n, 3))
    good = t.temp(n, 1)
    t.ops(1)
    t.release(exponent, finite)
    active, rejected = t.binary((n, 1)), t.binary((n, 1))
    t.release(enabled, good)
    bad = t.temp(1, 1)
    t.ops(1 + n)
    t.release(rejected)
    clean = t.binary((n, 3))
    scaled = t.temp(n, 3)
    t.ops(7)
    t.temp(n, 3, "i")                                       # cell (an output)
    t.ops(1)
    cells, above = t.binary((n, 3)), t.binary((n, 3))
    t.ops(1)
    t.release(scaled, above)
    t.ops(4)
    ids = t.temp(n, 1)
    t.ops(n)
    rank, ones, total = t.binary((n, 1)), t.binary((n, 3)), t.binary((1, 1))
    limit = t.binary((1, 1))
    limits = t.binary((n, 1))
    if c:
        slots = t.temp(c, 1)
        t.ops(c)
        broadcast = t.binary((c, 1))
        t.temp(c, 2, "i")                                   # pair (an output)
        value = t.temp(c, 1, "i")
        t.ops(1)

    def particle():
        delta = t.binary((n, 3))
        t.ops(1)
        magnitude = t.binary((n, 3))
        t.release(t.binary((n, 3)))
        nearby = t.temp(n, 1)
        t.ops(1)
        before = t.binary((n, 1))
        for _ in range(3):
            t.release(t.binary((n, 1)), t.binary((n, 1)))
            t.ops(2)
        t.release(delta, magnitude)
        t.ops(4)
        delta = t.binary((n, 3))
        t.ops(1)
        squared = t.dot3(n)
        inside = t.binary((n, 1))
        t.ops(1)
        if c and n > 1:                                     # the pair loop of the first particle: one match
            t.release(t.temp(c, 1))
        t.release(before, nearby, delta, squared, inside)

    t.repeat(n, particle)
    t.ops((n * (n - 1) // 2) * (10 if c else 1))
    t.temp(n, 1, "i")                                       # cell_particle (an output)
    t.ops(1)
    bucket_ones = t.binary((n, 1))
    bucket_value = t.temp(n, 1, "i")

    def bucket():
        t.release(t.binary((n, 1)))
        t.ops(6)

    t.repeat(n, bucket)
    t.release(bucket_value, bucket_ones)
    t.temp(1, 1, "i")                                       # count
    t.ops(1)
    t.temp(1, 1, "i")                                       # overflow
    t.ops(1)
    if c:
        t.temp(c, 1, "i")                                   # pair_valid
        t.ops(1)
        t.release(slots, broadcast, value)
    t.release(clean, active, cells, bad, ids, rank, ones, total, limits, limit)


def _sph_viscosity(t, n, c):
    """``sph_viscosity.emit`` on the step's pair list (``_particles``, ``_gather``, ``_weights``)."""
    usable, zero = t.binary((n, 1)), t.binary((n, 1))
    for width in (1, 1, 3, 3):                              # mass, density, pos, vel
        magnitude = t.binary((n, width))
        finite = t.binary((n, width))
        t.release(magnitude)
        if width == 3:
            check = t.temp(n, 1)
            t.ops(1)
        else:
            check = t.binary((n, 1))
            t.ops(1)
        t.ops(1)
        t.release(check, finite)
    t.release(zero)
    mass, density = t.select((n, 1)), t.select((n, 1))
    volume = t.div((n, 1))
    t.release(mass, density)
    packed = t.temp(n, 8)
    t.ops(9)
    t.release(volume, usable)
    left, right = _sph_gather(t, c, 8, n), _sph_gather(t, c, 8, n)
    t.release(packed)
    delta = t.binary((c, 3))
    squared = t.dot3(c)
    t.release(delta)
    positive = t.binary((c, 1))
    safe = t.select((c, 1))
    inverse = t.rsqrt((c, 1))
    t.release(positive, safe)
    distance = t.binary((c, 1))
    t.release(inverse)
    limit = t.binary((c, 1))
    t.ops(1)
    limit2 = t.binary((c, 1))
    inside = t.binary((c, 1))
    t.release(limit2, squared)
    t.ops(1)
    t.release(distance)
    t.release(t.binary((c, 1)))
    t.ops(5)
    cube = t.binary((1, 1))
    t.ops(1)
    sixth = t.binary((1, 1))
    t.release(cube)
    coefficient = t.binary((1, 1))
    scale = t.div((1, 1))
    t.ops(3)
    t.release(scale, coefficient, sixth, limit, inside)
    drag = t.binary((c, 1))
    t.ops(3)
    for _ in range(3):
        t.release(t.binary((c, 1)))
        t.ops(2)
    t.release(drag, left, right)
    t.ops(1)
    count = t.temp(n, 1, "i")
    _sph_force_accumulate(t, n, c)
    t.release(count)


def _sph_forces(t, n, c):
    """``sph_step_entry._forces``: ``sph_fluid_step._poly6`` and ``_pressure_force``, then the viscosity."""
    squared, cube, coefficient = (t.binary((1, 1)) for _ in range(3))
    peak = t.div((1, 1))
    t.release(coefficient, cube)
    t.binary((n, 1))                                        # the self term
    if c:
        packed = t.temp(n, 4)
        t.ops(2)
        left, right = _sph_gather(t, c, 4, n), _sph_gather(t, c, 4, n)
        t.release(packed)
        delta = t.binary((c, 3))
        distance2 = t.dot3(c)
        inverse = t.recip((1, 1))
        t.ops(1)
        base = t.binary((c, 1))
        t.ops(1)
        t.release(distance2)
        square, weight = t.binary((c, 1)), t.binary((c, 1))
        t.ops(4)
        gradient = t.scale3(c)
        t.release(base, inverse, square, delta)
        ids = t.temp(n, 1, "i")
        t.ops(n)
        match = t.temp(n, 1, "i")
        t.ops(2)
        t.binary((n, 1), count=c)                           # one density term tile per pair slot
        t.ops(4 * c)
        t.release(match, ids, weight, left, right)
    t.release(peak, squared)
    t.accumulate((n, 1), 1 + c)                             # density (an output)
    pressure = t.binary((n, 1))
    t.ops(1)
    t.select((n, 1))                                        # pressure (an output)
    t.release(pressure)
    t.temp(n, 1, "i")                                       # degree
    t.temp(n, 3)                                            # pressure_force
    t.temp(n, 3)                                            # viscous_force
    if not c:
        t.ops(3)
        return
    squared = t.binary((n, 1))
    zero, usable, finite = (t.binary((n, 1)) for _ in range(3))
    t.ops(1)
    t.release(zero, finite)
    safe = t.select((n, 1))
    ratio = t.div((n, 1))
    packed = t.temp(n, 3)
    t.ops(3)
    left, right = _sph_gather(t, c, 3, n), _sph_gather(t, c, 3, n)
    t.release(squared, usable, safe, ratio, packed)
    scale = t.binary((c, 1))
    t.ops(1)
    total = t.binary((c, 1))
    t.ops(1)
    enabled = t.binary((c, 1))
    t.release(left, right, total)
    magnitude, moving = t.binary((c, 3)), t.binary((c, 1))
    t.ops(3)
    raw = t.scale3(c)
    first = t.binary((c, 3))
    t.ops(3)
    t.release(scale, magnitude, moving, enabled, raw, gradient)
    t.temp(c, 6)                                            # pressure_pair
    t.ops(2)
    _sph_force_accumulate(t, n, c)
    t.release(first)
    t.temp(c, 1)                                            # viscosity_weight
    t.temp(c, 6)                                            # viscous_pair
    active = t.temp(c, 1, "i")
    _sph_viscosity(t, n, c)
    t.release(active)


def _sph_boundary(t, n, b, w, q):
    """``sph_step_entry._boundary`` and ``sph_boundary.emit`` (all pairs of particles and boundary samples)."""
    if not q:
        t.binary((n, 1), count=3)                           # density_increment, boundary_density, _pressure
        t.binary((n, 3), count=2)                           # boundary_pressure_force, boundary_viscous_force
        if w:
            t.binary((w, 3), count=2)                       # reaction, torque
        t.ops(2 if b else 0)
        return
    t.temp(b, 1, "i", count=2)                              # boundary_valid, wall_id as integers
    t.temp(q, 2, "i")                                       # pair
    t.temp(q, 1, "i", count=2)                              # pair_valid, active
    t.ops(4)
    t.temp(n, 1, count=3)                                   # increment, density, pressure
    t.temp(n, 3, count=2)                                   # pressure_force, viscosity_force
    t.temp(w, 3, count=2)                                   # reaction, torque
    # _gather by particle: pos, vel, mass, valid; then by sample: position, mass, valid, wall
    pos, vel, mass, valid = t.temp(q, 3), t.temp(q, 3), t.temp(q, 1), t.temp(q, 1, "i")
    t.ops(4)
    t.release(t.temp(q, 1))
    t.ops(5 * n)
    boundary, raw_size, enabled, owner = t.temp(q, 3), t.temp(q, 1), t.temp(q, 1, "i"), t.temp(q, 1, "i")
    t.ops(4)
    t.release(t.temp(q, 1))
    t.ops(5 * b + 2)
    size = t.select((q, 1))
    t.release(valid, enabled, raw_size)
    t.ops(1)
    squared = t.dot3(q)
    radius2 = t.binary((1, 1))
    # _density
    cube, constant = t.binary((1, 1)), t.binary((1, 1))
    scale = t.div((1, 1))
    t.ops(2)
    laplace = t.div((1, 1))
    t.release(cube, constant)
    one, limit, inside = t.binary((q, 1)), t.binary((q, 1)), t.binary((q, 1))
    t.ops(1)
    inverse2, inverse = t.recip((1, 1)), t.recip((1, 1))
    ratio = t.binary((q, 1))
    t.ops(2)
    factor = t.select((q, 1))
    t.release(one, limit, inside, ratio, inverse2, inverse)
    square, weight = t.binary((q, 1)), t.binary((q, 1))
    t.ops(2)
    contribution = t.select((q, 1))
    reduced = t.temp(n, 1, "i"), t.temp(n, 1), t.temp(n, 1)          # sph_wall_heat._reduce
    t.ops(n + 1 + 4 * q)
    t.release(*reduced)
    t.release(weight, contribution)
    t.ops(3)
    delta = t.binary((n, 1))
    t.ops(4)
    gradient = t.binary((q, 1))
    t.release(delta, scale, square, factor)
    t.release(radius2)
    density, pressure = t.temp(q, 1), t.temp(q, 1)
    t.ops(2)
    t.release(t.temp(q, 1))
    t.ops(3 * n)
    rho = t.select((q, 1))
    rho2 = t.binary((q, 1))
    t.ops(1)
    strength = t.div((q, 1))
    product = t.binary((q, 1))
    t.ops(2)
    grad = t.scale3(q)
    normal = t.scale3(q)
    t.release(density, pressure, rho2, strength, product, gradient, grad, pos)
    positive = t.binary((q, 1))
    safe = t.select((q, 1))
    inverse = t.rsqrt((q, 1))
    t.ops(1)
    gap = t.binary((q, 1))
    t.ops(3)
    drag, volume = t.div((q, 1)), t.div((q, 1))
    t.ops(3)
    t.release(positive, safe, inverse, squared, gap, laplace, volume, mass, size, rho)
    center, translation, omega = t.temp(q, 3), t.temp(q, 3), t.temp(q, 3)
    t.ops(3)
    t.release(t.temp(q, 1))
    t.ops(4 * w)
    arm = t.binary((q, 3))
    relative = t.cross(q)
    t.ops(2)
    viscous = t.scale3(q)
    t.release(center, translation, omega, boundary, relative, vel, drag)
    for rows in (n, None, w):
        if rows is None:
            opposite = t.binary((q, 3))
            t.ops(1)
            moment = t.cross(q)
            continue
        routed = t.temp(rows, 1, "i"), t.temp(rows, 1), t.temp(rows, 3)   # sph_boundary._accumulate
        t.ops(rows + 2 + 8 * q)
        t.release(*routed)
    t.release(normal, viscous, arm, owner, opposite, moment)
    t.binary((n, 3))                                        # the applied external force
    t.ops(1)


def _sph_advance(t, n):
    """``sph_fluid_step._advance``."""
    t.binary((n, 3))                                        # force
    applied = t.binary((n, 3))
    t.ops(3)
    t.binary((n, 3))                                        # total_force
    t.release(applied)
    magnitude, moving, enabled = t.binary((1, 1)), t.binary((1, 1)), t.binary((n, 1))
    safe = t.select((n, 1))
    inverse = t.recip((n, 1))
    acceleration = t.scale3(n)
    t.release(safe, inverse, magnitude, moving)
    for _ in range(2):
        update = t.temp(n, 3)
        t.ops(4)
        t.binary((n, 3))                                    # vel, then pos
        t.ops(3)
        t.release(update)
    t.release(enabled, acceleration)


def _sph_resident_ports(t, n, nparam, npair, b, w, q, decode):
    """``sph_resident._leaf`` port tiles: one per device field, read (``decode=False``) or written."""
    groups = [((n, 3), (n, 3), (n, 1), (n, 1), (n, 1), (n, 2, "i"), (n, nparam), (n, 2, "i"), (n, 2, "i"),
               (n, 1, "i")), ((n, 3), (n, 2, "i"), (n, 2, "i"), (n, 1, "i"))]
    if not decode:
        groups.append(((1, 1),) * 5 + ((n, 3),))
        if npair:
            groups.append(((npair, 2, "i"),))
        if q:
            groups.append(((b, 3), (b, 1), (b, 1, "i"), (b, 1, "i")) + ((w, 3),) * 3 + ((q, 2, "i"), (q, 1, "i")))
    for group in groups:
        for shape in group:
            t.temp(*shape)
    for _ in range(5):                                      # the int64 fields: low and high words
        t.release(t.temp(n, 1, "i"), t.temp(n, 1, "i"))
        t.ops(8)
    t.ops(9 if decode else 14 + (9 if q else 0))            # the other fields, one copy each


def _device_need(nparticle, nboundary=0, nwall=0, nboundary_pair=0, capacity=None, nparam=2, device="sim"):
    """SBUF bytes and compute instructions of one environment of the SPH step kernel, as its build counts them.

    Replays the tile allocations of the kernel the device builds, in order, with the slot reuse of
    ``runtime.conv.Context`` (:class:`_Slots`): the bytes equal ``Context.slot_bytes`` (the sum of every
    distinct slot, retired ones included), which the kernel build refuses above one SBUF partition, and the
    instructions equal the Vector, Scalar and GpSimd counts of ``Context.instructions``. Kernels counted:

    - ``"sim"``: ``sph_step_entry._leaf``: the eight packed inputs (state ``(n, 22 + nparam)``, reference
      ``(n, 12)``, control, cached candidate pairs ``(npair, 2)``, external force, samples ``(b, 6)``, walls
      ``(w, 9)``, boundary links ``(q, 3)``);
    - ``"trn"``: ``sph_resident._leaf``: one port per device field read and written, the packed groups,
      the integer and int64 conversions of the outputs, around the same ``sph_step_entry._emit``.

    ``_emit`` is the state copy; ``sph_neighbor_cache.emit`` (``n`` Poly6 term tiles ``(n, 1)``, eight
    pair-row tiles ``(npair, 1)`` in the pair loop, the selection sum ``sph_density._accumulate``);
    ``_neighbors`` (cell grid, ranks, the compacted pair list ``(c, 2)``); ``sph_fluid_step._poly6`` (two
    gathered ends ``(c, 4)`` and one density term tile ``(n, 1)`` per pair slot, then the selection sum over
    ``c + 1`` terms: about ``4 (c + 1) n`` bytes and ``2 (c + 1) c`` instructions, the largest part);
    ``_pressure_force`` and ``sph_viscosity.emit`` (gathered ends ``(c, 3)`` and ``(c, 8)``, the pair force
    tiles ``(c, 6)``, ``sph_force_accumulate``); ``sph_boundary.emit`` (gathers of particles and samples per
    boundary pair ``(q, 3)``, ``(q, 1)``, their density, pressure and viscous terms, the routed sums); and
    ``sph_fluid_step._advance``. Steps 2 and 3 of docs/design/device-scene-size.md change these kernels:
    update this replay with them.

    Parameters
    ----------
    nparticle, nboundary, nwall, nboundary_pair : int
        Per-environment sizes, as in ``ns.sph.Config``.
    capacity : int, optional
        Cell-pair slots; default ``nparticle * (nparticle - 1) // 2``.
    nparam : int, optional
        Material parameter channels per particle (default 2).
    device : {'sim', 'trn'}
        The simulator kernel or the trainium resident kernel.

    Returns
    -------
    tuple of int
        ``(bytes, instructions)`` per environment.
    """
    n, nparam = max(1, int(nparticle)), int(nparam)
    npair = int(nparticle) * (int(nparticle) - 1) // 2
    c = npair if capacity is None else int(capacity)
    q, nwall = int(nboundary_pair), int(nwall)
    b, w = max(1, int(nboundary)), max(1, nwall)
    t = _Slots()
    if device == "trn":
        _sph_resident_ports(t, n, nparam, npair, b, w, q, decode=False)
        t.temp(n, 22 + nparam)
        t.temp(n, 12)
        t.temp(1, 5)
        if q:
            t.temp(b, 6)
            t.temp(w, 9)
            t.temp(q, 3)
        elif nwall:
            t.temp(nwall, 3)
        if npair:
            t.binary((npair, 2))
        else:
            t.temp(1, 2)
            t.ops(1)
    else:
        for shape in ((n, 22 + nparam), (n, 12), (1, 5), (max(1, npair), 2), (n, 3), (b, 6), (w, 9),
                      (max(1, q), 3)):
            t.temp(*shape)
    pp = max(1, npair)
    t.binary((n, 22 + nparam))                              # the working state
    t.ops(3)
    active, rebuild, candidates, flags, density = _sph_cache(t, n, pp)
    t.release(candidates, density)
    t.ops(1)
    t.temp(n, 1, "i")                                       # enabled
    t.ops(1)
    _sph_neighbors(t, n, c)
    t.binary((1, 1), count=2)                               # cache_smoothing_length, cache_skin
    t.binary((n, 1))                                        # bad_mass
    t.binary((1, 1))                                        # viscosity
    t.select((n, 1))                                        # clean mass
    _sph_forces(t, n, c)
    _sph_boundary(t, n, int(nboundary), nwall, q)
    _sph_advance(t, n)
    t.ops(2)
    if device == "trn":
        _sph_resident_ports(t, n, nparam, npair, b, w, q, decode=True)
        t.temp(n, 6, "i")                                   # cell as int64 words
        t.temp(1, 2, "i")                                   # count as int64 words
        t.ops(12)
        for shape in (((npair, 2), (npair, 1)) if npair else ()) + ((1, 1), (n, 1)):
            t.temp(*shape, "i")                             # cache_pair, cache_pair_valid, rebuild, bad_mass
            t.ops(1)
    return t.bytes, t.instructions


def _device_bytes(nparticle, nboundary=0, nwall=0, nboundary_pair=0, capacity=None, nparam=2, device="sim"):
    """SBUF bytes of one environment of the SPH step kernel: the first value of :func:`_device_need`."""
    return _device_need(nparticle, nboundary, nwall, nboundary_pair, capacity, nparam, device)[0]


def _fits(nparticle, nboundary, nwall, reach, device):
    need, instructions = _device_need(nparticle, nboundary, nwall, nparticle * nboundary,
                                      _capacity(nparticle, reach), 2, device)
    return need <= _PARTITION_BYTES and instructions <= _INSTRUCTION_LIMIT


def _largest_fit(nboundary, reach, device="sim", nwall=None):
    """Largest particle count that fits the partition and the instruction limit with ``nboundary`` samples.

    ``reach`` is the support radius over the smallest particle spacing, as in ``_capacity``. 0 if none fits.
    """
    nwall = (1 if nboundary else 0) if nwall is None else nwall
    count = 0
    while _fits(count + 1, nboundary, nwall, reach, device):
        count += 1
    return count


def _capacity(nparticle, reach):
    """Cell-pair slots: ``min(npair, k x nparticle)``; ``reach`` is the support radius over the smallest spacing."""
    npair = nparticle * (nparticle - 1) // 2
    neighbours = 1.5 * (2.0 * math.pi / 3.0) * reach ** 3
    return min(npair, max(_PAIRS_PER_PARTICLE, math.ceil(neighbours)) * nparticle)


def _check_device_fit(group, context, reach, nparticle, nboundary, nwall, npair_boundary, capacity, coupled=False,
                      forced=False):
    """On the simulator and trainium, refuse a scene whose all-pairs SPH step kernel cannot be built.

    Reached by the scenes ``_path`` keeps on the all-pairs step: those that fit, coupled ones (``coupled``),
    which have no cell-sorted step, and those built with ``step='all-pairs'`` (``forced``).
    """
    if context.device not in ("sim", "trn"):
        return
    from neuron_sim.runtime.device_names import LONG_NAMES

    need, instructions = _device_need(nparticle, nboundary, nwall, npair_boundary, capacity, 2, context.device)
    if need <= _PARTITION_BYTES and instructions <= _INSTRUCTION_LIMIT:
        return
    npair = nparticle * (nparticle - 1) // 2
    device = LONG_NAMES.get(context.device, context.device)
    alone = _largest_fit(0, reach, context.device)
    if nboundary:
        here = _largest_fit(nboundary, reach, context.device, nwall)
        room = (f"With these {nboundary:,} boundary samples at most {here:,} particles can fit; with no boundary "
                f"samples at most {alone:,}.")
    else:
        room = f"At most {alone:,} particles can fit."
    if need > _PARTITION_BYTES:
        wall = (f"keeps one environment in one SBUF partition of {_PARTITION_BYTES:,} bytes, and this scene needs "
                f"{need:,} bytes per environment")
    else:
        wall = (f"unrolls every particle pair at build time, and this scene needs {instructions:,} instructions "
                f"per step, more than the limit of {_INSTRUCTION_LIMIT:,}")
    link = (" The cell-sorted step that runs larger scenes on this device does not run with the sph-rigid link "
            "(couple=): it keeps no boundary sample pairs for the link to move and read." if coupled else
            " The bodies ask for this step (step='all-pairs'); step=None lets the build run the scene on the "
            "cell-sorted step." if forced else "")
    raise _error(
        f"sph bodies {_names(group)}: on device {device!r} the SPH step {wall}: {nparticle:,} particles "
        f"({npair:,} particle pairs) and {nboundary:,} boundary samples ({npair_boundary:,} boundary pairs). "
        f"{room}{link} Make the scene smaller: fewer particles (a coarser resolution= or a smaller body) and fewer "
        "boundary samples (a smaller domain=, a coarser resolution= or walls='none'). Or build on device 'cpu', "
        "which has no such limit.")


# Skin of the cell-sorted path's neighbour lists, in particle spacings: a list stays valid until some particle has
# moved half of it (docs/design/device-scene-size.md, section 5.10, the SPH data contract).
_SORTED_SKIN = 0.5


def _sorted_dimensions(nparticle, nboundary, nwall, lower, upper, support, spacing, pair_outputs=False):
    """``sph_sorted_step.static.SortedDimensions`` of a scene on the cell-sorted SPH path.

    ``lower`` / ``upper`` are the domain box, ``support`` the support radius and ``spacing`` the smallest particle
    spacing (metres). The lists are built at ``support + _SORTED_SKIN x spacing``.
    """
    from neuron_sim.sph.core.sph_sorted_step import static as sorted_step

    return sorted_step.plan(nparticle, nboundary, nwall, lower, upper, support, _SORTED_SKIN * spacing, spacing,
                            pair_outputs=pair_outputs)


def _sorted_bytes(dims):
    """HBM bytes per environment of the cell-sorted step's fields, every element one 4-byte word."""
    from neuron_sim.runtime.layout import field_shapes
    from neuron_sim.sph.core.sph_sorted_step import static as sorted_step

    return 4 * sum(math.prod(field_shapes(spec, dims)[0]) for spec in sorted_step.sorted_fields(dims))


# HBM of one NeuronCore (est.): 96 GiB per trn2 chip over its 8 cores. A chip run must confirm one core's share.
_HBM_BYTES = 12 * 1024 ** 3
# Host bytes per environment of today's all-pairs step state above which device cpu takes the cell-sorted step
# (with step=None, and a warning). That state grows with the particle pairs (66 bytes per pair in float32, 114 in
# float64: the cached candidates and the pair fields of the periodic path), so this is about 2,800 particles in
# float32 and about 2,200 in float64; every cpu scene of the examples and tests stays below.
_HOST_PAIR_BYTES = 256 * 1024 ** 2
_ALL_PAIRS, _SORTED = "all-pairs", "cell-sorted"


def _pair_state_bytes(nparticle, nboundary, nwall, nboundary_pair, capacity, nparam=2, itemsize=4):
    """Host bytes per environment of today's all-pairs step state (``step_sph``): the exact field count.

    Every field of ``ns.sph.state``: real fields ``itemsize`` bytes per element, bool 1, the index fields int32
    and the ids int64, as ``ns.sph.state`` makes them.
    """
    from types import SimpleNamespace

    from neuron_sim.runtime.layout import field_shapes
    from neuron_sim.sph.core import sph_step_state as step
    from neuron_sim.sph.core.step_sph import host as step_sph

    sizes = SimpleNamespace(nparticle=int(nparticle), capacity=int(capacity), nparam=int(nparam),
                            nboundary=int(nboundary), nwall=int(nwall), nboundary_pair=int(nboundary_pair),
                            npair=int(nparticle) * (int(nparticle) - 1) // 2)
    total = 0
    for spec in step_sph._SPECS:
        width = {"real": itemsize, "bool": 1}.get(spec.kind, 4 if spec.name in step._LOCAL else 8)
        total += width * math.prod(field_shapes(spec, sizes)[0])
    return total


def _path(device, coupled, nparticle, nboundary, nwall, nboundary_pair, capacity, itemsize=4):
    """``_ALL_PAIRS`` (today's step, unchanged) or ``_SORTED`` (the cell-sorted step) for a scene of these sizes.

    Simulator and trainium: all-pairs when its kernel fits one SBUF partition and the instruction limit
    (``_device_need``). cpu: all-pairs while its state needs at most ``_HOST_PAIR_BYTES`` per environment
    (``_pair_state_bytes``). Coupled bodies always take the all-pairs step: the sph-rigid link runs on it.
    """
    if coupled:
        return _ALL_PAIRS
    if device in ("sim", "trn"):
        need, instructions = _device_need(nparticle, nboundary, nwall, nboundary_pair, capacity, 2, device)
        fits = need <= _PARTITION_BYTES and instructions <= _INSTRUCTION_LIMIT
    else:
        fits = _pair_state_bytes(nparticle, nboundary, nwall, nboundary_pair, capacity, 2, itemsize) <= _HOST_PAIR_BYTES
    return _ALL_PAIRS if fits else _SORTED


def _warn_host_switch(group, nparticle, nboundary, nwall, nboundary_pair, capacity, itemsize):
    """Warn that a cpu scene left the all-pairs step for the cell-sorted step because of its size (``step=None``)."""
    need = _pair_state_bytes(nparticle, nboundary, nwall, nboundary_pair, capacity, 2, itemsize)
    warnings.warn(
        f"sph bodies {_names(group)}: the all-pairs SPH step would hold {need:,} bytes per environment on cpu "
        f"({nparticle:,} particles, {nboundary:,} boundary samples, {itemsize}-byte reals), more than "
        f"{_HOST_PAIR_BYTES:,}, so the scene runs on the cell-sorted step (ns.sph.SortedConfig). Its results differ "
        "from the all-pairs step in summation order (float rounding), a long neighbour list sets overflow per "
        "particle, its solver handle has fewer fields, and the SPH terms, step variants, queries and tools do not "
        "run on it. Pass step='all-pairs' to keep the all-pairs step, or step='cell-sorted' to choose this one "
        "and silence this warning.", stacklevel=3)


def _wide_need(dims):
    """``(bytes, instructions)``: the SBUF bytes per partition of the largest stage kernel of ``dims`` and the
    instructions of one step (every stage, every engine, the runtime loops counted per iteration).

    The stage kernels of ``sph_wide_step`` count their tile allocations while they are built (``kernel.build``,
    ``sbuf_estimate``), so this builds them: it needs the NKI toolchain, which the simulator and trainium have. A
    stage above one partition raises ``CapacityError`` (a ValueError) from that build, with its bytes.
    """
    from neuron_sim.sph.core.sph_wide_step import kernel as wide

    kernels = [wide.build(dims, stage, getattr(dims, "viscosity", 0.), getattr(dims, "sources", None))
               for stage in wide.STAGES]
    return (max(kernel.sbuf_estimate for kernel in kernels),
            sum(sum(kernel.instructions.values()) for kernel in kernels))


def _wide_scratch_bytes(dims):
    """HBM bytes per environment of the scratch tables of the wide kernels (``sph_wide_step.static.SCRATCH``)."""
    from neuron_sim.sph.core.sph_wide_step import static as wide

    shapes = wide.scratch_shapes(wide.layout(dims, getattr(dims, "sources", None)))
    return sum(np.dtype(dtype).itemsize * math.prod(tail) for tail, dtype in shapes.values())


# Candidate blocks the stage kernels hold over what the initial state needs: the liquid moves before the next sort.
_SOURCES_MARGIN = 2


def _sorted_sources(config, state):
    """``sources`` of the cell-sorted Config: candidate blocks of 128 sorted slots per target block of the stage
    kernels (``sph_wide_step``), from the initial ``state`` (``ns.sph.sorted_state``).

    None (the kernels' default, ``min(DEFAULT_SOURCES, rows)``) when that holds ``_SOURCES_MARGIN`` times the most
    candidate blocks a block of the initial state needs (``sph_wide_step.static.sources_needed``); otherwise that
    many, at most every block and ``MAX_SOURCES``. A block that needs more during the run sets ``overflow``. The
    builder writes the same state into every environment, so environment 0 stands for all.
    """
    from neuron_sim.sph.core.sph_sorted_step import reference as sorted_reference
    from neuron_sim.sph.core.sph_sorted_step import static as sorted_step
    from neuron_sim.sph.core.sph_wide_step import static as wide

    lay = wide.layout(config)
    if lay.sources >= lay.rows:
        return None
    samples = ((state.boundary_pos[:1], state.boundary_mass[:1], state.boundary_valid[:1], state.wall_id[:1])
               if config.nboundary else ())
    slots = sorted_step.merge(state.pos[:1], state.vel[:1], state.mass[:1], state.valid[:1], *samples)
    _, key = sorted_step.sort(sorted_step.keys(slots["pos"], sorted_reference.active(slots), config))
    want = min(lay.rows, wide.MAX_SOURCES, _SOURCES_MARGIN * wide.sources_needed(lay, key[0]))
    return int(want) if want > lay.sources else None


def _sorted_config(group, nparticle, nboundary, nwall, lower, upper, support, spacing, viscosity):
    """The ``ns.sph.SortedConfig`` of a scene on the cell-sorted path; SceneError when its cells or slots leave the
    float32-exact range of the contract."""
    import dataclasses

    from neuron_sim.sph import solver as sph

    try:
        dims = _sorted_dimensions(nparticle, nboundary, nwall, lower, upper, support, spacing)
    except ValueError as error:
        raise _error(f"sph bodies {_names(group)}: the cell-sorted SPH step cannot hold this scene: {error}. Use a "
                     "smaller domain= or a coarser resolution=") from None
    return sph.SortedConfig(**{item.name: getattr(dims, item.name) for item in dataclasses.fields(dims)},
                            viscosity=viscosity)


def _check_sorted_fit(group, context, config):
    """On the simulator and trainium, refuse a cell-sorted scene whose wide kernels or HBM cannot hold it.

    Two walls: every stage kernel holds its tiles for one environment's blocks of 128 slots within one SBUF
    partition (``_wide_need``, the bytes the kernels count; a stage above it raises ``CapacityError``); and the
    ``nenv`` environments' fields (``_sorted_bytes``) and scratch tables (``_wide_scratch_bytes``) must fit the HBM
    of one NeuronCore (``_HBM_BYTES``, estimated). The instructions of a step grow with the particles and set the
    time of a step, not whether it fits, so they are not refused here (``_INSTRUCTION_LIMIT`` bounds the
    all-pairs kernel, which unrolls every pair).
    """
    if context.device not in ("sim", "trn"):
        return
    from neuron_sim.runtime.device_names import LONG_NAMES

    device = LONG_NAMES.get(context.device, context.device)
    sizes = (f"{config.nparticle:,} particles and {config.nboundary:,} boundary particles ({config.nslot:,} "
             f"slots, {config.rows:,} rows of 128), {config.neighbors} neighbours per list and {config.ncell:,} "
             "cells")
    try:
        need, _ = _wide_need(config)
    except ValueError as error:                 # conv.CapacityError, or a layout the stage kernels refuse
        need, detail = _PARTITION_BYTES + 1, f" ({error})"
    else:
        detail = ""
    if need > _PARTITION_BYTES:
        wall = (f"a stage needs more than the {_PARTITION_BYTES:,} bytes of one SBUF partition{detail}" if detail
                else f"needs {need:,} bytes in each SBUF partition of {_PARTITION_BYTES:,} bytes")
        raise _error(f"sph bodies {_names(group)}: on device {device!r} the cell-sorted SPH step spreads one "
                     f"environment over 128 partitions and {wall}: {sizes}. Make the scene smaller (fewer "
                     "particles: a coarser resolution= or a smaller body; fewer boundary particles: a smaller "
                     "domain= or walls='none'), or build on device 'cpu', which has no such limit.")
    per_env = _sorted_bytes(config) + _wide_scratch_bytes(config)
    nenv = int(context.nenv)
    if nenv * per_env > _HBM_BYTES:
        most = _HBM_BYTES // per_env
        raise _error(f"sph bodies {_names(group)}: on device {device!r} the cell-sorted SPH step keeps {per_env:,} "
                     f"bytes of device memory (HBM) per environment for {sizes}; {nenv:,} environments need "
                     f"{nenv * per_env:,} bytes, more than the {_HBM_BYTES:,} bytes of one NeuronCore (an estimate). "
                     f"At most {most:,} environments of this scene fit; build fewer environments or a smaller scene.")


def _build_sorted(group, context, config, *, support, spacing, points, areas, wall, centers, rest):
    """The Options (``ns.sph.SortedConfig``, ``ns.sph.sorted_state``) and views of a scene on the cell-sorted path.

    The bodies fill the fluid slots in ``index`` order, as on the all-pairs path; the static samples become the
    boundary particles, with the same mass. ``support`` is the support radius and the lists are built at
    ``support + _SORTED_SKIN x spacing``. On the simulator and trainium every particle must have the same mass
    (``step_sph_sorted.check_device``: the stage kernels take one external force per environment), and the Config
    gets the ``sources`` of the initial state (``_sorted_sources``).
    """
    from neuron_sim.sph import solver as sph

    nenv, dtype = int(context.nenv), np.dtype(context.dtype)
    state = sph.sorted_state(config, nenv, dtype)
    counts = [body.count for body in group]
    mass = np.concatenate([body.material.particle_mass(np.asarray(body.geometry.volume)) for body in group])
    state.pos[:] = np.concatenate([np.asarray(body.geometry.points) for body in group])
    state.vel[:] = np.concatenate([np.broadcast_to(body.velocity, (body.count, 3)) for body in group])
    state.mass[:] = mass
    state.material_params[..., :2] = np.concatenate([np.broadcast_to(body.material.material_params(),
                                                                     (body.count, 2)) for body in group])
    state.external_force[:] = mass[:, None] * np.asarray(context.gravity, dtype=np.float64)
    state.support[:] = support
    state.skin[:] = _SORTED_SKIN * spacing
    state.dt[:] = context.timestep
    if config.nboundary:
        state.boundary_pos[:] = points
        state.boundary_mass[:] = rest * areas * spacing
        state.boundary_valid[:] = True
        state.wall_id[:] = wall.astype(np.int32)
        state.wall_center[:] = np.asarray(centers[:config.nwall])
    if context.device in ("sim", "trn"):
        import dataclasses

        from neuron_sim.sph.core import step_sph_sorted

        try:
            step_sph_sorted.check_device(config, state, context.device)
        except ValueError as error:
            raise _error(f"sph bodies {_names(group)}: gravity gives particles of different mass different forces, "
                         f"and {error}. Give every particle the same particle mass: the same material and the same "
                         "volume per particle (grid-sampled bodies at one resolution= with no non-uniform scale; "
                         "Poisson sampling, a non-uniform scale or given points with different spacings change "
                         "the volume per particle), or build on device 'cpu'") from None
        sources = _sorted_sources(config, state)
        if sources is not None:                 # wider candidate tiles: check the stage kernels again
            config = dataclasses.replace(config, sources=sources)
            _check_sorted_fit(group, context, config)
    starts = np.cumsum([0, *counts])
    views = {body.name: SliceView(KIND, "sph", "pos", "vel", np.arange(start, start + body.count), write="solver")
             for body, start in zip(group, starts, strict=False)}
    return Built(options=(sph.Options(config, state),), views=views)


# --------------------------------------------------------------------------------------------- builder

def make_geometry(source, material, placement, *, resolution, sampler, seed, options):
    """Fill a shape or a closed surface mesh with particles and place them in the world.

    Parameters
    ----------
    source : tuple
        ``('shape', shape)`` with a solid shape (``Box``, ``Sphere``, ``Ellipsoid``, ``Cylinder``,
        ``Capsule``, ``Mesh``), ``('mesh', Mesh)`` with a closed surface mesh, or ``('points', (points (n, 3),
        spacing or None))`` with particle positions in the body's own frame, used as they are.
    material : SphLiquid
        The body's material (checked here so that errors appear at ``add_deformable``).
    placement : shapes.Placement
        Position, orientation and scale of the shape.
    resolution : float or None
        Particle spacing in metres in the world; ``None`` means a tenth of the shortest side of the scaled
        bounding box. With a non-uniform scale the spacing is met along the most stretched axis and the
        other axes are sampled more densely; each particle keeps the volume it stands for. With given points
        it sets the volume each particle stands for; ``None`` there means the source's spacing, else the
        median nearest distance between the points.
    sampler : {'grid', 'poisson'}
        ``samplers.sample_particles`` method; given points take only ``'grid'``.
    seed : int
        Seeds the ``'poisson'`` sampler.
    options : Mapping
        The body's sph options (``walls``, ``smoothing``, ``step``), checked here.

    Returns
    -------
    samplers.Particles
        World positions, volumes and the world spacing.

    Raises
    ------
    SceneError
        A tetrahedral file or a shape without an inside, another kind's material, a bad option or
        resolution, no particle inside the shape, or points that are not an ``(n, 3)`` array of finite
        numbers.
    """
    try:
        kind, value = source
    except (TypeError, ValueError):
        raise _error(f"sph: the source must be ('shape', shape), ('mesh', Mesh) or ('points', (points, spacing)), "
                     f"got {source!r}") from None
    if kind not in SOURCES:
        raise _error(f"sph bodies are filled from shape= or mesh=, or start from points=; {kind}= is not accepted "
                     "(tetrahedral meshes are for fem and pbd bodies)")
    if kind == "mesh" and not isinstance(value, shapes.Mesh):
        raise _error(f"sph: mesh= must be a closed surface mesh (shapes.Mesh), got {type(value).__name__}")
    if kind == "points" and (not isinstance(value, (tuple, list)) or len(value) != 2):
        raise _error(f"sph: a points source is (points (n, 3), spacing or None), got {type(value).__name__}")
    if kind == "shape" and not isinstance(value, shapes.SOLIDS):
        names = ", ".join(solid.__name__ for solid in shapes.SOLIDS)
        raise _error(f"sph bodies need a solid shape ({names}), got {type(value).__name__}")
    if not isinstance(material, MATERIALS):
        names = ", ".join(item.__name__ for item in MATERIALS)
        raise _error(f"sph: the material must be {names}, got {type(material).__name__}")
    if not isinstance(placement, shapes.Placement):
        raise _error(f"sph: placement must be a shapes.Placement, got {type(placement).__name__}")
    _settings(options, "sph")
    if kind == "points":
        if sampler not in (None, "grid"):
            raise _error(f"sph: sampler={sampler!r} picks how a shape is filled; given points are used as they are")
        points, spacing = value
        if resolution is not None:
            stretch = float(np.max(np.abs(np.asarray(placement.scale, dtype=np.float64))))
            spacing = _resolution(None, placement, resolution) / stretch
        return samplers.place(samplers.point_particles(points, spacing), placement)
    spacing = _resolution(value, placement, resolution)
    stretch = float(np.max(np.abs(np.asarray(placement.scale, dtype=np.float64))))
    record = samplers.sample_particles(value, spacing / stretch, sampler=sampler, seed=seed)
    return samplers.place(record, placement)


def numerics(bodies, context):
    """MJCF custom numerics of the SPH bodies: none (every SPH size lives in the Config).

    Parameters
    ----------
    bodies : sequence of DeformableBody
        The SPH bodies of the scene.
    context : BuildContext
        The probe compile of the scene; not used here.

    Returns
    -------
    dict
        Numeric name -> values; empty: the model needs no custom numeric for these bodies.
    """
    return {}


def build(bodies, context):
    """Build the SPH Options (or the sph-rigid link) and one view per body.

    Parameters
    ----------
    bodies : sequence of DeformableBody
        The sph bodies of the scene, in ``index`` order.
    context : BuildContext
        The compiled scene.

    Returns
    -------
    Built
        ``options``: ``(ns.sph.Options(config, state),)`` with an ``ns.sph.Config`` (the all-pairs step) or,
        for a scene too large for it (``_path``), an ``ns.sph.SortedConfig`` and ``ns.sph.sorted_state`` (the
        cell-sorted step); when the bodies couple, ``(ns.coupling.Options(Link("sph", "rigid", ...)),)`` with
        ``coupled=True``; ``views``: a ``SliceView`` on ``pos`` / ``vel`` per body.

    Raises
    ------
    SceneError
        No body; a body of another kind, material or device; pinned or attached particles; bodies that
        disagree on ``walls``, ``smoothing``, viscosity or coupling; particles outside the domain; on the
        all-pairs step, more boundary pairs than an int32 index holds; on the simulator and trainium, a coupled
        scene whose all-pairs kernel needs more than one SBUF partition per environment or more than
        ``_INSTRUCTION_LIMIT`` instructions (the message gives the bytes or instructions, the 212,984-byte
        partition and how many particles can fit), or a cell-sorted scene whose wide kernels need more than one
        partition or whose environments do not fit the HBM of a NeuronCore
        (``_check_sorted_fit``); a cell-sorted scene with more cells or slots than float32 holds exactly; and,
        when coupling, a scene the sph-rigid link cannot run (the message lists what the link needs) or a
        selection without moving primitive geoms.
    """
    from neuron_sim.sph import solver as sph

    group = tuple(sorted(bodies, key=lambda body: body.index))
    if not group:
        raise _error("build_sph needs at least one sph body")
    _check_bodies(group, context)
    walls, smoothing, viscosity, step = _shared(group)
    selection = _selection(group)
    if selection is not None:
        _check_link(group, context)

    spacings = [body.geometry.spacing for body in group]
    spacing = min(spacings)
    support = smoothing * max(spacings)
    lower, upper = _domain(group, support)
    rest = max(body.material.rest_density for body in group)

    points, areas = _static_samples(context, walls, lower, upper, spacing)
    wall = np.full(len(points), _STATIC_WALL, dtype=np.int64)
    local = points.copy()
    owners, centers = [0], [np.zeros(3)]
    if selection is not None:
        for record, found, found_areas, found_local in _moving_samples(group, context, selection, spacing):
            wall = np.concatenate([wall, np.full(len(found), len(owners), dtype=np.int64)])
            points = np.concatenate([points, found])
            areas = np.concatenate([areas, found_areas])
            local = np.concatenate([local, found_local])
            centers.append(np.asarray(record.xpos) + _rotation(record.xquat) @ np.asarray(record.ipos))
            owners.append(record.body)

    counts = [body.count for body in group]
    nparticle, nboundary = sum(counts), len(points)
    nwall = len(owners) if nboundary else 0
    npair_boundary = nparticle * nboundary
    reach = support / spacing
    capacity = _capacity(nparticle, reach)
    itemsize = np.dtype(context.dtype).itemsize
    if step is None:
        path = _path(context.device, selection is not None, nparticle, nboundary, nwall, npair_boundary, capacity,
                     itemsize)
        if path == _SORTED and context.device not in ("sim", "trn"):
            _warn_host_switch(group, nparticle, nboundary, nwall, npair_boundary, capacity, itemsize)
    elif step == _SORTED and selection is not None:
        raise _error(f"sph bodies {_names(group)}: step='cell-sorted' does not run with the sph-rigid link "
                     "(couple=): the link moves and reads the boundary samples of the all-pairs step. Use "
                     "step='all-pairs' or step=None with couple=")
    else:
        path = step
    if path == _SORTED:
        config = _sorted_config(group, nparticle, nboundary, nwall, lower, upper, support, spacing, viscosity)
        _check_sorted_fit(group, context, config)
        return _build_sorted(group, context, config, support=support, spacing=spacing, points=points, areas=areas,
                             wall=wall, centers=centers, rest=rest)
    if npair_boundary > _PAIR_LIMIT:
        raise _error(f"sph bodies {_names(group)}: {nparticle} particles x {nboundary} boundary samples give "
                     f"{npair_boundary} boundary pairs, more than an int32 index holds; use a coarser "
                     "resolution, a smaller domain or walls='none'")
    _check_device_fit(group, context, reach, nparticle, nboundary, nwall, npair_boundary, capacity,
                      coupled=selection is not None, forced=step == _ALL_PAIRS)
    if npair_boundary > _PAIR_WARNING:
        warnings.warn(f"sph: {nparticle} particles x {nboundary} boundary samples = {npair_boundary} boundary "
                      "pairs per environment; every step tests each pair. A coarser resolution, a smaller domain "
                      "or walls='none' makes it smaller.", stacklevel=2)
    config = sph.Config(nparticle=nparticle, capacity=capacity, nparam=2, nboundary=nboundary, nwall=nwall,
                        nboundary_pair=npair_boundary, origin=tuple(float(item) for item in lower),
                        cell_size=support, viscosity=viscosity)

    nenv, dtype = int(context.nenv), np.dtype(context.dtype)
    state = sph.state(config, nenv, dtype)
    positions = np.concatenate([np.asarray(body.geometry.points) for body in group])
    velocity = np.concatenate([np.broadcast_to(body.velocity, (body.count, 3)) for body in group])
    mass = np.concatenate([body.material.particle_mass(np.asarray(body.geometry.volume)) for body in group])
    params = np.concatenate([np.broadcast_to(body.material.material_params(), (body.count, 2)) for body in group])
    owner = np.concatenate([np.full(body.count, body.index, dtype=np.int64) for body in group])
    state.pos[:] = positions
    state.vel[:] = velocity
    state.mass[:] = mass
    state.smoothing_length[:] = support
    state.material_id[:] = owner
    state.material_params[..., :2] = params
    state.support[:] = support
    state.dt[:] = context.timestep
    state.external_force[:] = mass[:, None] * np.asarray(context.gravity, dtype=np.float64)
    if nboundary:
        state.boundary_pos[:] = points
        state.boundary_mass[:] = rest * areas * spacing
        state.boundary_valid[:] = True
        state.wall_id[:] = wall
        state.wall_center[:] = np.asarray(centers[:nwall])
        state.wall_vel[:] = 0
        state.wall_omega[:] = 0
        state.boundary_pair[:] = np.stack(np.divmod(np.arange(npair_boundary, dtype=np.int64), nboundary), axis=1)
        state.boundary_pair_valid[:] = True

    topic = "sph" if selection is None else "coupling"
    starts = np.cumsum([0, *counts])
    views = {body.name: SliceView(KIND, topic, "pos", "vel", np.arange(start, start + body.count), write="solver")
             for body, start in zip(group, starts, strict=False)}
    if selection is None:
        return Built(options=(sph.Options(config, state),), views=views)

    from neuron_sim.coupling import solver as coupling

    boundary_local = np.broadcast_to(local, (nenv, nboundary, 3)).astype(dtype)
    wall_body_id = np.broadcast_to(np.asarray(owners, dtype=np.int32), (nenv, nwall)).copy()
    link = coupling.Link("sph", "rigid", config=config, initial=state, boundary_local=boundary_local,
                         wall_body_id=wall_body_id)
    return Built(options=(coupling.Options(link),), views=views, coupled=True)
