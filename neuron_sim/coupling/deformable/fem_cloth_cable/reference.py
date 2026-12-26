"""One common force evaluation and semi-implicit step for three deformable grids."""

from typing import NamedTuple

import numpy as np

from neuron_sim.cable.core.cable_bending_geometry.reference import _normalize
from neuron_sim.coupling.deformable.fem_cable_coupling.reference import _nonnegative, _support


class Mesh(NamedTuple):
    position: np.ndarray
    velocity: np.ndarray
    inv_mass: np.ndarray
    fixed: np.ndarray = False
    internal_force: np.ndarray = 0
    external_force: np.ndarray = 0


class Binding(NamedTuple):
    nodes: np.ndarray
    weights: np.ndarray


class Joint(NamedTuple):
    first: Binding
    second: Binding
    stiffness: np.ndarray
    damping: np.ndarray = 0
    rest_length: np.ndarray | None = None


class Segments(NamedTuple):
    edges: np.ndarray
    rest_length: np.ndarray
    stiffness: np.ndarray
    damping: np.ndarray = 0


class Point(NamedTuple):
    position: np.ndarray
    velocity: np.ndarray
    force: np.ndarray


class Connection(NamedTuple):
    first: Point
    second: Point
    tension: np.ndarray | None


class Nodes(NamedTuple):
    exchange_force: np.ndarray
    total_force: np.ndarray
    reaction: np.ndarray
    position: np.ndarray
    velocity: np.ndarray


class Step(NamedTuple):
    axial: Connection
    fem_cable: Connection
    cloth_cable: Connection
    fem_cloth: Connection | None
    fem: Nodes
    cloth: Nodes
    cable: Nodes


def _sample(mesh, binding, widths):
    nodes = np.asarray(binding.nodes)
    if nodes.ndim != 2 or nodes.shape[1] not in widths or nodes.dtype.kind not in 'iu':
        raise ValueError('invalid material point topology')
    if np.any(nodes < 0) or np.any(nodes >= mesh.position.shape[1]):
        raise IndexError('material point outside its mesh')
    dtype = mesh.position.dtype
    weights = np.broadcast_to(np.asarray(binding.weights, dtype=dtype), (len(mesh.position), *nodes.shape))
    if not np.all(weights >= 0) or not np.all(abs(weights.sum(-1) - 1) <= nodes.shape[1] * np.finfo(dtype).eps):
        raise ValueError('expected barycentric weights')
    weight = weights[..., None]
    position = (weight * mesh.position[:, nodes]).sum(2)
    velocity = (weight * mesh.velocity[:, nodes]).sum(2)
    return position, velocity, nodes, weight


def _connect(joint, first, second, first_load, second_load):
    if first[0].shape != second[0].shape:
        raise ValueError('expected paired material points')
    gap = second[0] - first[0]
    relative = second[1] - first[1]
    shape = gap.shape[:2]
    spring = _nonnegative(joint.stiffness, shape, gap.dtype)
    damper = _nonnegative(joint.damping, shape, gap.dtype)
    tension = None
    if joint.rest_length is None:
        force = spring[..., None] * gap + damper[..., None] * relative
    else:
        rest = _nonnegative(joint.rest_length, shape, gap.dtype)
        length, direction = _normalize(gap)
        rate = (relative * direction).sum(-1)
        trial = spring * (length - rest) + damper * rate
        tension = np.where(length > rest, np.maximum(trial, 0), 0)
        force = tension[..., None] * direction

    def scatter(sample, load, value):
        position, velocity, nodes, weight = sample
        np.add.at(load, (slice(None), nodes), weight * value[:, :, None, :])
        return Point(position, velocity, value)

    return Connection(scatter(first, first_load, force), scatter(second, second_load, -force), tension)


def fem_cloth_cable(fem: Mesh, cloth: Mesh, cable: Mesh, segments: Segments,
                    fem_cable: Joint, cloth_cable: Joint, dt, *, fem_cloth: Joint | None = None) -> Step:
    """Sample all points before moving any node. Inputs are world-space (env, node, 3).

    Binding rows contain global node IDs in their own grid (tet: 4, triangle: 3,
    cable: 1 or 2); weights broadcast to (env, link, width). Joint order follows
    the argument name. Omitted rest length selects a zero-rest vector seam;
    a specified length selects unilateral axial pull, as for cable edges.
    Coefficients broadcast to (env, link), dt to (env, 1). Pass other current
    internal loads already assembled, excluding the explicit cable edges.
    Only the returned node positions and velocities are post-step.
    """
    dtype = fem.position.dtype
    nenv = len(fem.position)
    for mesh in (fem, cloth, cable):
        if (mesh.position.ndim != 3 or mesh.position.shape[::2] != (nenv, 3)
                or mesh.velocity.shape != mesh.position.shape):
            raise ValueError('expected matching (env, node, 3) states')
        if dtype not in (np.float32, np.float64) or mesh.position.dtype != dtype or mesh.velocity.dtype != dtype:
            raise TypeError('expected common float32 or float64 precision')
    step = _nonnegative(dt, (nenv, 1), dtype)[..., None]
    edges = np.asarray(segments.edges)
    if edges.ndim != 2 or edges.shape[1] != 2 or segments.rest_length is None:
        raise ValueError('expected cable edge pairs and rest lengths')
    axial = Joint(Binding(edges[:, :1], 1), Binding(edges[:, 1:], 1), segments.stiffness,
                  segments.damping, segments.rest_length)
    axial_load = np.zeros_like(cable.position)
    stretch = _connect(axial, _sample(cable, axial.first, (1,)), _sample(cable, axial.second, (1,)),
                       axial_load, axial_load)
    fem_load, cloth_load, cable_load = (np.zeros_like(mesh.position) for mesh in (fem, cloth, cable))
    anchor = _connect(fem_cable, _sample(fem, fem_cable.first, (4,)), _sample(cable, fem_cable.second, (1, 2)),
                      fem_load, cable_load)
    seam = _connect(cloth_cable, _sample(cloth, cloth_cable.first, (3,)), _sample(cable, cloth_cable.second, (1, 2)),
                    cloth_load, cable_load)
    surface = None
    if fem_cloth is not None:
        surface = _connect(fem_cloth, _sample(fem, fem_cloth.first, (4,)), _sample(cloth, fem_cloth.second, (3,)),
                           fem_load, cloth_load)

    def advance(mesh, exchange, axial_force=0):
        inv_mass, fixed = _support(mesh.position, mesh.inv_mass, mesh.fixed)
        total = exchange + axial_force
        total += np.asarray(mesh.internal_force, dtype=dtype)
        total += np.asarray(mesh.external_force, dtype=dtype)
        reaction = np.where(fixed[..., None], -total, 0)
        velocity = np.where(fixed[..., None], mesh.velocity, mesh.velocity + step * inv_mass[..., None] * total)
        position = np.where(fixed[..., None], mesh.position, mesh.position + step * velocity)
        return Nodes(exchange, total, reaction, position, velocity)

    return Step(stretch, anchor, seam, surface, advance(fem, fem_load), advance(cloth, cloth_load),
                advance(cable, cable_load, axial_load))
