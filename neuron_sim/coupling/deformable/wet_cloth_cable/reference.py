"""Distributed compliant seams on swelling cloth and oriented cables."""

from typing import NamedTuple

import numpy as np

from neuron_sim.coupling.deformable.wet_cloth_cable.static import BINDING as BINDING
from neuron_sim.cloth.thermal.cloth_hygrostrain.reference import cloth_hygrostrain


class WetClothCable(NamedTuple):
    reference_metric: np.ndarray
    face_valid: np.ndarray
    internal_force: np.ndarray
    reference_length: np.ndarray
    cloth_length: np.ndarray
    cable_length: np.ndarray
    length: np.ndarray
    valid: np.ndarray
    cloth_point: np.ndarray
    cable_point: np.ndarray
    relative_velocity: np.ndarray
    cloth_point_force: np.ndarray
    cable_point_force: np.ndarray
    cloth_attachment: np.ndarray
    cable_force: np.ndarray
    cloth_force: np.ndarray


def wet_cloth_cable(
    reference, faces, bindings, cloth_position, cloth_velocity, cable_position, cable_velocity,
    moisture, alpha_warp, alpha_weft, warp, weft, shear, cloth_interval, cable_interval,
    stiffness, damping, enabled=True, active=True,
) -> WetClothCable:
    """Evaluate forces without advancing the (env, node, 3) states.

    Dry UVs, faces, moisture, material and enabled follow cloth_hygrostrain.
    Each shared binding is (face, local corner A, B, cable node C, D).
    Intervals broadcast to (env, link, 2); each pair in [0,1] traverses
    A->B or C->D in either direction. Coefficients per current unit length
    and active broadcast to (env, link). Rows add, including overlaps.

    reference_length is the full wet material edge. Integrate over the mean
    of the two current sublengths, with two Gauss samples in traversal order.
    Point forces include half the measure each; relative motion is cable
    minus cloth. Moisture changes internal forces, not the zero seam gap.
    Disabled, invalid-face, zero-span and collapsed links have zero link
    outputs. Only inactive rows may contain padding indices or parameters.
    """
    wet = cloth_hygrostrain(reference, cloth_position, faces, moisture, alpha_warp, alpha_weft,
                            warp, weft, shear, enabled=enabled)
    dtype = cloth_position.dtype
    if (cloth_velocity.shape != cloth_position.shape or cable_position.ndim != 3
            or cable_position.shape[-1] != 3 or len(cable_position) != len(cloth_position)
            or cable_velocity.shape != cable_position.shape):
        raise ValueError('expected matching (env, node, 3) states')
    if any(state.dtype != dtype for state in (cloth_velocity, cable_position, cable_velocity)):
        raise TypeError('expected matching state precision')
    bindings = np.asarray(bindings)
    if bindings.ndim != 2 or bindings.shape[1] != 5 or bindings.dtype.kind not in 'iu':
        raise ValueError('expected integer (link, 5) bindings')
    shape = (len(cloth_position), len(bindings))
    active = np.broadcast_to(active, shape)
    if active.dtype != np.bool_:
        raise TypeError('expected boolean active mask')
    env, link = np.nonzero(active)
    rows = bindings[link]
    if (np.any(rows < 0) or np.any(rows[:, 0] >= len(faces)) or np.any(rows[:, 1:3] >= 3)
            or np.any(rows[:, 3:] >= cable_position.shape[1])):
        raise IndexError('active binding out of range')
    face, corners, nodes = rows[:, 0], rows[:, 1:3], rows[:, 3:]
    vertices = faces[face[:, None], corners]

    def field(value, *axes):
        return np.broadcast_to(np.asarray(value, dtype=dtype), (*shape, *axes))[active]

    cloth_span, cable_span = field(cloth_interval, 2), field(cable_interval, 2)
    for span in (cloth_span, cable_span):
        if not np.all((span >= 0) & (span <= 1)):
            raise ValueError('interval ends must lie in [0, 1]')
    spring, drag = field(stiffness), field(damping)
    for coefficient in (spring, drag):
        if not np.all(np.isfinite(coefficient) & (coefficient >= 0)):
            raise ValueError('expected finite nonnegative seam coefficients')

    cloth = cloth_position[env[:, None], vertices]
    cable = cable_position[env[:, None], nodes]

    def sublength(points, span):
        return np.linalg.norm(points[:, 1] - points[:, 0], axis=1) * abs(span[:, 1] - span[:, 0])

    cloth_size, cable_size = sublength(cloth, cloth_span), sublength(cable, cable_span)
    keep = wet.valid[env, face] & (cloth_size > 0) & (cable_size > 0)
    valid = np.zeros(shape, dtype=bool)
    valid[active] = keep
    env, link, face = env[keep], link[keep], face[keep]
    vertices, nodes = vertices[keep], nodes[keep]
    uv = reference[vertices] if reference.ndim == 2 else reference[face[:, None], corners[keep]]
    rest = np.linalg.norm((uv[:, 1] - uv[:, 0]) * wet.stretch[env, face], axis=1)
    length = (cloth_size[keep] + cable_size[keep]) / 2
    gauss = (1 + np.array([-1, 1], dtype=dtype) / np.sqrt(dtype.type(3))) / 2

    def sample(points, velocity, indices, span):
        ends = span[keep]
        coord = ends[:, :1] + (ends[:, 1:] - ends[:, :1]) * gauss
        basis = np.stack((1 - coord, coord), axis=-1)
        speed = velocity[env[:, None], indices]
        if not np.isfinite(speed).all() or not np.isfinite(points[keep]).all():
            raise ValueError('expected finite seam states')
        return basis, basis @ points[keep], basis @ speed

    cloth_basis, cloth_point, cloth_speed = sample(cloth, cloth_velocity, vertices, cloth_span)
    cable_basis, cable_point, cable_speed = sample(cable, cable_velocity, nodes, cable_span)
    relative = cable_speed - cloth_speed
    traction = spring[keep, None, None] * (cable_point - cloth_point) + drag[keep, None, None] * relative
    force = (length[:, None, None] / 2) * traction

    def reduce_nodes(position, indices, basis, load):
        result = np.zeros_like(position)
        np.add.at(result, (env[:, None], indices), basis.swapaxes(1, 2) @ load)
        return result

    attachment = reduce_nodes(cloth_position, vertices, cloth_basis, force)
    cable_force = reduce_nodes(cable_position, nodes, cable_basis, -force)

    def expand(values):
        result = np.zeros((*shape, *values.shape[1:]), dtype=values.dtype)
        result[env, link] = values
        return result

    return WetClothCable(
        wet.reference_metric, wet.valid, wet.node_force, expand(rest), expand(cloth_size[keep]),
        expand(cable_size[keep]), expand(length), valid, expand(cloth_point), expand(cable_point),
        expand(relative), expand(force), expand(-force), attachment, cable_force, wet.node_force + attachment,
    )
