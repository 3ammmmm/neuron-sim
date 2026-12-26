"""Reversible through-thickness thermal bending of orthotropic cloth."""

from typing import NamedTuple

import numpy as np

from neuron_sim.cloth.core.cloth_hinge_bending.reference import _principal, cloth_hinge_bending


class ClothThermalBend(NamedTuple):
    rest_angle: np.ndarray
    curvature: np.ndarray
    thermal_angle: np.ndarray
    target_angle: np.ndarray
    angle: np.ndarray
    moment: np.ndarray
    energy: np.ndarray
    force: np.ndarray
    node_force: np.ndarray
    reaction: np.ndarray
    valid: np.ndarray


def cloth_thermal_bend(reference, position, hinges, temperature_top, temperature_bottom,
                       thickness, alpha_warp, alpha_weft, rest_angle=0.0, stiffness=1.0,
                       fixed=False, active=True) -> ClothThermalBend:
    """Evaluate (H,4) ordered ABC/BAD pairs on float32/64 positions (E,V,3).

    Reference UVs (V,2) measure lengths along warp and weft. On each face,
    average nodal (E,V) top minus bottom temperatures, with top along the
    oriented normal. Project thermal expansion onto the in-plane direction
    across AB and multiply by this difference over positive thickness.
    Integrate curvature from each reference centroid to the edge; return
    their sum as thermal_angle and the distance-weighted mean as curvature.

    Material, permanent rest_angle and active broadcast to (E,H). The target
    is rest plus reversible rotation, wrapped to (-pi,pi] about A->B. Moment
    is the restoring torque -dE/dangle. Force (E,H,4,3) includes fixed nodes;
    reaction cancels node_force where fixed broadcasts true to (E,V).
    Inactive or collapsed reference/current pairs return zeros except for
    the unchanged history. Feed rest_angle, never target_angle, forward.
    """
    if position.ndim != 3 or position.shape[-1] != 3 or reference.shape != (position.shape[1], 2):
        raise ValueError('expected positions (env, vertex, 3) and reference (vertex, 2)')
    if temperature_top.shape != position.shape[:2] or temperature_bottom.shape != position.shape[:2]:
        raise ValueError('expected nodal surface temperatures (env, vertex)')
    dtype = position.dtype
    if dtype not in (np.float32, np.float64) or any(
        value.dtype != dtype for value in (reference, temperature_top, temperature_bottom)
    ):
        raise TypeError('expected matching float32 or float64 inputs')
    hinges = np.asarray(hinges)
    if hinges.ndim != 2 or hinges.shape[1] != 4 or hinges.dtype.kind not in 'iu':
        raise ValueError('expected integer hinges (hinge, 4)')
    if np.any(hinges < 0) or np.any(hinges >= len(reference)):
        raise IndexError('hinge vertex out of bounds')
    shape = (len(position), len(hinges))
    active = np.broadcast_to(active, shape)
    fixed = np.broadcast_to(fixed, position.shape[:2])
    if active.dtype != np.bool_ or fixed.dtype != np.bool_:
        raise TypeError('expected boolean active and fixed masks')

    start, end, left, right = reference[hinges.T]
    edge = end - start
    length = np.hypot.reduce(edge, axis=-1)
    sides = np.stack((left - start, right - end), axis=1)
    area2 = np.abs(edge[:, None, 0] * sides[..., 1] - edge[:, None, 1] * sides[..., 0])
    cutoff = np.finfo(dtype).eps * length[:, None] * np.hypot.reduce(sides, axis=-1)
    paired = (area2 > cutoff).all(axis=-1)
    enabled = active & paired
    length = np.where(paired, length, 1)
    distance = area2 / (3 * length[:, None])
    warp_weight, weft_weight = ((edge / length[:, None]) ** 2).T[::-1]

    def field(value):
        return np.broadcast_to(np.asarray(value, dtype=dtype), shape)

    history = field(rest_angle)
    depth, warp, weft, rest, spring = (
        np.where(enabled, field(value), 0) for value in (thickness, alpha_warp, alpha_weft, history, stiffness)
    )
    if not all(np.isfinite(value).all() for value in (depth, warp, weft, rest, spring)):
        raise ValueError('expected finite material and crease parameters')
    if np.any(enabled & (depth <= 0)) or np.any(spring < 0):
        raise ValueError('expected positive thickness and nonnegative stiffness')

    delta = np.where(enabled[..., None], (temperature_top - temperature_bottom)[:, hinges], 0)
    face_delta = (delta[..., :2].sum(axis=-1, keepdims=True) + delta[..., 2:]) / 3
    alpha = warp * warp_weight + weft * weft_weight
    thermal = (face_delta * distance).sum(axis=-1) * alpha / np.where(enabled, depth, 1)
    curvature = thermal / np.where(paired, distance.sum(axis=-1), 1)
    target = _principal(rest + thermal)
    bend = cloth_hinge_bending(position, hinges, target, spring, enabled)
    curvature, thermal, target = (np.where(bend.valid, value, 0) for value in (curvature, thermal, target))
    moment = -spring * _principal(bend.angle - target)
    reaction = np.where(fixed[..., None], -bend.node_force, 0)
    return ClothThermalBend(history.copy(), curvature, thermal, target, bend.angle, moment,
                            bend.energy, bend.force, bend.node_force, reaction, bend.valid)
