"""Reversible membrane swelling and differential bending at shared edges."""

from typing import NamedTuple

import numpy as np

from neuron_sim.cloth.seams.cloth_hygro_seam.static import BINDING as BINDING
from neuron_sim.cloth.seams.cloth_hygro_seam.static import edge_frames
from neuron_sim.cloth.core.cloth_hinge_bending.reference import _principal
from neuron_sim.cloth.thermal.cloth_hygrostrain.reference import cloth_hygrostrain
from neuron_sim.cloth.seams.cloth_seam_rotation.reference import _frames


class ClothHygroSeam(NamedTuple):
    reference_metric: np.ndarray
    membrane_energy: np.ndarray
    face_force: np.ndarray
    face_valid: np.ndarray
    natural_angle: np.ndarray
    angle: np.ndarray
    bending_energy: np.ndarray
    moment: np.ndarray
    seam_force: np.ndarray
    node_force: np.ndarray
    reaction: np.ndarray
    valid: np.ndarray


def cloth_hygro_seam(reference, position, faces, seams, moisture, alpha_warp, alpha_weft,
                     warp, weft, shear, coupling, stiffness, rest_angle=0., fixed=False,
                     enabled=True, released=False) -> ClothHygroSeam:
    """Evaluate (E,V,3) nodes, (E,T) moisture and static (S,4) seams.

    Each row (a,b,left,right) names two face indices and the positive axis
    a->b. UVs (T,3,2) or (V,2) are dry warp/weft coordinates. Material
    inputs and enabled broadcast to (E,T); seam parameters to (E,S).
    Natural angle = rest_angle + coupling * (right - left) in terms of
    free wet/dry edge length ratios. Angles and spring error use (-pi,pi].
    Positive rotation takes the left interior ray to the negated right ray.

    Released seams, invalid materials or collapsed current frames produce
    zero seam fields. Membranes retain the cloth_hygrostrain validity rule
    and are counted once per face, independently of seam count or release.
    Seam forces follow (side, a/b/tip, xyz); fixed (E,V) gets reactions.
    """
    membrane = cloth_hygrostrain(reference, position, faces, moisture, alpha_warp, alpha_weft,
                                warp, weft, shear, fixed, enabled)
    nodes, corners = edge_frames(faces, seams)
    sides = seams[:, 2:]
    shape = (len(position), len(seams))
    released = np.broadcast_to(released, shape)
    if released.dtype != np.bool_:
        raise TypeError('expected boolean release mask')
    active = ~released & membrane.valid[:, sides].all(axis=-1)
    points = np.where(active[..., None, None, None], position[:, nodes], 0)
    _, _, angle, couple, gradient, valid = _frames(points, active)

    dry = reference[faces] if reference.ndim == 2 else reference
    endpoints = dry[sides[..., None], corners]
    endpoints = np.where(np.isfinite(endpoints), endpoints, 0)
    edge = endpoints[..., 1, :] - endpoints[..., 0, :]
    length = np.hypot.reduce(edge, axis=-1)
    wet = edge * membrane.stretch[:, sides]
    ratio = np.hypot.reduce(wet, axis=-1) / np.where(length > 0, length, 1)

    def field(value):
        field = np.where(valid, np.broadcast_to(np.asarray(value, dtype=position.dtype), shape), 0)
        if not np.isfinite(field).all():
            raise ValueError('expected finite parameters on valid seams')
        return field

    spring = field(stiffness)
    if np.any(spring < 0):
        raise ValueError('expected nonnegative bending stiffness')
    natural = _principal(field(rest_angle) + field(coupling) * (ratio[..., 1] - ratio[..., 0]))
    error = _principal(angle - natural)
    torque = -spring * error
    moment = torque[..., None, None] * couple
    force = torque[..., None, None, None] * gradient
    total = membrane.node_force
    np.add.at(total, (slice(None), nodes), force)
    reaction = np.where(np.broadcast_to(fixed, position.shape[:2])[..., None], -total, 0)
    return ClothHygroSeam(membrane.reference_metric, membrane.energy, membrane.face_force, membrane.valid,
                          natural, angle, .5 * spring * error**2, moment, force, total, reaction, valid)
