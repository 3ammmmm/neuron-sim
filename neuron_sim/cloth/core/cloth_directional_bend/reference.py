"""Directional bending across paired material triangles."""

from typing import NamedTuple

import numpy as np

from neuron_sim.cloth.core.cloth_hinge_bending.reference import cloth_hinge_bending


class ClothDirectionalBend(NamedTuple):
    stiffness: np.ndarray
    angle: np.ndarray
    energy: np.ndarray
    force: np.ndarray
    node_force: np.ndarray
    valid: np.ndarray


def cloth_directional_bend(
    reference: np.ndarray, current: np.ndarray, hinges: np.ndarray, warp, weft, rest_angle=0.0, active=True
) -> ClothDirectionalBend:
    """Evaluate (H, 4) hinges on (E, V, 3) positions with static (H, 2, 3, 2) UVs.

    For (a,b,c,d), UV triangles follow (a,b,c) and (b,a,d); d=-1 marks
    a boundary. U is warp and V is weft. For each unit material edge
    (u,v), bending across it costs warp*v² + weft*u². Average both sides.
    Moduli, rest angle in radians and activity broadcast to (E, H).

    Angle about a->b and its deviation from rest wrap to (-pi, pi].
    Energy is half stiffness times squared deviation. Forces in row order
    (E, H, 4, 3) sum into node_force (E, V, 3); other fields are (E, H).
    Boundaries, inactive rows and collapsed reference or current triangles
    (origin angle sine <= dtype epsilon) give false validity and zeros.
    """
    if hinges.ndim != 2 or hinges.shape[1] != 4 or hinges.dtype.kind not in 'iu':
        raise ValueError('expected integer hinges (hinge, 4)')
    if reference.shape != (len(hinges), 2, 3, 2):
        raise ValueError('expected paired material coordinates (hinge, 2, 3, 2)')
    if reference.dtype != current.dtype or current.dtype not in (np.float32, np.float64):
        raise TypeError('expected matching float32 or float64 coordinates')
    shape = (len(current), len(hinges))
    active = np.broadcast_to(active, shape)
    if active.dtype != np.bool_:
        raise TypeError('expected boolean activity')
    warp, weft = (np.broadcast_to(np.asarray(value, dtype=current.dtype), shape) for value in (warp, weft))
    if np.any(warp < 0) or np.any(weft < 0):
        raise ValueError('expected nonnegative bending stiffness')

    boundary = hinges[:, 3] == -1
    indices = hinges.copy()
    indices[boundary, 3] = 0
    edge = reference[:, :, 1] - reference[:, :, 0]
    side = reference[:, :, 2] - reference[:, :, 0]
    area2 = edge[..., 0] * side[..., 1] - edge[..., 1] * side[..., 0]
    length = np.hypot.reduce(edge, axis=-1)
    threshold = np.finfo(current.dtype).eps * length * np.hypot.reduce(side, axis=-1)
    paired = ~boundary & np.all(np.abs(area2) > threshold, axis=-1)
    unit = edge / np.where(paired[:, None], length, 1)[..., None]
    weights = np.mean(unit**2, axis=1)
    stiffness = warp * weights[:, 1] + weft * weights[:, 0]
    stiffness = np.where(warp == weft, warp, stiffness)
    bend = cloth_hinge_bending(current, indices, rest_angle, stiffness, active & paired)
    return ClothDirectionalBend(np.where(bend.valid, stiffness, 0), *bend)
