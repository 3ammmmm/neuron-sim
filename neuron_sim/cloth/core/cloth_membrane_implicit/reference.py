"""Linearly implicit Green-strain membrane step on shared cloth nodes."""

from typing import NamedTuple

import numpy as np

from neuron_sim.cloth.core.surface_green_strain import surface_green_strain


class ClothMembraneImplicit(NamedTuple):
    valid: np.ndarray
    strain: np.ndarray
    face_force: np.ndarray
    tangent: np.ndarray
    damping: np.ndarray
    node_force: np.ndarray
    rhs: np.ndarray
    residual: np.ndarray
    reaction: np.ndarray
    velocity: np.ndarray
    position: np.ndarray


def _material(reference, points, active, stiffness, viscosity):
    dtype = points.dtype
    first, second = np.moveaxis(reference[:, 1:] - reference[:, :1], 1, 0)
    det = first[:, 0] * second[:, 1] - first[:, 1] * second[:, 0]
    scale = np.hypot.reduce(first, axis=1) * np.hypot.reduce(second, axis=1)
    usable = np.abs(det) > np.finfo(dtype).eps * scale
    valid = active & usable
    area = np.where(valid, 0.5 * np.abs(det), 0)
    inverse = np.stack((second[:, 1], -second[:, 0], -first[:, 1], first[:, 0]), axis=-1)
    inverse = np.where(usable[:, None], inverse, 0) / np.where(usable, det, 1)[:, None]
    inverse = inverse.reshape(-1, 2, 2)
    basis = np.concatenate((-inverse.sum(axis=1, keepdims=True), inverse), axis=1)
    edges = points[:, :, 1:] - points[:, :, :1]
    gradient = np.where(valid[..., None, None], edges, 0).swapaxes(-1, -2) @ inverse
    green = surface_green_strain(gradient, valid)
    strain = np.stack((green[..., 0, 0], green[..., 1, 1], 2 * green[..., 0, 1]), axis=-1)

    def weighted(values):
        coeff = np.stack([np.broadcast_to(np.asarray(value, dtype=dtype), valid.shape) for value in values], axis=-1)
        coeff = np.where(valid[..., None], coeff, 0)
        if not np.all(np.isfinite(coeff) & (coeff >= 0)):
            raise ValueError('expected finite nonnegative material coefficients')
        return area[..., None] * coeff

    elastic = weighted(stiffness)
    stress = elastic * strain
    warp, weft = np.moveaxis(gradient[..., None, :, :], -1, 0)
    du, dv = basis[..., :1], basis[..., 1:]
    modes = np.stack((du * warp, dv * weft, dv * warp + du * weft), axis=2).reshape(*valid.shape, 3, 9)
    transpose = modes.swapaxes(-1, -2)
    force = -(transpose @ stress[..., None]).reshape(*valid.shape, 3, 3)
    tensor = stress[..., [0, 2, 2, 1]].reshape(*valid.shape, 2, 2)
    geometric = basis @ tensor @ basis.swapaxes(-1, -2)
    blocks = geometric[..., :, None, :, None] * np.eye(3, dtype=dtype)[:, None, :]
    tangent = transpose @ (elastic[..., None] * modes) + blocks.reshape(*valid.shape, 9, 9)
    damping = transpose @ (weighted(viscosity)[..., None] * modes)
    return valid, strain, force, tangent, damping


def cloth_membrane_implicit(
    reference, position, velocity, faces, mass, external_force, dt, warp, weft, shear,
    stretch_damping=0., shear_damping=0., *, fixed=False, target_velocity=0., active=True, iterations=8,
) -> ClothMembraneImplicit:
    """Step (env, node, 3) states using static node or face-corner UVs.

    u is warp, v weft. Strain is (Euu, Evv, 2Euv). Material coefficients
    and active broadcast to (env, face); mass and fixed to (env, node).
    Inactive faces and reference angle sine <= eps contribute zero, while
    current collapse retains the geometric tangent. Face matrices use
    corner-major xyz order: K = -df_elastic/dx, C = -df_viscous/dv at x.

    For scalar h=dt>0 solve (M + h C + h² K) v' = M v + h (external +
    node_force), with elastic node_force at x and frozen damping geometry.
    Start at v with prescribed velocities substituted. Each simultaneous
    Richardson sweep divides the impulse defect by mass plus the assembled
    absolute face row sums of h C + h² K. No convergence assumption is made
    for indefinite compression. Residual is A v' - rhs on all rows; reaction
    is residual/h on supports, including prescribed acceleration. All nodes
    advance by h v'; zero target velocity holds the support stationary.
    """
    if position.ndim != 3 or position.shape[-1] != 3 or not (position.shape == velocity.shape == external_force.shape):
        raise ValueError('expected matching node vectors (env, node, 3)')
    dtype = position.dtype
    if dtype not in (np.float32, np.float64) or any(
        array.dtype != dtype for array in (velocity, external_force, reference)
    ):
        raise TypeError('expected matching float32 or float64 arrays')
    if faces.ndim != 2 or faces.shape[1] != 3 or faces.dtype.kind not in 'iu':
        raise ValueError('expected integer faces (face, 3)')
    if np.any(faces < 0) or np.any(faces >= position.shape[1]):
        raise IndexError('face vertex out of bounds')
    if reference.shape == (position.shape[1], 2):
        reference = reference[faces]
    if reference.shape != (len(faces), 3, 2):
        raise ValueError('expected UVs per node or face corner')
    active = np.broadcast_to(active, (len(position), len(faces)))
    fixed = np.broadcast_to(fixed, position.shape[:2])
    if fixed.dtype != np.bool_ or active.dtype != np.bool_:
        raise TypeError('expected boolean masks')
    mass = np.broadcast_to(np.asarray(mass, dtype=dtype), fixed.shape)
    if not np.all(np.isfinite(mass) & (mass >= 0)) or np.any(mass[~fixed] == 0):
        raise ValueError('expected nonnegative mass, positive on free nodes')
    dt = np.asarray(dt, dtype=dtype)
    if dt.ndim or not np.isfinite(dt) or dt <= 0:
        raise ValueError('expected a positive finite scalar dt')
    if isinstance(iterations, bool) or not isinstance(iterations, (int, np.integer)) or iterations < 0:
        raise ValueError('expected a nonnegative integer iteration count')

    valid, strain, force, tangent, damping = _material(
        reference, position[:, faces], active, (warp, weft, shear), (stretch_damping, stretch_damping, shear_damping),
    )

    def assemble(values):
        result = np.zeros_like(position)
        np.add.at(result, (slice(None), faces), values.reshape(*valid.shape, 3, 3))
        return result

    mass = mass[..., None]
    node_force = assemble(force)
    rhs = mass * velocity + dt * (external_force + node_force)
    operator = dt * (damping + dt * tangent)
    divisor = mass + assemble(np.abs(operator).sum(axis=-1))
    updated = np.where(fixed[..., None], np.asarray(target_velocity, dtype=dtype), velocity)

    def residual():
        local = updated[:, faces].reshape(*valid.shape, 9, 1)
        return mass * updated + assemble(operator @ local) - rhs

    for _ in range(iterations):
        updated[~fixed] -= residual()[~fixed] / divisor[~fixed]
    defect = residual()
    reaction = np.where(fixed[..., None], defect / dt, 0)
    return ClothMembraneImplicit(valid, strain, force, tangent, damping, node_force, rhs, defect,
                                 reaction, updated, position + dt * updated)
