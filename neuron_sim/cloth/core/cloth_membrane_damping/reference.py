"""Material damping of linear triangles in cloth coordinates."""

from typing import NamedTuple

import numpy as np


class ClothMembraneDamping(NamedTuple):
    gradient: np.ndarray
    gradient_rate: np.ndarray
    strain_rate: np.ndarray
    stress: np.ndarray
    face_force: np.ndarray
    node_force: np.ndarray
    dissipation: np.ndarray
    valid: np.ndarray


def cloth_membrane_damping(
    reference: np.ndarray, position: np.ndarray, velocity: np.ndarray, faces: np.ndarray,
    stretch, shear, active=True,
) -> ClothMembraneDamping:
    """Use static UVs (V, 2) or (T, 3, 2), faces (T, 3) and states (E, V, 3).

    Nonnegative viscosities and boolean activity broadcast to (E, T).
    For Green strain rate D = sym(F.T @ Fdot), second Piola stress has
    diagonal stretch * Dii and off-diagonal shear * (2 * D12). Positive
    dissipation is reference area times S:D, the negative of force power.

    Face outputs start with (E, T); gradients end in (3, 2), material
    tensors in (2, 2), and corner forces in (3, 3) in face index order.
    Inactive faces or reference angle sine <= dtype epsilon give zeros
    and false validity. Current collapse alone does not invalidate F.
    """
    if position.ndim != 3 or position.shape[-1] != 3 or velocity.shape != position.shape:
        raise ValueError('expected node states (env, vertex, 3)')
    dtype = position.dtype
    if dtype not in (np.float32, np.float64) or velocity.dtype != dtype or reference.dtype != dtype:
        raise TypeError('expected matching float32 or float64 coordinates and velocities')
    if faces.ndim != 2 or faces.shape[1] != 3 or faces.dtype.kind not in 'iu':
        raise ValueError('expected integer faces (face, 3)')
    if np.any(faces < 0) or np.any(faces >= position.shape[1]):
        raise IndexError('face vertex out of bounds')
    if reference.shape == (position.shape[1], 2):
        reference = reference[faces]
    if reference.shape != (len(faces), 3, 2):
        raise ValueError('expected material coordinates per vertex or face corner')
    shape = (len(position), len(faces))
    active = np.broadcast_to(active, shape)
    if active.dtype != np.bool_:
        raise TypeError('expected boolean activity')

    first, second = np.moveaxis(reference[:, 1:] - reference[:, :1], 1, 0)
    determinant = first[:, 0] * second[:, 1] - first[:, 1] * second[:, 0]
    scale = np.hypot.reduce(first, axis=-1) * np.hypot.reduce(second, axis=-1)
    usable = np.abs(determinant) > np.finfo(dtype).eps * scale
    valid = active & usable
    adjugate = np.stack((second[:, 1], -second[:, 0], -first[:, 1], first[:, 0]), axis=-1)
    inverse = (adjugate / np.where(usable, determinant, 1)[:, None]).reshape(-1, 2, 2)
    inverse = np.where(usable[:, None, None], inverse, 0)
    area = np.where(valid, 0.5 * np.abs(determinant), 0)

    def gradient_of(state):
        corners = np.where(valid[..., None, None], state[:, faces], 0)
        return (corners[:, :, 1:] - corners[:, :, :1]).swapaxes(-1, -2) @ inverse

    def viscosity(value):
        coeff = np.where(valid, np.broadcast_to(np.asarray(value, dtype=dtype), shape), 0)
        if not np.all(np.isfinite(coeff) & (coeff >= 0)):
            raise ValueError('viscosities must be finite and nonnegative')
        return coeff

    gradient = gradient_of(position)
    gradient_rate = gradient_of(velocity)
    product = gradient.swapaxes(-1, -2) @ gradient_rate
    rate = 0.5 * (product + product.swapaxes(-1, -2))
    modulus = np.where(np.eye(2, dtype=bool), viscosity(stretch)[..., None, None],
                       2 * viscosity(shear)[..., None, None])
    stress = modulus * rate
    dissipation = area * np.sum(stress * rate, axis=(-2, -1))
    end_force = -area[..., None, None] * (inverse @ (gradient @ stress).swapaxes(-1, -2))
    face_force = np.concatenate((-end_force.sum(axis=2, keepdims=True), end_force), axis=2)
    node_force = np.zeros_like(position)
    np.add.at(node_force, (slice(None), faces), face_force)
    return ClothMembraneDamping(gradient, gradient_rate, rate, stress, face_force, node_force, dissipation, valid)
