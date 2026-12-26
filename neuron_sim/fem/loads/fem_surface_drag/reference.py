"""Two-sided quadratic drag on a moving linear FEM boundary mesh."""

from typing import NamedTuple

import numpy as np


class FemSurfaceDrag(NamedTuple):
    area: np.ndarray
    normal: np.ndarray
    material_velocity: np.ndarray
    face_force: np.ndarray
    external_force: np.ndarray
    total_force: np.ndarray
    total_moment: np.ndarray
    fluid_force: np.ndarray
    fluid_moment: np.ndarray
    dissipation_power: np.ndarray


def fem_surface_drag(position, velocity, faces, flow, density, normal_coeff, tangent_coeff) -> FemSurfaceDrag:
    """Integrate on boundary faces (F, 3), supplied once in either winding.

    Node states are (E, N, 3); world flow broadcasts to the same shape.
    Density and nonnegative coefficients broadcast to (E, F). For relative
    flow u = fluid - material, traction is rho/2 times the sum of C |v| v
    for its normal and tangential projections v.

    Material velocity (E, F, 7, 3) uses vertices, opposite edge midpoints
    and centroid, in that order. This positive rule integrates cubics exactly.
    Collapsed faces have zero normals and loads. External force includes
    fixed nodes; constraints belong to fem_nodal_step. Totals, opposite fluid
    reactions and positive power loss are per environment, moments about zero.
    """
    if position.ndim != 3 or position.shape[-1] != 3 or velocity.shape != position.shape:
        raise ValueError('expected matching node states (env, node, 3)')
    dtype = position.dtype
    if dtype not in (np.float32, np.float64) or velocity.dtype != dtype:
        raise TypeError('expected matching float32 or float64 states')
    if faces.ndim != 2 or faces.shape[1] != 3 or faces.dtype.kind not in 'iu':
        raise ValueError('expected integer boundary faces (face, 3)')
    if np.any(faces < 0) or np.any(faces >= position.shape[1]):
        raise IndexError('face node out of bounds')

    def parameter(value):
        field = np.broadcast_to(np.asarray(value, dtype=dtype), (len(position), len(faces)))
        if not np.all(np.isfinite(field) & (field >= 0)):
            raise ValueError('density and drag coefficients must be finite and nonnegative')
        return field[..., None]

    first, second, third = np.moveaxis(position[:, faces], 2, 0)
    cross = np.cross(second - first, third - first)
    twice_area = np.linalg.norm(cross, axis=-1)
    area = twice_area / 2
    normal = np.divide(cross, twice_area[..., None], out=np.zeros_like(cross), where=twice_area[..., None] > 0)

    vertices = np.eye(3, dtype=dtype)
    basis = np.vstack((vertices, (1 - vertices) / 2, np.full((1, 3), 1 / 3, dtype=dtype)))
    weights = np.array([3, 3, 3, 8, 8, 8, 27], dtype=dtype) / 60
    material_velocity = basis @ velocity[:, faces]
    flow = np.broadcast_to(np.asarray(flow, dtype=dtype), position.shape)
    relative = basis @ (flow - velocity)[:, faces]
    speed = np.sum(relative * normal[:, :, None], axis=-1)
    tangent = relative - speed[..., None] * normal[:, :, None]
    slip = np.linalg.norm(tangent, axis=-1)
    pressure = parameter(normal_coeff) * np.abs(speed) * speed
    shear = parameter(tangent_coeff) * slip
    scale = area[..., None] * parameter(density) * weights / 2
    force = scale[..., None] * (pressure[..., None] * normal[:, :, None] + shear[..., None] * tangent)
    power = np.sum(scale * (pressure * speed + shear * slip**2), axis=(1, 2))

    external_force = np.zeros_like(position)
    np.add.at(external_force, (slice(None), faces), basis.T @ force)
    total = external_force.sum(axis=1)
    moment = np.cross(position, external_force).sum(axis=1)
    return FemSurfaceDrag(area, normal, material_velocity, force.sum(axis=2), external_force,
                          total, moment, -total, -moment, power)
