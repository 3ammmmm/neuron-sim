"""Two-way mechanical exchange at material points of a moving triangle mesh."""

from collections import namedtuple

import numpy as np

from neuron_sim.coupling.deformable.sph_fem_wall.static import BINDING
from neuron_sim.fem.core.fem_nodal_step.reference import fem_nodal_step
from neuron_sim.sph.boundary.sph_boundary.reference import sph_boundary
from neuron_sim.sph.core.sph_density.reference import run as sph_density
from neuron_sim.sph.core.sph_particle_step import sph_particle_step

WallStep = namedtuple('WallStep', BINDING.writes)


def sph_fem_wall(pos, vel, mass, valid, position, velocity, inv_mass, fixed, faces, weights,
                 surface_density, smoothing_length, reference_density, pressure_coefficient, viscosity, dt,
                 origin=(0, 0, 0)):
    """Advance only wall loads, using entry geometry for all diagnostics.

    Fluid (E,N,3) and solid (E,V,3) share precision. Each shared (B,3) row
    of faces lists ordered node indices for one sample's barycentric weights.
    surface_density broadcasts to (E,B) and includes the quadrature fraction
    of the face; multiply by current face area to get effective sample mass.
    Normals follow winding, not a unilateral cutoff. Collapsed faces are inert.

    reaction and torque are per sample on the solid about origin (3,) or
    (E,3). Tangential drag is noncentral: the two orbital moments sum to
    (particle - sample) cross drag per pair. support_reaction balances fixed
    node loads. dt is scalar or (E,); the four motion fields are exit states.
    """
    pos, position, velocity = map(np.asarray, (pos, position, velocity))
    dtype = pos.dtype
    if (position.ndim != 3 or position.shape[-1] != 3 or len(position) != len(pos)
            or position.shape != velocity.shape or position.dtype != dtype or velocity.dtype != dtype
            or dtype not in (np.float32, np.float64)):
        raise ValueError('expected matching float32/64 node states (env, node, 3) in particle precision')
    faces = np.asarray(faces)
    weights = np.asarray(weights, dtype=dtype)
    if faces.ndim != 2 or faces.shape[1] != 3 or faces.dtype.kind not in 'iu':
        raise ValueError('expected integer faces (sample, 3)')
    if np.any(faces < 0) or np.any(faces >= position.shape[1]):
        raise IndexError('wall node out of bounds')
    if (weights.shape != faces.shape or not np.isfinite(weights).all() or np.any(weights < 0)
            or np.any(abs(weights.sum(axis=1) - 1) > 8 * np.finfo(dtype).eps)):
        raise ValueError('expected nonnegative barycentric weights summing to one')
    step = np.broadcast_to(np.asarray(dt, dtype=dtype), (len(pos),))
    fixed = np.broadcast_to(fixed, position.shape[:2])
    inverse = np.broadcast_to(np.asarray(inv_mass, dtype=dtype), fixed.shape)
    if fixed.dtype != np.bool_ or not np.all(fixed | (np.isfinite(inverse) & (inverse > 0))):
        raise ValueError('expected boolean fixed mask and positive finite free inverse masses')
    if not np.all(np.isfinite(step) & (step >= 0)):
        raise ValueError('expected nonnegative finite time step')

    triangles = position[:, faces]
    first, second, third = triangles.transpose(2, 0, 1, 3)
    cross = np.cross(second - first, third - first)
    length = np.linalg.norm(cross, axis=-1)
    area = length / 2
    enabled = area > 0
    normal = np.divide(cross, length[..., None], out=np.zeros_like(cross), where=enabled[..., None])
    coefficient = np.broadcast_to(np.asarray(surface_density, dtype=dtype), area.shape)
    if not np.all(np.isfinite(coefficient) & (coefficient >= 0)):
        raise ValueError('expected finite nonnegative surface density')
    sample_mass = area * coefficient

    def interpolate(values):
        return np.where(enabled[..., None], (values * weights[..., None]).sum(axis=2), 0)

    point = interpolate(triangles)
    speed = interpolate(velocity[:, faces])
    mass = np.asarray(mass, dtype=dtype)
    active = np.asarray(valid, dtype=bool) & (mass > 0) & np.isfinite(mass)
    _, _, base = sph_density(pos, mass, active, smoothing_length)
    pairs = np.indices((pos.shape[1], len(faces))).reshape(2, -1).T
    pairs = np.broadcast_to(pairs, (len(pos), *pairs.shape))
    pair_valid = (active[:, :, None] & enabled[:, None, :]).reshape(pairs.shape[:2])
    centers = np.broadcast_to(np.asarray(origin, dtype=dtype), (len(pos), 3))
    boundary = sph_boundary(
        pos, vel, mass, base, active, point, sample_mass, enabled, np.broadcast_to(np.arange(len(faces)), area.shape),
        np.broadcast_to(centers[:, None], point.shape), speed, np.zeros_like(speed), pairs, pair_valid,
        smoothing_length, reference_density, pressure_coefficient, viscosity,
    )
    _, _, _, pressure_force, drag, reaction, _ = boundary
    fluid = sph_particle_step(pos, vel, mass, pressure_force + drag, 0, step, valid)
    load = np.zeros_like(position)
    np.add.at(load, (slice(None), faces), reaction[:, :, None] * weights[..., None])
    support = np.where(fixed[..., None], -load, 0)
    nodes = fem_nodal_step(np.empty((0, 4), dtype=int), np.empty((len(pos), 0, 4, 3), dtype=dtype), True,
                           load, inverse, fixed, position, velocity, step[:, None])
    return WallStep(point, speed, area, normal, enabled, sample_mass, *boundary, load, support,
                    *fluid, nodes.position, nodes.velocity)
