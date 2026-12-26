"""Explicit heat exchange at material points on the current FEM surface."""

from typing import NamedTuple

import numpy as np

from neuron_sim.coupling.deformable.mpm_fem_surface_heat.static import BINDING as BINDING

from neuron_sim.mpm.thermal.mpm_heat_capacity_curve.reference import run as apply_heat


class SurfaceHeat(NamedTuple):
    active: np.ndarray
    sample_area: np.ndarray
    sample_position: np.ndarray
    surface_temperature: np.ndarray
    sample_particle_temperature: np.ndarray
    sample_heat: np.ndarray
    particle_heat: np.ndarray
    node_heat: np.ndarray
    particle_external_heat: np.ndarray
    node_external_heat: np.ndarray
    initial_specific_enthalpy: np.ndarray
    specific_enthalpy: np.ndarray
    particle_temperature: np.ndarray
    node_temperature: np.ndarray


def run(mass, particle_temperature, material, valid, knot_temperature, specific_heat,
        reference_temperature, reference_enthalpy, position, node_temperature, capacity,
        faces, samples, barycentric, area_fraction, conductance, dt, env_active=True,
        sample_active=True, node_fixed=False, particle_fixed=False) -> SurfaceHeat:
    """Advance one frame without changing inputs. Particle and node states are (env, item).

    Shared faces index three nodes; each samples row is (particle, face). Material
    coordinates are (sample, 3). Fractions and per-area conductance broadcast to
    (env, sample), dt to (env,). Each fraction applies independently to its face.
    Disabled, invalid, massless, collapsed or zero-rate contacts have zero diagnostics,
    as do contacts touching a zero-capacity free node with positive basis weight.
    Equal temperatures do not disable contact. Positive sample heat enters particles.
    Both endpoint heat arrays precede constraints; external heat cancels fixed loads.
    Feed both returned temperatures into the next step; enthalpies follow the MPM curve.
    """
    dtype = mass.dtype
    if dtype not in (np.float32, np.float64) or any(
        field.dtype != dtype for field in (position, node_temperature, particle_temperature, barycentric)
    ):
        raise TypeError('expected common float32 or float64 precision')
    if (mass.ndim != 2 or any(field.shape != mass.shape for field in (particle_temperature, valid, material))
            or node_temperature.ndim != 2 or len(node_temperature) != len(mass)
            or position.shape != (*node_temperature.shape, 3)):
        raise ValueError('inconsistent particle or node state')
    faces, samples = np.asarray(faces), np.asarray(samples)
    if (faces.ndim != 2 or faces.shape[1] != 3 or samples.ndim != 2 or samples.shape[1] != 2
            or faces.dtype.kind not in 'iu' or samples.dtype.kind not in 'iu'
            or np.any(faces < 0) or np.any(faces >= node_temperature.shape[1])
            or np.any(samples < 0) or np.any(samples[:, 0] >= mass.shape[1]) or np.any(samples[:, 1] >= len(faces))):
        raise ValueError('invalid triangle or particle-face indices')
    if (barycentric.shape != (len(samples), 3) or not np.isfinite(barycentric).all() or np.any(barycentric < 0)
            or np.any(abs(barycentric.sum(axis=1) - 1) > 16 * np.finfo(dtype).eps)):
        raise ValueError('expected nonnegative unit-sum material coordinates')
    masks = valid, env_active, sample_active, node_fixed, particle_fixed
    if any(np.asarray(mask).dtype != np.bool_ for mask in masks):
        raise TypeError('expected boolean masks')

    def nonnegative(value, shape):
        field = np.broadcast_to(np.asarray(value, dtype=dtype), shape)
        if not np.isfinite(field).all() or np.any(field < 0):
            raise ValueError('expected finite nonnegative thermal parameters')
        return field

    shape = len(mass), len(samples)
    fraction = nonnegative(area_fraction, shape)
    if np.any(fraction > 1):
        raise ValueError('area fraction exceeds one')
    rate = nonnegative(conductance, shape) * nonnegative(dt, (len(mass),))[:, None]
    capacity = nonnegative(capacity, node_temperature.shape)
    node_fixed = np.broadcast_to(node_fixed, node_temperature.shape)
    particle_fixed = np.broadcast_to(particle_fixed, mass.shape)
    enabled = np.broadcast_to(env_active, (len(mass),))[:, None] & np.broadcast_to(sample_active, shape)
    particles, face_ids = samples.T
    rows, slots = np.nonzero(enabled & valid[:, particles] & (mass[:, particles] > 0) & (rate > 0) & (fraction > 0))
    vertices = faces[face_ids[slots]]
    nodes = rows[:, None], vertices
    triangle = position[nodes]
    normal = np.cross(triangle[:, 1] - triangle[:, 0], triangle[:, 2] - triangle[:, 0])
    area = .5 * np.linalg.norm(normal, axis=1) * fraction[rows, slots]
    usable = (area > 0) & np.all((barycentric[slots] == 0) | node_fixed[nodes] | (capacity[nodes] > 0), axis=1)
    rows, slots = rows[usable], slots[usable]
    nodes = rows[:, None], vertices[usable]
    points = rows, particles[slots]
    contact = rows, slots
    basis = barycentric[slots]
    active = np.zeros(shape, bool)
    active[contact] = True
    sample_area = np.zeros(shape, dtype)
    sample_area[contact] = area[usable]
    location = np.zeros((*shape, 3), dtype)
    location[contact] = (basis[..., None] * triangle[usable]).sum(axis=1)
    source = np.zeros(shape, dtype)
    source[contact] = particle_temperature[points]
    surface = np.zeros(shape, dtype)
    temperatures = node_temperature[nodes]
    surface[contact] = (basis * temperatures).sum(axis=1)
    gap = (basis * (temperatures - source[contact][:, None])).sum(axis=1)
    exchange = np.zeros(shape, dtype)
    exchange[contact] = rate[contact] * area[usable] * gap

    particle_heat = np.zeros_like(mass)
    node_heat = np.zeros_like(node_temperature)
    np.add.at(particle_heat, points, exchange[contact])
    np.add.at(node_heat, nodes, -basis * exchange[contact][:, None])
    particle_external = np.where(particle_fixed, -particle_heat, 0)
    node_external = np.where(node_fixed, -node_heat, 0)
    updated = node_temperature.copy()
    moving = ~node_fixed & (node_heat != 0)
    updated[moving] += node_heat[moving] / capacity[moving]
    state = apply_heat(mass, particle_temperature, particle_heat + particle_external, material, valid,
                       knot_temperature, specific_heat, reference_temperature, reference_enthalpy)
    return SurfaceHeat(active, sample_area, location, surface, source, exchange, particle_heat, node_heat,
                       particle_external, node_external, state.initial_specific_enthalpy, state.specific_enthalpy,
                       state.particle_temperature, updated)
