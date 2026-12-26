"""SPH contact-line geometry and uncompensated Young force."""

import numpy as np


def sph_wetting(pos, mass, density, valid, material, neighbor_id, neighbor_valid,
                boundary_pos, boundary_volume, boundary_valid, wall_id, pair, pair_valid,
                smoothing_length, surface_tension, contact_angle, *, gradient_threshold=0):
    """Return fluid geometry, per-particle/wall contact geometry and both forces.

    Particle fields (E,N) use directed fluid neighbors (E,N,K). Boundary
    samples (E,B) have local wall IDs and effective volumes. Each enabled
    (E,P,2) particle/sample slot counts once. Vector fields append xyz.
    contact_angle[wall, material] is measured through liquid in radians.

    Both normals point out of their occupied phase (liquid or solid), using
    negative Poly6 color gradients. The oriented line is wall x normal;
    tangent points across it along the wall, out of the wetted region.
    V |grad_liquid x grad_solid| approximates contact length. Multiply by
    scalar sigma and (cos(target) - cos(actual)) along tangent. Degenerate
    contacts have zero line, tangent, target normal and force.
    """
    pos = np.asarray(pos)
    if pos.ndim != 3 or pos.shape[-1] != 3 or pos.dtype not in (np.float32, np.float64):
        raise ValueError('expected float32 or float64 pos (E,N,3)')
    dtype = pos.dtype
    environments, particles = pos.shape[:2]

    def field(value, shape, kind=dtype):
        array = np.asarray(value, dtype=kind)
        if array.shape != shape or (kind is None and array.dtype.kind not in 'iu'):
            raise ValueError(f'expected shape {shape} and type {kind or "integer"}')
        return array

    angles = np.asarray(contact_angle, dtype=dtype)
    if angles.ndim != 2 or not np.all(np.isfinite(angles) & (angles >= 0) & (angles <= dtype.type(np.pi))):
        raise ValueError('expected contact_angle (wall, material) in [0, pi]')
    walls, materials = angles.shape
    radius = field(smoothing_length, ())
    sigma = field(surface_tension, ())
    threshold = field(gradient_threshold, ())
    if not np.isfinite([radius, sigma, threshold]).all() or radius <= 0 or sigma < 0 or threshold < 0:
        raise ValueError('expected finite h > 0, surface_tension and gradient_threshold >= 0')
    mass = field(mass, pos.shape[:2])
    density = field(density, mass.shape)
    material = field(material, mass.shape, None)
    active = field(valid, mass.shape, bool) & np.isfinite(pos).all(axis=-1)
    active &= np.isfinite(mass) & (mass > 0) & np.isfinite(density) & (density > 0)
    if np.any((material[active] < 0) | (material[active] >= materials)):
        raise ValueError('material out of range')
    volume = np.divide(mass, density, out=np.zeros_like(mass), where=active)
    boundary_pos = np.asarray(boundary_pos, dtype=dtype)
    if boundary_pos.ndim != 3 or boundary_pos.shape[::2] != (environments, 3):
        raise ValueError('expected boundary_pos (E,B,3)')
    boundary_volume = field(boundary_volume, boundary_pos.shape[:2])
    wall_id = field(wall_id, boundary_volume.shape, None)
    enabled = field(boundary_valid, boundary_volume.shape, bool) & np.isfinite(boundary_pos).all(axis=-1)
    enabled &= np.isfinite(boundary_volume) & (boundary_volume > 0)

    def accumulate(output, index, delta, weights):
        distance2 = np.sum(delta * delta, axis=-1)
        inside = distance2 < radius * radius
        radial = 1 - distance2[inside] / (radius * radius)
        scale = dtype.type(945 / (32 * np.pi)) / radius**5
        factor = weights[inside] * scale * radial * radial
        np.add.at(output, tuple(axis[inside] for axis in index), factor[:, None] * delta[inside])

    flags = np.asarray(neighbor_valid, dtype=bool)
    if flags.ndim != 3 or flags.shape[:2] != mass.shape:
        raise ValueError('expected neighbor_valid (E,N,K)')
    ids = field(neighbor_id, flags.shape, None)
    env, center, slot = np.nonzero(flags)
    other = ids[env, center, slot]
    if np.any(other < 0) or np.any(other >= particles):
        raise ValueError('neighbor_id out of range')
    keep = active[env, center] & active[env, other]
    left = env[keep], center[keep]
    right = env[keep], other[keep]
    gradient = np.zeros_like(pos)
    accumulate(gradient, left, pos[right] - pos[left], volume[right])

    flags = np.asarray(pair_valid, dtype=bool)
    if flags.ndim != 2 or len(flags) != environments:
        raise ValueError('expected pair_valid (E,P)')
    pair = field(pair, (*flags.shape, 2), None)
    env, slot = np.nonzero(flags)
    center, sample = pair[env, slot].T
    if (np.any(center < 0) or np.any(center >= particles)
            or np.any(sample < 0) or np.any(sample >= boundary_pos.shape[1])):
        raise ValueError('boundary pair out of range')
    keep = active[env, center] & enabled[env, sample]
    fluid = env[keep], center[keep]
    boundary = env[keep], sample[keep]
    owner = wall_id[boundary]
    if np.any(owner < 0) or np.any(owner >= walls):
        raise ValueError('wall_id out of range')
    wall_gradient = np.zeros((environments, particles, walls, 3), dtype)
    accumulate(wall_gradient, (*fluid, owner), boundary_pos[boundary] - pos[fluid], boundary_volume[boundary])

    def unit(vector, cutoff):
        length = np.linalg.norm(vector, axis=-1)
        mask = length > cutoff
        direction = np.divide(vector, length[..., None], where=mask[..., None], out=np.zeros_like(vector))
        return direction, length, mask

    normal, strength, _ = unit(-gradient, threshold)
    wall_normal, wall_strength, _ = unit(-wall_gradient, threshold)
    line, sine, contact = unit(np.cross(wall_normal, normal[:, :, None]), 16 * np.finfo(dtype).eps)
    tangent = np.cross(line, wall_normal)
    target_normal = np.zeros_like(line)
    contact_force = np.zeros_like(line)
    env, center, wall = indices = np.nonzero(contact)
    fluid = env, center
    angle = angles[wall, material[fluid]]
    cosine = np.cos(angle)
    target_normal[indices] = cosine[:, None] * wall_normal[indices] + np.sin(angle)[:, None] * tangent[indices]
    actual = np.sum(normal[fluid] * wall_normal[indices], axis=-1)
    length = volume[fluid] * strength[fluid] * wall_strength[indices] * sine[indices]
    contact_force[indices] = (sigma * length * (cosine - actual))[:, None] * tangent[indices]
    return dict(gradient=gradient, normal=normal, wall_normal=wall_normal, contact=contact,
                line=line, tangent=tangent, target_normal=target_normal, contact_force=contact_force,
                force=contact_force.sum(axis=2), reaction=-contact_force.sum(axis=1))
