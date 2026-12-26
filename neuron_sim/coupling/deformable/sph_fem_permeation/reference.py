"""Conservative mass and momentum exchange on a moving porous surface."""

import numpy as np

from neuron_sim.coupling.deformable.sph_fem_permeation.static import BINDING as BINDING


def _ratio(numerator, denominator):
    return np.divide(numerator, denominator, out=np.zeros_like(numerator), where=denominator > 0)


def sph_fem_permeation(pos, vel, mass, valid, pressure, position, velocity, fixed,
                       face_valid, solid_pressure, inventory, permeability, smoothing_length, dt, *, faces):
    """Exchange from one snapshot, without integrating the FEM solver.

    Particle (E,N,3) and node (E,V,3) states share precision. Shared (F,3)
    surface triangles wind from fluid to solid. Particle, node and face
    scalars broadcast to (E,N), (E,V), (E,F); h and dt are scalar or (E,).
    A valid zero-mass particle is a receiving site, not a donor.

    At each centroid normalized Poly6 weights sample pressure and split
    A * permeability * (p_fluid - p_solid) * dt in kg. Permeability is mass
    conductance per area. Positive (E,F,N) transfer enters the face store;
    flux is signed kg/s. Neither side can spend mass received in the same step.

    Material crosses at the particle velocity on the fluid side and wall
    velocity on the stored side. The skeleton takes the difference as load,
    including on reverse flow (ejection recoil). Fixed supports cancel their
    share of node_force. Positions and velocities remain prescribed.
    """
    dtype = pos.dtype
    if pos.ndim != 3 or pos.shape[-1] != 3 or dtype not in (np.float32, np.float64):
        raise ValueError('expected float32 or float64 pos (env, particle, 3)')
    if (position.ndim != 3 or position.shape[-1] != 3 or len(position) != len(pos)
            or vel.shape != pos.shape or velocity.shape != position.shape
            or any(field.dtype != dtype for field in (vel, position, velocity))):
        raise ValueError('incompatible particle or node states')
    faces = np.asarray(faces)
    if faces.ndim != 2 or faces.shape[1] != 3 or faces.dtype.kind not in 'iu':
        raise ValueError('expected integer faces (face, 3)')
    if np.any(faces < 0) or np.any(faces >= position.shape[1]):
        raise IndexError('face node out of bounds')

    def field(value, shape, kind=dtype):
        return np.broadcast_to(np.asarray(value, dtype=kind), shape)

    particles = pos.shape[:2]
    surface = (len(pos), len(faces))
    valid = field(valid, particles, bool)
    fixed = field(fixed, position.shape[:2], bool)
    face_valid = field(face_valid, surface, bool)
    radius = field(smoothing_length, (len(pos),))[:, None, None]
    step = field(dt, (len(pos),))[:, None]
    if not np.all(np.isfinite(radius) & (radius > 0)) or not np.all(np.isfinite(step) & (step >= 0)):
        raise ValueError('expected finite positive smoothing_length and nonnegative dt')

    corners = np.where(face_valid[..., None, None], position[:, faces], 0)
    first, second, third = np.moveaxis(corners, 2, 0)
    cross = np.cross(second - first, third - first)
    length = np.hypot.reduce(cross, axis=-1)
    active = face_valid & np.isfinite(length) & (length > 0)
    area = np.where(active, length / 2, 0)
    normal = _ratio(cross, 2 * area[..., None])
    center = np.where(active[..., None], corners.mean(axis=2), 0)
    wall = np.where(active[..., None, None], velocity[:, faces], 0).mean(axis=2)

    mass = field(mass, particles)
    inventory = field(inventory, surface)
    gain = np.where(active, field(permeability, surface), 0)
    for values in (mass[valid], inventory[active], gain):
        if not np.all(np.isfinite(values) & (values >= 0)):
            raise ValueError('expected finite nonnegative mass, inventory and permeability')
    offset = np.where(valid[..., None], pos, 0)[:, None] - center[:, :, None]
    kernel = np.maximum(1 - np.sum(offset * offset, axis=-1) / radius**2, 0) ** 3
    kernel = np.where(active[..., None] & valid[:, None], kernel, 0)
    total = kernel.sum(axis=2, keepdims=True)
    weights = _ratio(kernel, total)
    fluid = np.sum(weights * np.where(valid, field(pressure, particles), 0)[:, None], axis=2)
    jump = np.where(total[..., 0] > 0, fluid - field(solid_pressure, surface), 0)
    request = area * gain * jump * step

    outgoing = weights * np.maximum(request, 0)[..., None]
    demand = outgoing.sum(axis=1)
    spent = np.minimum(demand, np.where(valid, mass, 0))
    returned = np.minimum(np.maximum(-request, 0), np.where(active, inventory, 0))
    incoming = weights * returned[..., None]
    transfer = outgoing * _ratio(spent, demand)[:, None] - incoming
    actual = transfer.sum(axis=2)
    next_mass = np.where(demand > 0, mass - spent, mass).copy()
    received = incoming.sum(axis=1)
    next_mass[received > 0] += received[received > 0]
    store = inventory.copy()
    store[request > 0] += actual[request > 0]
    store[request < 0] -= returned[request < 0]

    speed = np.where(valid[..., None], vel, 0)
    particle_impulse = -transfer.sum(axis=1)[..., None] * speed
    inventory_impulse = actual[..., None] * wall
    relative = speed[:, None] - wall[:, :, None]
    impulse = np.sum(transfer[..., None] * relative, axis=2)
    face_force = _ratio(impulse, step[..., None])
    node_force = np.zeros_like(position)
    np.add.at(node_force, (slice(None), faces), face_force[:, :, None] / 3)
    reaction = np.where(fixed[..., None], -node_force, 0)
    return dict(active=active, area=area, normal=normal, wall_velocity=wall, fluid_pressure=fluid,
                requested_mass=request, transfer=transfer, actual_mass=actual, flux=_ratio(actual, step),
                mass=next_mass, inventory=store, particle_impulse=particle_impulse,
                inventory_impulse=inventory_impulse, face_force=face_force, node_force=node_force, reaction=reaction)
