"""Compressible Newtonian fluid on a spatial MPM grid."""

import numpy as np


def mpm_fluid_stress(mass, reference_volume, volume_ratio, grid_velocity, node_index,
                     weight_gradient, dt, bulk_modulus, viscosity, particle_valid, neighbor_valid):
    """Return L, updated J, current volume, pressure, Cauchy stress, grid force and abnormal bit.

    Particle scalars have shape (env, particle); V0 (m³), K (Pa) and dynamic
    viscosity mu (Pa s) may broadcast to that shape. dt (s) is scalar or per
    environment. Node indices and neighbor masks add a slot axis, spatial
    gradients (1/m) a further xyz axis. Grid velocity (m/s) and force (N)
    are (env, node, 3); both particle tensors append (3, 3). Real arrays
    share the grid precision. Only participating indices must be in range.

    Forward Euler on dJ/dt = J tr(L), L_ij = sum v_i grad_j N. Linear
    volumetric law p = K (1 - J_new), sigma = -p I + mu (L + L.T).
    Mass selects occupied slots; V0 and J already specify their volume.
    Disabled or zero-mass slots are empty. Invalid material, nonfinite flow
    or failed volume/stress update flags an occupied particle. Empty and
    failed slots retain J and emit zero physical outputs. No neighbors
    means L=0, not a reset of the existing pressure.
    """
    dtype = grid_velocity.dtype

    def field(value):
        return np.broadcast_to(np.asarray(value, dtype=dtype), mass.shape)

    initial = field(reference_volume)
    bulk = field(bulk_modulus)
    dynamic = field(viscosity)
    step = np.broadcast_to(np.asarray(dt, dtype=dtype), (len(mass),))[:, None]
    occupied = particle_valid & (mass != 0)
    valid = (occupied & np.isfinite(mass) & (mass > 0)
             & np.isfinite(initial) & (initial > 0) & np.isfinite(volume_ratio) & (volume_ratio > 0)
             & np.isfinite(bulk) & (bulk >= 0) & np.isfinite(dynamic) & (dynamic >= 0)
             & np.isfinite(step) & (step >= 0))
    active = valid[..., None] & neighbor_valid & np.any(weight_gradient != 0, axis=-1)
    env, particle, slot = np.nonzero(active)
    node = node_index[env, particle, slot]
    if np.any(node < 0) or np.any(node >= grid_velocity.shape[1]):
        raise IndexError('active node index outside grid')

    gradient = weight_gradient[env, particle, slot]
    flow = np.zeros((*mass.shape, 3, 3), dtype=dtype)
    with np.errstate(over='ignore', invalid='ignore'):
        np.add.at(flow, (env, particle), grid_velocity[env, node, :, None] * gradient[:, None, :])
        trial = volume_ratio * (1 + step * flow.trace(axis1=-2, axis2=-1))
        volume = initial * trial
        pressure = bulk * (1 - trial)
        stress = dynamic[..., None, None] * (flow + flow.swapaxes(-1, -2))
        stress -= pressure[..., None, None] * np.eye(3, dtype=dtype)
    valid &= (np.isfinite(trial) & (trial > 0) & np.isfinite(volume) & (volume > 0)
              & np.isfinite(stress).all(axis=(-2, -1)))
    flow[~valid] = 0
    volume[~valid] = 0
    pressure[~valid] = 0
    stress[~valid] = 0

    keep = valid[env, particle]
    env, particle, node = env[keep], particle[keep], node[keep]
    traction = (stress[env, particle] @ gradient[keep, :, None])[..., 0]
    force = np.zeros_like(grid_velocity)
    np.add.at(force, (env, node), -volume[env, particle, None] * traction)
    return flow, np.where(valid, trial, volume_ratio), volume, pressure, stress, force, occupied & ~valid
