"""Compressible Saint Venant–Kirchhoff elasticity and spatial MPM scatter."""

import numpy as np


def mpm_stress_scatter(deformation_gradient, reference_volume, lame_lambda, shear_modulus,
                       node_index, weight_gradient, particle_valid, neighbor_valid, nnode):
    """Return first Piola P, Kirchhoff stress, slot forces, grid force and material validity.

    F[i,A] = dx_i/dX_A maps reference to current coordinates. Per reference
    volume, W = lambda/2 tr(E)^2 + mu E:E, E = (F.T F - I)/2. Thus
    P = dW/dF = F (lambda tr(E) I + 2 mu E), tau = P F.T (both in Pa).
    Each slot contributes -V0 tau grad_x N (N), using spatial gradients in
    1/m and reference volumes in m^3. No additional J or time step factor.

    F, P and tau have shape (env, particle, 3, 3). Volume and Lamé parameters
    broadcast to particle_valid.shape (env, particle). node_index and
    neighbor_valid append a slot axis; gradients and slot forces append a
    further component axis of size 3. Nodes are local to each environment
    in the fresh (env, nnode, 3) grid. Real outputs use F's float precision.

    Disabled particles and nonfinite or nonpositive det(F) give false validity,
    zero stresses and no forces. Material validity does not require neighbors.
    Disabled and zero-gradient slots need no usable index. Active material
    parameters, volumes and gradients are assumed finite and physical.
    """
    dtype = deformation_gradient.dtype
    enabled = deformation_gradient[particle_valid]
    with np.errstate(over='ignore', invalid='ignore', under='ignore'):
        area = np.cross(enabled[:, 1], enabled[:, 2])
        ratio = (enabled[:, 0] * area).sum(axis=-1)
    valid = np.zeros_like(particle_valid)
    valid[particle_valid] = np.isfinite(ratio) & (ratio > 0)

    def material(value):
        return np.broadcast_to(np.asarray(value, dtype=dtype), valid.shape)[valid, None, None]

    gradient = deformation_gradient[valid]
    transpose = gradient.swapaxes(-1, -2)
    identity = np.eye(3, dtype=dtype)
    strain = (transpose @ gradient - identity) * 0.5
    trace = strain.trace(axis1=-2, axis2=-1)[:, None, None]
    piola = np.zeros_like(deformation_gradient)
    tau = np.zeros_like(deformation_gradient)
    piola[valid] = gradient @ (material(lame_lambda) * trace * identity + 2 * material(shear_modulus) * strain)
    tau[valid] = piola[valid] @ transpose

    active = valid[..., None] & neighbor_valid & np.any(weight_gradient != 0, axis=-1)
    env, particle, slot = np.nonzero(active)
    node = node_index[env, particle, slot]
    if np.any(node < 0) or np.any(node >= nnode):
        raise IndexError('active node index outside grid')

    volume = np.broadcast_to(np.asarray(reference_volume, dtype=dtype), valid.shape)
    force = np.zeros(weight_gradient.shape, dtype=dtype)
    direction = np.asarray(weight_gradient[env, particle, slot], dtype=dtype)
    contribution = -volume[env, particle, None] * (tau[env, particle] @ direction[..., None])[..., 0]
    force[env, particle, slot] = contribution
    grid = np.zeros((len(valid), nnode, 3), dtype=dtype)
    np.add.at(grid, (env, node), contribution)
    return piola, tau, force, grid, valid
