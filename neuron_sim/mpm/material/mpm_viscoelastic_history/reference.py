"""Material-frame standard linear solid with a shared spatial MPM grid."""

from typing import NamedTuple

import numpy as np


class ViscoelasticResult(NamedTuple):
    strain: np.ndarray
    internal_strain: np.ndarray
    second_piola: np.ndarray
    kirchhoff: np.ndarray
    slot_force: np.ndarray
    grid_force: np.ndarray
    valid: np.ndarray


def run(deformation_gradient, internal_strain, reference_volume, material, lame_lambda, shear_modulus,
        branch_modulus, relaxation_time, dt, node_index, weight_gradient, particle_valid, neighbor_valid,
        nnode) -> ViscoelasticResult:
    """Advance one Maxwell branch in parallel with a Saint Venant–Kirchhoff spring.

    Hold E = (F.T F - I)/2 fixed over dt (seconds). For symmetric history H,
    dH/dt = (E-H)/T, S = lambda tr(E) I + 2 mu E + 2 g (E-H_new) in Pa.
    g=0 disables the branch, ignoring T and preserving H. The spatial force
    is -V0 (F S F.T) grad_x N, using reference volume (m³), not current volume.

    Particle axes are (env, particle); F and H append (3, 3). V0 broadcasts
    over particles, dt over environments. Integer material IDs index common
    1-D tables of lambda, mu, g and T (scalars broadcast across groups).
    Node IDs and neighbor masks append a slot axis; finite spatial gradients
    and slot forces append xyz too. All groups share (env, nnode, 3) forces.
    Real outputs use F's precision. Disabled, inverted, singular or invalid
    particles retain H and emit zeros elsewhere. No neighbors still advances H.
    """
    dtype = deformation_gradient.dtype
    volume = np.broadcast_to(np.asarray(reference_volume, dtype=dtype), material.shape)
    step = np.broadcast_to(np.asarray(dt, dtype=dtype), (len(material),))[:, None]
    tables = np.broadcast_arrays(*(np.atleast_1d(np.asarray(value, dtype=dtype))
                                   for value in (lame_lambda, shear_modulus, branch_modulus, relaxation_time)))
    grouped = (material >= 0) & (material < len(tables[0]))
    group = np.where(grouped, material, 0)
    lame, shear, branch, time = (table[group] for table in tables)
    old = np.asarray(internal_strain, dtype=dtype)
    valid = (particle_valid & grouped & np.isfinite(volume) & (volume > 0)
             & np.isfinite(step) & (step >= 0) & np.isfinite(lame) & (lame >= 0)
             & np.isfinite(shear) & (shear >= 0) & np.isfinite(branch) & (branch >= 0)
             & ((branch == 0) | (np.isfinite(time) & (time > 0) & np.isfinite(old).all(axis=(-2, -1)))))
    identity = np.eye(3, dtype=dtype)
    with np.errstate(over='ignore', invalid='ignore', under='ignore'):
        first, second, third = np.moveaxis(deformation_gradient, -2, 0)
        jacobian = (first * np.cross(second, third)).sum(axis=-1)
        valid &= np.isfinite(jacobian) & (jacobian > 0)
        gradient = deformation_gradient[valid]
        transpose = gradient.swapaxes(-1, -2)
        strain = np.zeros_like(deformation_gradient)
        strain[valid] = (transpose @ gradient - identity) * 0.5
        history = old.copy()
        viscous = valid & (branch > 0)
        relaxing = viscous & (step > 0)
        duration = np.broadcast_to(step, material.shape)[relaxing]
        exponent = (-duration / time[relaxing])[:, None, None]
        history[relaxing] = np.exp(exponent) * old[relaxing] - np.expm1(exponent) * strain[relaxing]

        stress = np.zeros_like(strain)
        trace = strain.trace(axis1=-2, axis2=-1)
        stress[valid] = ((lame[valid] * trace[valid])[:, None, None] * identity
                         + 2 * shear[valid, None, None] * strain[valid])
        stress[viscous] += 2 * branch[viscous, None, None] * (strain[viscous] - history[viscous])
        kirchhoff = np.zeros_like(strain)
        kirchhoff[valid] = gradient @ stress[valid] @ transpose
    valid &= np.isfinite(stress).all(axis=(-2, -1)) & np.isfinite(kirchhoff).all(axis=(-2, -1))
    history[~valid] = old[~valid]
    strain[~valid] = stress[~valid] = kirchhoff[~valid] = 0

    active = valid[..., None] & neighbor_valid & np.any(weight_gradient != 0, axis=-1)
    env, particle, slot = np.nonzero(active)
    node = node_index[env, particle, slot]
    if np.any(node < 0) or np.any(node >= nnode):
        raise IndexError('active node index outside grid')
    direction = np.asarray(weight_gradient[active], dtype=dtype)
    traction = (kirchhoff[env, particle] @ direction[..., None])[..., 0]
    force = np.zeros(weight_gradient.shape, dtype=dtype)
    force[env, particle, slot] = -volume[env, particle, None] * traction
    grid = np.zeros((len(material), nnode, 3), dtype=dtype)
    np.add.at(grid, (env, node), force[active])
    return ViscoelasticResult(strain, history, stress, kirchhoff, force, grid, valid)
