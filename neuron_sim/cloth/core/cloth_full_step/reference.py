"""One cloth step from a static reference mesh and a single state snapshot."""

import numpy as np

from neuron_sim.cloth.loads.cloth_aero_load.reference import cloth_aero_load
from neuron_sim.cloth.core.cloth_hinge_bending.reference import cloth_hinge_bending
from neuron_sim.cloth.core.cloth_node_step.reference import ClothNodeStep, cloth_node_step
from neuron_sim.cloth.core.surface_green_strain import surface_green_strain
from neuron_sim.cloth.core.surface_triangle_deformation.reference import surface_triangle_deformation


def _membrane(reference, current, lame_lambda, lame_mu):
    deformation = surface_triangle_deformation(reference, current)
    edges = reference[:, 1:] - reference[:, :1]
    translated = np.all(current[:, :, 1:] - current[:, :, :1] == edges, axis=(-2, -1))
    strain = surface_green_strain(deformation.gradient, deformation.valid & ~translated)
    dtype = current.dtype
    lam, mu = (np.broadcast_to(np.asarray(value, dtype=dtype), deformation.valid.shape)
               for value in (lame_lambda, lame_mu))
    if np.any(mu < 0) or np.any(lam + mu < 0):
        raise ValueError('expected nonnegative shear and area moduli')
    isotropic = lam * np.trace(strain, axis1=-2, axis2=-1)
    stress = (2 * mu)[..., None, None] * strain + isotropic[..., None, None] * np.eye(2, dtype=dtype)
    first, second = np.moveaxis(deformation.gradient @ stress, -1, 0)

    edge, side = np.moveaxis(edges, 1, 0)
    length = np.hypot.reduce(edge, axis=-1)
    base = np.where(deformation.valid, length, 1)
    projection = np.sum((edge / base[..., None]) * side, axis=-1)
    height = 2 * deformation.reference_area / base
    force1 = (projection[..., None] * second - height[..., None] * first) * 0.5
    force2 = -0.5 * base[..., None] * second
    return np.stack((-(force1 + force2), force1, force2), axis=2)


def cloth_full_step(
    reference, faces, hinges, position, velocity, mass, fixed, dt, *,
    lame_lambda, lame_mu, bending_stiffness, wind, density, normal_coeff, tangent_coeff,
    rest_angle=0.0, target_position=None, target_velocity=0.0, damping=0.0,
) -> ClothNodeStep:
    """Advance (env, vertex, 3) states on a shared (vertex, 3) reference.

    Faces (face, 3) use St Venant-Kirchhoff energy per reference area
    mu * E:E + lambda * trace(E)^2 / 2, with thickness in the moduli.
    Moduli broadcast to (env, face). Hinges (a,b,c,d) join (a,b,c) and
    (b,a,d); stiffness and signed rest angle broadcast to (env, hinge).
    Wind follows cloth_aero_load. All loads use the input state, including
    fixed nodes. By default these retain position and commit zero velocity.
    Pass the returned position and velocity to the next call.
    """
    if reference.shape != position.shape[1:]:
        raise ValueError('expected one reference xyz per vertex')
    aero = cloth_aero_load(position, velocity, faces, wind, density, normal_coeff, tangent_coeff)
    bending = cloth_hinge_bending(position, hinges, rest_angle, bending_stiffness)
    membrane = _membrane(reference[faces], position[:, faces], lame_lambda, lame_mu)
    return cloth_node_step(
        faces, membrane, hinges, bending.force, aero.node_force, mass, position, velocity,
        fixed, position if target_position is None else target_position, dt, damping, target_velocity,
    )
