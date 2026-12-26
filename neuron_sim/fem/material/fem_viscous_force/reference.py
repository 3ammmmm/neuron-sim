"""Material viscosity and assembled damping forces for linear tetrahedra."""

from typing import NamedTuple

import numpy as np

from neuron_sim.fem.material.fem_element_force.reference import fem_element_force
from neuron_sim.fem.material.fem_first_piola import fem_first_piola
from neuron_sim.fem.core.fem_tet_deformation import run as tet_gradients


class FemViscousForce(NamedTuple):
    gradient: np.ndarray
    gradient_rate: np.ndarray
    strain_rate: np.ndarray
    second_piola: np.ndarray
    first_piola: np.ndarray
    element_force: np.ndarray
    nodal_force: np.ndarray


def fem_viscous_force(reference, tets, current, velocity, bulk, shear, valid=True) -> FemViscousForce:
    """Compute material damping from (node, 3) reference and (env, node, 3) states.

    Bulk and shear viscosities (tet,) share the coordinates' float32/64 dtype.
    For D = dE/dt = sym(F.T @ Fdot), second Piola stress is
    S = bulk tr(D) I + 2 shear dev(D); P = F @ S. Nonnegative coefficients
    give nonpositive force power; active coefficients are used as supplied.
    Tensors are (env, tet, 3, 3), local forces (env, tet, 4, 3) follow tets
    order, and summed forces match current. False slots of the boolean mask
    broadcast to (env, tet) return zeros. All reference tetrahedra must have
    finite nonzero volume; current collapse and inversion remain admissible.
    """
    if current.ndim != 3 or velocity.shape != current.shape:
        raise ValueError('expected matching current and velocity (env, node, 3)')
    if velocity.dtype != current.dtype:
        raise TypeError('velocity must match current dtype')
    for parameter in (bulk, shear):
        if parameter.shape != (len(tets),):
            raise ValueError('expected one viscosity per tetrahedron (tet,)')
        if parameter.dtype != current.dtype:
            raise TypeError('viscosities must match current dtype')
    valid = np.broadcast_to(valid, (len(current), len(tets)))
    if valid.dtype != np.bool_:
        raise TypeError('expected boolean validity')

    states = np.concatenate((current, velocity))
    if not valid.all():
        active = np.zeros(current.shape[:2], dtype=bool)
        env, elem = np.nonzero(valid)
        active[env[:, None], tets[elem]] = True
        states.reshape(2, *current.shape)[:, ~active] = 0
    gradients, _, _ = tet_gradients(reference, tets, states)
    gradient, gradient_rate = np.split(gradients, 2)
    gradient[~valid] = 0
    gradient_rate[~valid] = 0

    product = gradient.swapaxes(-1, -2) @ gradient_rate
    strain_rate = (product + product.swapaxes(-1, -2)) * 0.5
    trace = np.trace(strain_rate, axis1=-2, axis2=-1)
    spherical = trace[..., None, None] * np.eye(3, dtype=current.dtype)
    second = np.where(valid, bulk, 0)[..., None, None] * spherical
    second += 2 * np.where(valid, shear, 0)[..., None, None] * (strain_rate - spherical / 3)
    first = fem_first_piola(gradient, second, valid)
    local = fem_element_force(reference, tets, first, valid)
    nodal = np.zeros_like(current)
    np.add.at(nodal, (slice(None), tets), local)
    return FemViscousForce(gradient, gradient_rate, strain_rate, second, first, local, nodal)
