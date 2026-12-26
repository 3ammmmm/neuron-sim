"""Matrix-free directional derivative of tetrahedral StVK internal forces."""

from typing import NamedTuple

import numpy as np

from neuron_sim.fem.material.fem_element_force.reference import fem_element_force
from neuron_sim.fem.core.fem_green_strain.reference import fem_green_strain
from neuron_sim.fem.material.fem_stvk_stress.reference import fem_stvk_stress
from neuron_sim.fem.core.fem_tet_deformation import run as tet_gradients


class FemTangentAction(NamedTuple):
    delta_gradient: np.ndarray
    delta_strain: np.ndarray
    delta_second_piola: np.ndarray
    delta_first_piola: np.ndarray
    element_force: np.ndarray
    nodal_force: np.ndarray
    action: np.ndarray


def fem_tangent_action(
    reference, tets, position, direction, lame_lambda, lame_mu, valid=True, fixed=False,
) -> FemTangentAction:
    """Differentiate at position along the free part of direction (env, node, 3).

    Lamé parameters are (tet,). Boolean valid broadcasts to (env, tet);
    inactive slots give zero but all reference tets must be nonsingular.
    Fixed broadcasts to (env, node), or is a 3-D per-component mask.
    All outputs are increments: tensors (env, tet, 3, 3), local forces
    (env, tet, 4, 3), assembled forces including supports, and the same
    forces projected onto free components. The sign is df_int, not -df_int.
    """
    if position.ndim != 3 or position.shape[-1] != 3 or direction.shape != position.shape:
        raise ValueError('expected matching position and direction (env, node, 3)')
    if direction.dtype != position.dtype:
        raise TypeError('direction must match position dtype')
    valid = np.broadcast_to(valid, (len(position), len(tets)))
    fixed = np.asarray(fixed)
    if valid.dtype != np.bool_ or fixed.dtype != np.bool_:
        raise TypeError('expected boolean valid and fixed masks')
    if fixed.ndim < 3:
        fixed = fixed[..., None]
    fixed = np.broadcast_to(fixed, position.shape)

    states = np.concatenate((position, np.where(fixed, 0, direction)))
    if not valid.all():
        active = np.zeros(position.shape[:2], dtype=bool)
        env, elem = np.nonzero(valid)
        active[env[:, None], tets[elem]] = True
        states.reshape(2, *position.shape)[:, ~active] = 0
    gradients, _, _ = tet_gradients(reference, tets, states)
    gradient, delta_gradient = np.split(gradients, 2)
    gradient[~valid] = 0
    delta_gradient[~valid] = 0

    strain = fem_green_strain(gradient, valid)
    second = fem_stvk_stress(strain, lame_lambda, lame_mu, valid)
    product = gradient.swapaxes(-1, -2) @ delta_gradient
    delta_strain = (product + product.swapaxes(-1, -2)) * 0.5
    delta_second = fem_stvk_stress(delta_strain, lame_lambda, lame_mu, valid)
    delta_first = delta_gradient @ second + gradient @ delta_second
    local = fem_element_force(reference, tets, delta_first, valid)
    nodal = np.zeros_like(position)
    np.add.at(nodal, (slice(None), tets), local)
    return FemTangentAction(
        delta_gradient, delta_strain, delta_second, delta_first, local, nodal, np.where(fixed, 0, nodal),
    )
