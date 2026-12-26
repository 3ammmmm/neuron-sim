"""Single Maxwell branch in parallel with an equilibrium StVK solid."""

from typing import NamedTuple

import numpy as np

from neuron_sim.fem.material.fem_element_force.reference import fem_element_force
from neuron_sim.fem.material.fem_first_piola import fem_first_piola
from neuron_sim.fem.core.fem_green_strain.reference import fem_green_strain
from neuron_sim.fem.material.fem_stvk_stress.reference import fem_stvk_stress
from neuron_sim.fem.core.fem_tet_deformation import run as tet_gradients


class FemViscoelastic(NamedTuple):
    volume: np.ndarray
    active: np.ndarray
    strain: np.ndarray
    history: np.ndarray
    equilibrium: np.ndarray
    transient: np.ndarray
    second_piola: np.ndarray
    first_piola: np.ndarray
    element_force: np.ndarray
    nodal_force: np.ndarray


def fem_viscoelastic(
    reference, tets, current, history, lame_lambda, lame_mu, branch_lambda, branch_mu, tau, dt,
    valid=True, reset=False,
) -> FemViscoelastic:
    """Advance symmetric material history (env, tet, 3, 3) without mutating inputs.

    Start from zeros and pass back result.history. Hold Green strain E fixed
    over dt >= 0: H' = a H + (1-a) E, a = exp(-dt/tau). Second Piola terms
    are C_eq(E) and C_branch(E-H'), with C(X) = lambda tr(X) I + 2 mu X.
    Both nonnegative Lamé pairs and positive relaxation times are (tet,)
    arrays sharing the float32/64 coordinate dtype. dt and tau use the same unit.

    Boolean reset (env,) clears history before loading. False valid (env, tet),
    nonfinite current nodes or det(F) <= 0 freeze that post-reset history and
    yield zero strain, stresses and forces. Masks allow broadcasting. All
    reference volumes |det(Dm)|/6 must be finite and positive. Local forces
    (env, tet, 4, 3) sum into current node order (env, node, 3).
    """
    finite = np.isfinite(current)
    gradient, volume, determinant = tet_gradients(reference, tets, np.where(finite, current, 0))
    if history.shape != gradient.shape:
        raise ValueError('expected history (env, tet, 3, 3)')
    parameters = (lame_lambda, lame_mu, branch_lambda, branch_mu, tau)
    if any(field.shape != volume.shape for field in parameters):
        raise ValueError('expected one material value per tetrahedron')
    if any(field.dtype != current.dtype for field in (*parameters, history)):
        raise TypeError('material and history must match coordinate dtype')
    if any(not np.all(np.isfinite(field) & (field >= 0)) for field in parameters) or np.any(tau == 0):
        raise ValueError('expected finite nonnegative moduli and finite positive tau')
    dt = np.asarray(dt, dtype=current.dtype)
    if dt.ndim or not np.isfinite(dt) or dt < 0:
        raise ValueError('expected finite nonnegative scalar dt')
    valid = np.broadcast_to(valid, determinant.shape)
    reset = np.broadcast_to(reset, (len(current),))
    if valid.dtype != np.bool_ or reset.dtype != np.bool_:
        raise TypeError('expected boolean valid and reset masks')

    active = valid & finite.all(axis=-1)[:, tets].all(axis=-1) & np.isfinite(determinant) & (determinant > 0)
    strain = fem_green_strain(gradient, active)
    previous = np.where(reset[:, None, None, None], 0, history)
    mask = active[..., None, None]
    old = np.where(mask, previous, 0)
    if not np.isfinite(old).all():
        raise ValueError('nonfinite active history')
    with np.errstate(over='ignore', under='ignore'):
        exponent = -dt / tau[:, None, None]
        decay = np.exp(exponent)
        gain = -np.expm1(exponent)
    updated = decay * old + gain * strain
    residual = decay * (strain - old)
    updated = np.where(mask, updated, previous)
    equilibrium = fem_stvk_stress(strain, lame_lambda, lame_mu, active)
    transient = fem_stvk_stress(residual, branch_lambda, branch_mu, active)
    second = equilibrium + transient
    first = fem_first_piola(gradient, second, active)
    local = fem_element_force(reference, tets, first, active)
    nodal = np.zeros_like(current)
    np.add.at(nodal, (slice(None), tets), local)
    return FemViscoelastic(volume, active, strain, updated, equilibrium, transient, second, first, local, nodal)
