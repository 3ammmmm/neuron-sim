"""Active strain and tension-only reinforcement in linear tetrahedra."""

from typing import NamedTuple

import numpy as np

from neuron_sim.fem.material.fem_element_force.reference import fem_element_force
from neuron_sim.fem.core.fem_tet_deformation import run as tet_gradients


class FemActiveFiber(NamedTuple):
    active: np.ndarray
    activation: np.ndarray
    active_map: np.ndarray
    elastic_gradient: np.ndarray
    elastic_stretch: np.ndarray
    tension: np.ndarray
    energy: np.ndarray
    active_work: np.ndarray
    first_piola: np.ndarray
    element_force: np.ndarray
    nodal_force: np.ndarray
    reaction: np.ndarray


def fem_active_fiber(
    reference, tets, current, direction, stiffness, contraction, tau, ctrl, activation, dt,
    fixed=False, enabled=True, reset=False,
) -> FemActiveFiber:
    """Advance (env, tet) activation at constant clipped control over scalar dt.

    Material direction (tet, 3) normalizes to n. Stiffness, maximum fractional
    contraction and time constant are (tet,). With r = 1 - contraction * a,
    Fa = I + (r-1) nn^T, Fe = F inv(Fa). Energy per tet is
    V0 k max(|Fe n|-1, 0)^2 / 2. Tension is its derivative per reference
    volume w.r.t. |F n|. Active work is the signed energy change at fixed F
    from post-reset to updated activation, not work due to nodal motion.

    Reset (env,) or (env, tet) clears history before advancing. Disabled,
    invalid direction, bad control/history or nonpositive/nonfinite geometry
    freeze bounded history (nonfinite history clears), return identity Fa
    and zero response. Zero control instead relaxes toward the passive fiber.
    Enabled broadcasts to (env, tet); fixed to (env, node). Support reactions
    oppose assembled internal loads only on fixed nodes. Inputs are not mutated.
    """
    finite = np.isfinite(current)
    gradient, volume, determinant = tet_gradients(reference, tets, np.where(finite, current, 0))
    if direction.shape != (len(tets), 3) or any(p.shape != volume.shape for p in (stiffness, contraction, tau)):
        raise ValueError('expected direction (tet, 3) and scalar parameters (tet,)')
    if ctrl.shape != determinant.shape or activation.shape != determinant.shape:
        raise ValueError('expected ctrl and activation (env, tet)')
    if any(p.dtype != current.dtype for p in (direction, stiffness, contraction, tau, ctrl, activation)):
        raise TypeError('material, control and history must match coordinate dtype')
    if not np.all(np.isfinite(stiffness) & (stiffness >= 0) & (contraction >= 0) & (contraction < 1)):
        raise ValueError('expected finite nonnegative stiffness and contraction in [0, 1)')
    dt = np.asarray(dt, dtype=current.dtype)
    if dt.ndim or not np.isfinite(dt) or dt < 0 or not np.all(np.isfinite(tau) & (tau > 0)):
        raise ValueError('expected finite nonnegative scalar dt and positive finite tau')
    reset = np.asarray(reset)
    reset = np.broadcast_to(reset[:, None] if reset.ndim == 1 else reset, determinant.shape)
    enabled = np.broadcast_to(enabled, determinant.shape)
    fixed = np.broadcast_to(fixed, current.shape[:2])
    if any(mask.dtype != np.bool_ for mask in (enabled, fixed, reset)):
        raise TypeError('expected boolean masks')

    safe = np.where(np.isfinite(direction).all(axis=1, keepdims=True), direction, 0)
    scale = np.max(np.abs(safe), axis=1, keepdims=True)
    axis = safe / np.where(scale > 0, scale, 1)
    axis /= np.where(scale > 0, np.linalg.norm(axis, axis=1, keepdims=True), 1)
    history = np.where(reset, 0, activation)
    active = enabled & (scale[:, 0] > 0) & np.isfinite(ctrl) & np.isfinite(history)
    active &= finite.all(axis=-1)[:, tets].all(axis=-1) & np.isfinite(determinant) & (determinant > 0)
    old = np.clip(np.where(np.isfinite(history), history, 0), 0, 1)
    target = np.clip(np.where(active, ctrl, old), 0, 1)
    with np.errstate(over='ignore', under='ignore'):
        gain = -np.expm1(-dt / tau)
    updated = np.clip(old + gain * (target - old), 0, 1)

    shortening = np.where(active, contraction * updated, 0)
    rest = 1 - shortening
    projector = axis[:, :, None] * axis[:, None, :]
    identity = np.eye(3, dtype=current.dtype)
    active_map = identity - shortening[..., None, None] * projector
    inverse = identity + (shortening / rest)[..., None, None] * projector
    gradient = np.where(active[..., None, None], gradient, 0)
    elastic = gradient @ inverse
    fiber = (gradient @ axis[..., None])[..., 0]
    length = np.linalg.norm(fiber, axis=-1)
    stretch = length / rest
    extension = np.maximum(stretch - 1, 0)
    tension = stiffness * extension / rest
    energy = 0.5 * volume * stiffness * extension**2
    previous = np.maximum(length / (1 - contraction * old) - 1, 0)
    work = energy - 0.5 * volume * stiffness * previous**2
    traction = fiber * np.divide(tension, length, out=np.zeros_like(length), where=length > 0)[..., None]
    first = traction[..., None] * axis[:, None, :]
    local = fem_element_force(reference, tets, first, active)
    nodal = np.zeros_like(current)
    np.add.at(nodal, (slice(None), tets), local)
    reaction = np.where(fixed[..., None], -nodal, 0)
    return FemActiveFiber(active, updated, active_map, elastic, stretch, tension, energy, work, first,
                          local, nodal, reaction)
