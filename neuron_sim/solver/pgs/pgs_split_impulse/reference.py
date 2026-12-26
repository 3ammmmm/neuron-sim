"""Fixed-budget penetration correction independent of physical motion."""

import numpy as np

from neuron_sim.primitives.vector_math import reference as _math


def pgs_split_impulse(efc_J, response, penetration, slop, efc_active, qpos, qvel,
                      dt, beta, max_speed, iterations):
    """Return (bias, impulse, pseudo_velocity, corrected_qpos, unchanged_qvel).

    J and response (M^-1 J.T stored by row) have shape (env, row, body, 6).
    Positive J v opens the gap. Each body uses free-joint coordinates: qvel
    is (env, body, 6) with world translation then local rotation, qpos is
    (env, body, 7) with xyz then unit wxyz. Fixed bodies have zero response.

    Signed penetration (positive inside) and boolean efc_active are (env, row).
    Slop broadcasts to that shape. Positive dt, nonnegative fraction beta and
    speed cap max_speed are scalars. Floating arrays share one precision.
    Bias is the target separation speed even at zero iterations; disabled,
    within-slop and immovable rows have zero bias and impulse. Only the
    correction is integrated here, not the physical step.
    """
    if iterations < 0 or dt <= 0 or beta < 0 or max_speed < 0:
        raise ValueError('expected positive dt and nonnegative iterations, beta and max_speed')

    depth = np.where(efc_active, penetration - slop, 0)
    mask = (depth > 0)[..., None, None]
    normal = np.where(mask, efc_J, 0)
    response = np.where(mask, response, 0)
    diagonal = np.einsum('erbi,erbi->er', normal, response)
    live = diagonal > 0
    bias = np.where(live, np.minimum(beta * depth / dt, max_speed), 0)
    diagonal = np.where(live, diagonal, 1)
    impulse = np.zeros_like(penetration)
    pseudo = np.zeros_like(qvel)
    for _ in range(iterations):
        for row in range(impulse.shape[1]):
            speed = np.einsum('ebi,ebi->e', normal[:, row], pseudo)
            old = impulse[:, row]
            candidate = old + (bias[:, row] - speed) / diagonal[:, row]
            new = np.where(live[:, row], np.maximum(candidate, 0), 0)
            pseudo += (new - old)[:, None, None] * response[:, row]
            impulse[:, row] = new

    corrected = qpos.copy()
    corrected[..., :3] += dt * pseudo[..., :3]
    angular = pseudo[..., 3:]
    rotated = _math.quat_integrate(qpos[..., 3:], angular, dt)
    corrected[..., 3:] = np.where(np.any(angular != 0, axis=-1, keepdims=True), rotated, qpos[..., 3:])
    return bias, impulse, pseudo, corrected, qvel.copy()
