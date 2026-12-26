# Copyright 2021 DeepMind Technologies Limited
# Adapted from https://github.com/google-deepmind/mujoco; upstream terms apply to the original portions.
# Upstream files: src/engine/engine_solver.c (MuJoCo 4.1.0).
# Changes: batched single-cone derivatives.
"""Fixed-step directional derivatives of one elliptic contact's cost."""

import numpy as np

from neuron_sim.ops.operator import Operator
from neuron_sim.solver.core.solver_common.static import cone_rows
from neuron_sim.solver.linesearch.search_row_slope import search_row_slope

OPERATOR = Operator(
    name="ls_elliptic_derivatives",
    summary="Slope and curvature of one elliptic contact's cost along a fixed trial step.",
    reference=("elliptic_derivatives",),
    kernel=(),
    static=(),
    host=(),
    device_entry=None,
    status="reference",
    internal=True,
)


def elliptic_derivatives(model, data, start, direction, step, cone_index=0):
    """Return per-environment (slope, curvature), excluding mass and other rows.

    cone_index selects an entry in cone_rows(model). Residual is J qacc - aref;
    the force on each row is minus the cost gradient in that residual.
    """
    cones = cone_rows(model)
    rows = cones.rows[cone_index, cones.valid[cone_index]]
    jacobian = data.efc_J[:, rows]
    active = data.efc_active[:, rows]
    rate = search_row_slope(jacobian, active, direction)
    residual = (np.einsum('erv,ev->er', jacobian, start) - data.efc_aref[:, rows]
                + np.asarray(step, dtype=start.dtype)[..., None] * rate)
    friction = data.contact_friction[:, cones.slots[cone_index], :rows.size - 1]
    mu = friction[:, 0] / np.sqrt(np.asarray(model.opt.impratio, dtype=start.dtype))
    normal = mu * residual[:, 0]
    tangent = friction * residual[:, 1:]
    speed = friction * rate[:, 1:]
    length = np.linalg.norm(tangent, axis=1)
    bottom = (normal < 0) & (mu * normal + length <= 0)
    middle = active[:, 0] & (normal < mu * length) & ~bottom
    safe_length = np.where(middle, length, 1)
    unit = tangent / safe_length[:, None]
    left, right = np.triu_indices(speed.shape[1], k=1)
    wedge = unit[:, left] * speed[:, right] - unit[:, right] * speed[:, left]
    gap = normal - mu * length
    gap_rate = mu * (rate[:, 0] - (unit * speed).sum(axis=1))
    weight = data.efc_D[:, rows]
    dm = weight[:, 0] / np.where(middle, mu**2 * (1 + mu**2), 1)
    slope = dm * gap * gap_rate
    curvature = dm * (gap_rate**2 - mu * gap / safe_length * (wedge**2).sum(axis=1))
    quadratic = np.where((active[:, 0] & bottom)[:, None], weight * rate, 0)
    return (np.where(middle, slope, 0) + (quadratic * residual).sum(axis=1),
            np.where(middle, curvature, 0) + (quadratic * rate).sum(axis=1))
