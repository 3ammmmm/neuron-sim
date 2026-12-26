# Copyright 2021 DeepMind Technologies Limited
# Adapted from https://github.com/google-deepmind/mujoco; upstream terms apply to the original portions.
# Upstream files: src/engine/engine_solver.c (MuJoCo 4.1.0).
# Changes: fixed equality-only Newton direction; batched Jv with padded rows.
"""Prepare row-space rates for a single Newton search without taking a step."""

from neuron_sim.ops.operator import Operator
from neuron_sim.solver.newton_directions.newton_direction.reference import newton_direction
from neuron_sim.solver.newton.newton_equality_curvature.reference import equality_curvature
from neuron_sim.solver.linesearch.search_row_slope import search_row_slope

OPERATOR = Operator(
    name="newton_search_row_rate",
    summary="Row-space rates of a single equality-only Newton search direction.",
    reference=("newton_search_row_rate",),
    kernel=(),
    static=(),
    host=(),
    device_entry=None,
    status="reference",
    internal=True,
)


def newton_search_row_rate(mass, eq_J, eq_D, eq_active, grad, efc_J, efc_active):
    """Use equality-only curvature; project onto all active search rows per environment."""
    curvature = equality_curvature(mass, eq_J, eq_D, eq_active)
    direction = newton_direction(curvature, grad)
    return search_row_slope(efc_J, efc_active, direction)
