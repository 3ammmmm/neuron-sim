# Copyright 2021 DeepMind Technologies Limited
# Adapted from https://github.com/google-deepmind/mujoco; upstream terms apply to the original portions.
# Upstream files: src/engine/engine_solver.c (MuJoCo 4.1.0).
# Changes: batched Jv with padded rows.
"""Row-space input for the next CG line search."""

from neuron_sim.ops.operator import Operator
from neuron_sim.solver.cg.cg_restart_select import cg_restart_select
from neuron_sim.solver.linesearch.search_row_slope import search_row_slope

OPERATOR = Operator(
    name="cg_next_search_input",
    summary="Row-space slope of the selected direction for the next CG line search.",
    reference=("cg_next_search_input",),
    kernel=(),
    static=(),
    host=(),
    device_entry=None,
    status="reference",
    internal=True,
)


def cg_next_search_input(efc_J, efc_active, old_search, restart, Mgrad, ordinary_search):
    """Return padded Jv for the selected direction; old_search is already superseded."""
    search = cg_restart_select(restart, Mgrad, ordinary_search)
    return search_row_slope(efc_J, efc_active, search)
