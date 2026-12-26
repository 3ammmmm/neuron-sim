# Copyright 2021 DeepMind Technologies Limited
# Adapted from https://github.com/google-deepmind/mujoco; upstream terms apply to the original portions.
# Upstream files: src/engine/engine_solver.c (MuJoCo 4.1.0).
# Changes: C -> NumPy, explicit environment axis. resident column tiles.
"""Advance one CG trial point with the caller's selected per-environment step."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="cg_advance_trial",
    summary="Trial acceleration and constraint residual after the selected CG step, emitted into the caller's stream.",
    reference=(),
    kernel=("emit",),
    static=(),
    host=(),
    device_entry=None,
    status="chip",
    internal=True,
)


def _advance(cx, initial, direction, alpha):
    trial = cx.temp(*initial.shape)
    if initial.shape[0]:
        cx.issue('mul_rows', trial, direction, alpha)
        cx.issue('add', trial, initial, trial)
    return trial


def emit(cx, qacc, Jaref, search, Jv, alpha):
    """Borrow five resident columns; return owned (trial qacc, trial Jaref)."""
    if alpha.shape != (1, 1) or qacc.shape[1] != 1 or Jaref.shape[1] != 1:
        raise ValueError('expected column tiles and one step per environment')
    if qacc.shape != search.shape or Jaref.shape != Jv.shape:
        raise ValueError('direction must match its trial field')
    return _advance(cx, qacc, search, alpha), _advance(cx, Jaref, Jv, alpha)
