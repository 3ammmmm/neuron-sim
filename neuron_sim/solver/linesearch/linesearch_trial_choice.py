# Copyright 2021 DeepMind Technologies Limited
# Adapted from https://github.com/google-deepmind/mujoco; upstream terms apply to the original portions.
# Upstream files: src/engine/engine_solver.c (MuJoCo 4.1.0).
# Changes: C -> NumPy, explicit environment axis.
"""Trial selection for already active, ordered brackets in PrimalSearch."""

import numpy as np

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="linesearch_trial_choice",
    summary="Choice of the next trial step inside an ordered line-search bracket.",
    reference=("TIER_NEWTON", "TIER_SECANT", "TIER_MIDPOINT", "NEWTON_LEFT", "NEWTON_RIGHT", "SECANT", "MIDPOINT",
               "trial_choice"),
    kernel=(),
    static=(),
    host=(),
    device_entry=None,
    status="chip",
    internal=True,
)

TIER_NEWTON, TIER_SECANT, TIER_MIDPOINT = range(3)
NEWTON_LEFT, NEWTON_RIGHT, SECANT, MIDPOINT = range(4)


def trial_choice(lo, hi, alpha_l, alpha_r, secant, mid, deriv_l, deriv_r, tried_l, tried_r, tier, denom):
    """Return (source, alpha) per environment. denom is the weighted secant slope difference.

    All candidates are supplied, including the safeguarded secant before its interior check.
    tried_l and tried_r are boolean arrays; tier is the current C search tier, not the source.
    """
    # primalSearchBracket (engine_solver.c:3741): strict interior, untried, shallower slope first.
    newton = tier == TIER_NEWTON
    valid_l = newton & ~tried_l & (lo < alpha_l) & (alpha_l < hi)
    valid_r = newton & ~tried_r & (lo < alpha_r) & (alpha_r < hi)
    left = valid_l & (~valid_r | (-deriv_l <= deriv_r))
    right = valid_r & ~left

    # primalSearchBracket (:3772) falls through to primalSecantAlpha (:3649), else midpoint.
    try_secant = (tier == TIER_SECANT) | (newton & ~(valid_l | valid_r))
    use_secant = try_secant & (denom > 1e-15) & (lo < secant) & (secant < hi)
    source = np.where(left, NEWTON_LEFT, np.where(right, NEWTON_RIGHT, np.where(use_secant, SECANT, MIDPOINT)))
    alpha = np.where(left, alpha_l, np.where(right, alpha_r, np.where(use_secant, secant, mid)))
    return source, alpha
