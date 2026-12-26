"""Carry the accepted Newton endpoint into the next round's row space."""

import numpy as np

from neuron_sim.solver.linesearch.trial_row_residual.reference import trial_row_residual


def newton_next_row_residual(Jaref, Jv, trial_alpha, source_index, efc_active):
    """Read one accepted column per environment from the evaluation history."""
    alpha = trial_alpha[np.arange(trial_alpha.shape[0]), source_index]
    return trial_row_residual(Jaref, Jv, alpha, efc_active)
