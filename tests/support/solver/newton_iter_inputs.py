"""Inputs of the solve_newton_iter kernel packed from Data and a solver context."""

import numpy as np

from neuron_sim.types import make_data_class


def pack(data, ctx):
    from neuron_sim.solver.newton import solve_newton_iter as kernel

    values = {key: getattr(data, key) for key in kernel._FIXED}
    values.update(vars(ctx), done=np.zeros(data.nenv, bool), flags=data.flags.copy())
    return make_data_class(values)(nenv=data.nenv, dtype=np.float32, **values)
