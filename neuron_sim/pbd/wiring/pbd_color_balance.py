"""Work-balanced colored sub-batches of hard distance and area projections as the mixed-mode PBD advance."""

import numpy as np

from neuron_sim import ops
from neuron_sim.pbd.wiring.common import nodes
from neuron_sim.pbd.wiring.pbd_colored_step import committed, families


def advance(state, rows, inputs, carried, device):
    """Run pbd_color_balance on the bound step state; returns the committed state, solved flags and visits.

    ``inputs`` holds ``colors``, ``iterations``, ``workload`` (one per row, or per environment and
    row) and ``batch_count``.
    """
    workload = np.asarray(inputs['workload'])
    if workload.ndim == 2:
        workload = workload[rows]
    result = ops.run('pbd_color_balance', device=device, **nodes(state, device), **families(state, device),
                     colors=np.asarray(inputs['colors']), iterations=inputs['iterations'], workload=workload,
                     batch_count=inputs['batch_count'])
    return committed(state, result), {'color_solved': result.solved, 'color_executions': result.executions}
