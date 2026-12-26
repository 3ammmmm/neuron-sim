"""Distance projection with a per-environment scan budget spent on the worst regions first, as the PBD advance."""

import numpy as np

from neuron_sim import ops
from neuron_sim.pbd.core import pbd_step_state as ports
from neuron_sim.pbd.wiring.common import nodes, on_device, stepped


def advance(state, rows, inputs, carried, device):
    """Run pbd_region_iterations on the plan's distance rows; returns the committed state, schedule and rounds.

    The plan's ``iterations`` is the scan cap; the carried ``region_budget`` (nenv,) the scans each
    environment may spend. ``inputs`` holds ``region_id`` (nenv, D), ``region_weight`` and
    ``min_rounds`` (nenv, R) and optionally ``tolerance``. Mode ``distance`` projects rigidly (zero
    compliance); mode ``compliant`` uses the plan's compliance and records the multipliers.
    """
    plan, data = state.plan, state.data
    dtype = data['position'].dtype
    compliance = data['distance_compliance'] if plan.mode == 'compliant' else np.zeros_like(data['distance_rest'])
    result = ops.run('pbd_region_iterations', device=device, **nodes(state, device),
                     rest_length=on_device(device, data['distance_rest']), compliance=on_device(device, compliance),
                     endpoints=plan.endpoints('distance'), constraint_valid=data['distance_valid'],
                     region_id=np.asarray(inputs['region_id'])[rows],
                     region_weight=on_device(device, np.asarray(inputs['region_weight'], dtype)[rows]),
                     min_rounds=np.asarray(inputs['min_rounds'])[rows],
                     budget=np.asarray(carried['region_budget'], np.int64), max_scans=plan.iterations,
                     tolerance=inputs.get('tolerance', 1e-4))
    fields = {'multiplier': result.multiplier} if plan.mode == 'compliant' else {}
    output = ports.commit(state, stepped(state, predicted_position=result.predicted_position,
                                         position=result.position, velocity=result.velocity, **fields))
    return output, {'region_schedule': result.schedule, 'region_rounds': result.rounds}
