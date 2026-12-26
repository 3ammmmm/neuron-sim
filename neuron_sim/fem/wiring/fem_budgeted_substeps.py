"""Binds the advance's entry state and remaining_dt to fem_budgeted_substeps as the advance option.

Each step requests the unfinished time of the previous one plus dt[:, 0]; what the substep budget
leaves is kept in remaining_dt.
"""

from neuron_sim import ops
from neuron_sim.fem.wiring._advance import device, refuse_loads, step

CONSTANTS = ('max_substeps', 'safety')
EXTERNAL_LOAD = False


def run(inputs, max_substeps, safety):
    refuse_loads('fem_budgeted_substeps', inputs)
    result = ops.run(
        'fem_budgeted_substeps', inputs['reference'], inputs['tets'], inputs['position'], inputs['velocity'],
        inputs['lame_lambda'], inputs['lame_mu'], inputs['bulk'], inputs['shear'], inputs['density'],
        inputs['acceleration'], inputs['valid'], inputs['fixed'], inputs['remaining_dt'] + step(inputs), max_substeps,
        safety, device=device(inputs))
    return dict(position=result.position, velocity=result.velocity, remaining_dt=result.remaining_dt)
