"""Binds the advance's entry state, lumped nodal mass and load to fem_linear_implicit as the advance option.

Fixed nodes are stationary supports (prescribed velocity zero).
"""

from neuron_sim import ops
from neuron_sim.fem.wiring._advance import axes, step

CONSTANTS = ('iterations',)


def run(inputs, iterations):
    result = ops.reference('fem_linear_implicit')(
        inputs['reference'], inputs['tets'], inputs['position'], inputs['velocity'], inputs['nodal_load'],
        inputs['lame_lambda'], inputs['lame_mu'], inputs['nodal_mass'], step(inputs), iterations,
        inputs['valid'], axes(inputs['fixed']))
    return dict(position=result.position, velocity=result.velocity)
