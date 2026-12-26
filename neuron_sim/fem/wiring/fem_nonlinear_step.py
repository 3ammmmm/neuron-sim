"""Binds the advance's entry state, lumped nodal mass and load to fem_nonlinear_step as the advance option."""

from neuron_sim import ops
from neuron_sim.fem.wiring._advance import device, step

CONSTANTS = ('iterations',)


def run(inputs, iterations):
    result = ops.run(
        'fem_nonlinear_step', inputs['reference'], inputs['tets'], inputs['position'], inputs['velocity'],
        inputs['lame_lambda'], inputs['lame_mu'], inputs['nodal_mass'], inputs['nodal_load'], inputs['valid'],
        inputs['fixed'], step(inputs), iterations, device=device(inputs))
    return dict(position=result.position, velocity=result.velocity, reaction=result.reaction)
