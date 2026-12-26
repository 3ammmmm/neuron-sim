"""Binds the assembled total force and the material to fem_consistent_damping as the nodal option.

The velocity is the backward Euler solve with consistent mass and Rayleigh damping; free nodes then move
by x + dt * v', in the order of fem_nodal_step; fixed nodes keep position and velocity.

A free node with no lumped mass (no valid element touches it in that environment, for example when the
environment's elements are all off through ``valid``) has no row in the solve: it keeps its velocity and
drifts by x + dt * v, as in fem_nodal_step, and its reaction is zero.
"""

import numpy as np

from neuron_sim import ops
from neuron_sim.fem.wiring._advance import axes, device, step

CONSTANTS = ('alpha', 'beta')


def run(inputs, alpha, beta):
    dt = step(inputs)
    fixed = np.asarray(inputs['fixed'])
    held = fixed | (np.asarray(inputs['nodal_mass']) <= 0)
    result = ops.run(
        'fem_consistent_damping', inputs['reference'], inputs['tets'], inputs['velocity'], inputs['total_force'],
        inputs['density'], inputs['lame_lambda'], inputs['lame_mu'], alpha, beta, dt, held, inputs['velocity'],
        inputs['valid'], device=device(inputs))
    position = np.where(axes(fixed), inputs['position'],
                        inputs['position'] + dt[:, None, None] * result.next_velocity)
    reaction = np.where(axes(held & ~fixed), 0, result.reaction)
    return dict(position=position, velocity=result.next_velocity, reaction=reaction)
