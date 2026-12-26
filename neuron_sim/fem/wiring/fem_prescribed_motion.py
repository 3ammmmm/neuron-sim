"""Binds the assembled forces, lumped nodal mass, target_position and constrained to fem_prescribed_motion as
the nodal option.

Fixed nodes keep position, velocity and reaction of the plain node update; the support wrench is not kept.
"""

import numpy as np

from neuron_sim import ops
from neuron_sim.fem.wiring._advance import axes, device, step

CONSTANTS = ('support_id', 'nsupport')
INITIAL = {'constrained': 'constrained'}


def run(inputs, support_id, nsupport):
    result = ops.run(
        'fem_prescribed_motion', inputs['nodal_mass'], inputs['position'], inputs['velocity'],
        inputs['internal_force'], inputs['nodal_load'], inputs['constrained'], inputs['target_position'],
        np.asarray(support_id), nsupport, step(inputs), device=device(inputs))
    fixed = axes(inputs['fixed'])
    return dict(position=np.where(fixed, inputs['position'], result.position),
                velocity=np.where(fixed, inputs['velocity'], result.velocity),
                reaction=np.where(fixed, inputs['reaction'], result.reaction))
