"""Force-stage member ``drive_mutual_inductance``: groups of magnetically coupled DC windings.

Constant ``windings`` (groups, width) names the actuator of each winding (distinct indices). The law
actuator force of a winding's actuator is its terminal voltage; ``inductance`` broadcasts to
(groups, width, width); the other parameters to (groups, width). The coupled currents advance by
backward Euler and the force of a winding's actuator becomes ``torque_constant * current``; actuators
outside ``windings`` keep their force. An environment with an invalid inductance block or a failed
solve gets zero winding force. State ``drive_mutual_inductance_current`` (groups, width; fed back on the
next step), ``_copper_loss`` and ``_bad``.
"""

import numpy as np

from neuron_sim import ops
from neuron_sim.actuation.wiring.motor_current import timestep

STAGE = 'force'
READS = ('qvel',)
CONSTANTS = ('windings', 'resistance', 'inductance', 'emf_constant', 'torque_constant')
OPTIONAL = ('current_limit', 'enabled')


def state(constants):
    shape = np.shape(constants['windings'])
    return (('current', shape, 'real'), ('copper_loss', shape, 'real'), ('bad', (1,), 'bool'))


def check(model, constants):
    from neuron_sim.errors import OptionsError

    windings = np.asarray(constants['windings'])
    if (windings.ndim != 2 or not windings.size or windings.dtype.kind not in 'iu'
            or np.unique(windings).size != windings.size or np.any((windings < 0) | (windings >= model.nu))):
        raise OptionsError('actuation Options.inserts: drive_mutual_inductance needs windings as a (groups, width) '
                           'array of '
                           'distinct actuator indices')


def apply(m, d, ctrl, force, state, *, windings, resistance, inductance, emf_constant, torque_constant,
          **optional):
    candidate = force['actuator_force']
    windings = np.asarray(windings)
    result = ops.reference('drive_mutual_inductance')(
        d.actuator_moment[:, windings], d.qvel, state['current'], candidate[:, windings], resistance, inductance,
        timestep(m, candidate.dtype), emf_constant, torque_constant, **optional)
    after = candidate.copy()
    after[:, windings] = result.actuator_force
    return ({'actuator_force': after},
            {'current': result.current, 'copper_loss': result.copper_loss, 'bad': result.bad_env})
