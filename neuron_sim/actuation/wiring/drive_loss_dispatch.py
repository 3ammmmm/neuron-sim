"""Force-stage member ``drive_loss_dispatch``: minimum-loss split of a shaft load among drives.

Actuator ``actuator`` is the shared shaft: its law force is the requested load and its
``actuator_velocity`` the shaft speed. The drives (rows of ``torque_knots`` and ``loss_knots``) share
that shaft with unit arms; the shaft actuator's force becomes the load they deliver, the other actuators
keep their force. State ``drive_loss_dispatch_motor_torque`` (per drive) and, per environment,
``_loss`` and ``_unmet``.
"""

import numpy as np

from neuron_sim import ops

STAGE = 'force'
READS = ()
CONSTANTS = ('actuator', 'torque_knots', 'loss_knots', 'drive_efficiency', 'regen_efficiency', 'lower', 'upper')
OPTIONAL = ('enabled',)


def state(constants):
    return (('motor_torque', (len(np.asarray(constants['torque_knots'])),), 'real'),
            ('loss', (1,), 'real'), ('unmet', (1,), 'real'))


def check(model, constants):
    from neuron_sim.errors import OptionsError

    actuator = constants['actuator']
    if not isinstance(actuator, (int, np.integer)) or isinstance(actuator, bool) or not 0 <= actuator < model.nu:
        raise OptionsError('actuation Options.inserts: drive_loss_dispatch needs actuator, the index of the shaft '
                           'actuator')


def apply(m, d, ctrl, force, state, *, actuator, torque_knots, loss_knots, drive_efficiency, regen_efficiency,
          lower, upper, enabled=True):
    candidate = force['actuator_force']
    result = ops.reference('drive_loss_dispatch')(
        np.ascontiguousarray(candidate[:, actuator]), np.ascontiguousarray(d.actuator_velocity[:, actuator]),
        torque_knots, loss_knots, drive_efficiency, regen_efficiency, lower, upper, np.asarray(enabled, dtype=bool))
    after = candidate.copy()
    after[:, actuator] = result.delivered
    return ({'actuator_force': after},
            {'motor_torque': result.drive_torque, 'loss': result.total_loss, 'unmet': result.unmet})
