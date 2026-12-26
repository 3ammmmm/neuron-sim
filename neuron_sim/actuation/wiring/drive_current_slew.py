"""Force-stage member ``drive_current_slew``: DC windings with asymmetric current slew limits.

The law actuator force is the commanded terminal voltage (as for ``motor_current``). The winding
current moves toward the circuit's current at most ``rise`` / ``fall`` amperes per second; the force is
``torque_constant * current``. State ``drive_current_slew_history`` (the last actual current, fed back on
the next step), ``_current`` (the delivered current; zero on disabled windings) and ``_voltage``.
"""

import numpy as np

from neuron_sim import ops
from neuron_sim.actuation.wiring import chain
from neuron_sim.actuation.wiring.motor_current import check_winding, parameters, timestep

STAGE = 'force'
READS = ('qvel',)
CONSTANTS = ('resistance', 'inductance', 'torque_constant', 'voltage_limit', 'current_limit', 'rise', 'fall')
OPTIONAL = ('enabled',)


def state(constants):
    return (('history', ('nu',), 'real'), ('current', ('nu',), 'real'), ('voltage', ('nu',), 'real'))


def check(model, constants, nenv=None):
    """Refuse constants the insert cannot run with when the step is declared, naming the constant: the winding
    as ``motor_current.check_winding``; ``rise`` and ``fall`` finite and nonnegative, scalar, per actuator or
    per environment."""
    name = 'drive_current_slew'
    check_winding(name, constants, model.nu)
    for key in ('rise', 'fall'):
        chain.constant(name, key, constants[key], (model.nu,), nonnegative=True, env=nenv)


def apply(m, d, ctrl, force, state, *, resistance, inductance, torque_constant, voltage_limit, current_limit,
          rise, fall, enabled=True):
    voltage = force['actuator_force']
    dtype, nu = voltage.dtype, voltage.shape[1]
    motor = parameters(dtype, (nu,), resistance, inductance, torque_constant, voltage_limit, current_limit)
    result = ops.reference('drive_current_slew')(d.actuator_moment, d.qvel, voltage, state['history'],
                                                 timestep(m, dtype), *motor, rise, fall,
                                                 enabled=np.asarray(enabled, dtype=bool), reset=False)
    return ({'actuator_force': result.actuator_force},
            {'history': result.history, 'current': result.current, 'voltage': result.voltage})
