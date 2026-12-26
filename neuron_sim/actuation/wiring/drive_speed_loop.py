"""Force-stage member ``drive_speed_loop``: a sampled speed PI loop over a DC motor winding.

The law actuator force is the target shaft speed of each actuator (``actuator_force = gain * ctrl``
makes ``ctrl`` the speed target for a unit-gain actuator). Every ``period`` steps the PI loop (``kp``,
``ki``, ``backcalc``, ``integral_limit``) samples the speed error and requests a current within the
speed-dependent and supply limits; the winding (``resistance``, ``inductance``, ``torque_constant``,
``voltage_limit``, ``current_limit``) advances every step and its torque replaces the force. State
``drive_speed_loop_remaining`` (steps to the next sample; zero samples at once), ``_integral``,
``_unlimited_current``, ``_current_request`` and ``_current`` are fed back on the next step;
``_sampled`` and ``_voltage`` report the step.
"""

import numpy as np

from neuron_sim import ops
from neuron_sim.actuation.drives.drive_speed_loop.reference import State
from neuron_sim.actuation.wiring import chain
from neuron_sim.actuation.wiring.motor_current import timestep

STAGE = 'force'
READS = ('qvel',)
CONSTANTS = ('period', 'kp', 'ki', 'backcalc', 'integral_limit', 'speed_limit', 'resistance', 'inductance',
             'torque_constant', 'voltage_limit', 'current_limit')
OPTIONAL = ('enabled',)
HISTORY = ('integral', 'unlimited_current', 'current_request', 'current')


def state(constants):
    return (('remaining', ('nu',), 'int'), *((field, ('nu',), 'real') for field in HISTORY),
            ('sampled', ('nu',), 'bool'), ('voltage', ('nu',), 'real'))


def check(model, constants, nenv=None):
    """Refuse constants the insert cannot run with when the step is declared, naming the constant: integer
    ``period`` of at least one step, scalar, per actuator or per environment; every other constant finite and
    nonnegative, scalar or per actuator (no environment axis), with ``speed_limit`` and ``resistance``
    positive."""
    name, shape = 'drive_speed_loop', (model.nu,)
    chain.integer(name, 'period', constants['period'], shape, minimum=1, env=nenv)
    for key in CONSTANTS[1:]:
        chain.constant(name, key, constants[key], shape, nonnegative=True,
                       positive=key in ('speed_limit', 'resistance'), env=False)


def apply(m, d, ctrl, force, state, *, period, enabled=True, **constants):
    candidate = force['actuator_force']
    previous = State(state['remaining'].astype(np.int64), *(state[field] for field in HISTORY))
    result = ops.reference('drive_speed_loop')(
        d.actuator_moment, d.qvel, candidate, timestep(m, candidate.dtype), period=np.asarray(period),
        state=previous, enabled=np.asarray(enabled, dtype=bool), **constants)
    return ({'actuator_force': result.actuator_force},
            {**dict(zip(State._fields, result.state, strict=True)), 'sampled': result.sampled,
             'voltage': result.voltage})
