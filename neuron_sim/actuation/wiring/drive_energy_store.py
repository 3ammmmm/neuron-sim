"""Force-stage member ``drive_energy_store``: shared elastic reservoirs charged by braking, spent by driving.

Constant ``group_slots`` (groups, slots) lists the axes of each reservoir (-1 pads); actuators it does not
list keep their force. At the step's speed, braking work of listed axes charges the reservoir and driving
work discharges it, within ``charge_limit`` / ``discharge_limit`` (W), ``capacity`` (J) and the stored
energy (``charge_efficiency``, ``discharge_efficiency``); each direction is scaled in proportion and the
scaled forces replace the law forces. Optional ``bypass`` (scalar or one flag per actuator) passes an axis
outside the store. State ``drive_energy_store_energy`` (per reservoir; zero: empty) is fed back on the next
step; ``_charge_power``, ``_discharge_power``, ``_loss`` and ``_unmet_force`` report the step.
"""

import numpy as np

from neuron_sim import ops
from neuron_sim.actuation.wiring import chain
from neuron_sim.actuation.wiring.drive_dc_bus import listed
from neuron_sim.actuation.wiring.motor_current import timestep

STAGE = 'force'
READS = ('qvel',)
CONSTANTS = ('group_slots', 'capacity', 'charge_limit', 'discharge_limit')
OPTIONAL = ('charge_efficiency', 'discharge_efficiency', 'bypass')


def state(constants):
    groups = len(np.asarray(constants['group_slots']))
    return (('energy', (groups,), 'real'), ('charge_power', (groups,), 'real'),
            ('discharge_power', (groups,), 'real'), ('loss', (groups,), 'real'), ('unmet_force', ('nu',), 'real'))


def check(model, constants, nenv=None):
    """Refuse constants the insert cannot run with when the step is declared, before its state is sized:
    ``group_slots`` as ``chain.group_slots``; per group or per environment, ``capacity`` finite and
    nonnegative, ``charge_limit`` and ``discharge_limit`` nonnegative (+inf allowed), ``charge_efficiency`` and
    ``discharge_efficiency`` in (0, 1]."""
    name = 'drive_energy_store'
    groups = (len(chain.group_slots(name, constants['group_slots'], model.nu)),)
    chain.constant(name, 'capacity', constants['capacity'], groups, nonnegative=True, env=nenv)
    for key in ('charge_limit', 'discharge_limit'):
        chain.constant(name, key, constants[key], groups, nonnegative=True, infinite='+', env=nenv)
    for key in ('charge_efficiency', 'discharge_efficiency'):
        chain.fraction(name, key, constants.get(key, 1.), groups, env=nenv)


def apply(m, d, ctrl, force, state, *, group_slots, capacity, charge_limit, discharge_limit, bypass=False,
          **efficiency):
    candidate = force['actuator_force']
    slots = np.asarray(group_slots)
    result = ops.reference('drive_energy_store')(
        d.actuator_moment, d.qvel, candidate, slots, state['energy'], capacity, charge_limit, discharge_limit,
        timestep(m, candidate.dtype), bypass=np.asarray(bypass, dtype=bool), **efficiency)
    keep = listed(slots, candidate.shape[1])
    return ({'actuator_force': np.where(keep, result.actuator_force, candidate)},
            {'energy': result.energy, 'charge_power': result.charge_power,
             'discharge_power': result.discharge_power, 'loss': result.loss,
             'unmet_force': np.where(keep, result.unmet_force, 0)})
