"""Force-stage member ``shared_current_limit``: motor currents projected onto bounds and group budgets.

The requested current of a listed actuator is its law force over ``torque_constant``; its force becomes
``torque_constant`` times the projected current. Actuators that ``group_slots`` does not list keep their
force. State ``shared_current_limit_current`` and ``_limited`` per actuator, ``_group_load`` and
``_group_limited`` per group.
"""

import numpy as np

from neuron_sim import ops
from neuron_sim.actuation.wiring import chain

STAGE = 'force'
READS = ()
CONSTANTS = ('lower', 'upper', 'torque_constant', 'group_slots', 'budget')
OPTIONAL = ('weight', 'enabled')


def state(constants):
    groups = len(np.asarray(constants['group_slots']))
    return (('current', ('nu',), 'real'), ('limited', ('nu',), 'bool'),
            ('group_load', (groups,), 'real'), ('group_limited', (groups,), 'bool'))


def check(model, constants, nenv=None):
    """Refuse constants the insert cannot run with when the step is declared, before its state is sized:
    ``group_slots`` as ``chain.group_slots``; on the listed actuators (the operator ignores the others; NaN is
    refused everywhere), ``lower``, ``upper`` and ``torque_constant`` finite, ``lower <= upper`` and ``weight``
    positive; ``budget`` finite and nonnegative per group, and not below the load of the currents nearest zero
    (``clip(0, lower, upper)``), which the operator refuses as an infeasible budget. Each may carry one
    environment axis of ``nenv`` rows."""
    name, nu = 'shared_current_limit', model.nu
    slots = chain.group_slots(name, constants['group_slots'], nu)
    listed = np.zeros(nu, dtype=bool)
    listed[slots[slots >= 0]] = True
    values = {}
    for key, default in (('lower', None), ('upper', None), ('torque_constant', None), ('weight', 1.)):
        value = chain.constant(name, key, constants.get(key, default), (nu,), infinite='+-', env=nenv)
        value = np.atleast_2d(np.broadcast_to(value, value.shape[:-1] + (nu,)))[:, listed]
        if not np.isfinite(value.astype(np.float32)).all():
            chain.refuse(name, f'constant {key} must be finite in float32 on the actuators group_slots lists')
        if key == 'weight' and not np.all(value.astype(np.float32) > 0):
            chain.refuse(name, 'constant weight must be positive on the actuators group_slots lists')
        values[key] = value
    budget = np.atleast_2d(chain.constant(name, 'budget', constants['budget'], (len(slots),), nonnegative=True,
                                          env=nenv))
    try:
        lower, upper = np.broadcast_arrays(values['lower'], values['upper'])
        columns = np.cumsum(listed) - 1
        nearest = np.clip(0, lower, upper)
        floors = np.zeros((len(nearest), len(slots)))
        for group, row in enumerate(slots):
            floors[:, group] = np.sum(nearest[:, columns[row[row >= 0]]] ** 2, axis=1)
        budget, floors = np.broadcast_arrays(budget, floors)
    except ValueError:
        chain.refuse(name, 'constants lower, upper and budget carry environment axes of different lengths')
    chain.ordered(name, 'lower', lower, 'upper', upper)
    below = budget < floors
    if below.any():
        group = int(np.flatnonzero(below.any(axis=0))[0])
        chain.refuse(name, f'constant budget of group {group} is below {floors[:, group].max()!r}, the load of '
                           'the currents nearest zero within [lower, upper]')


def apply(m, d, ctrl, force, state, *, lower, upper, torque_constant, group_slots, budget, weight=1, enabled=True):
    candidate = force['actuator_force']
    constant = np.broadcast_to(np.asarray(torque_constant, dtype=candidate.dtype), candidate.shape)
    target = np.divide(candidate, constant, out=np.zeros_like(candidate), where=constant != 0)
    slots = np.asarray(group_slots)
    result = ops.reference('shared_current_limit')(d.actuator_moment, target, lower, upper, weight, constant,
                                                   slots, budget, np.asarray(enabled, dtype=bool))
    listed = np.zeros(candidate.shape[1], dtype=bool)
    listed[slots[slots >= 0]] = True
    return ({'actuator_force': np.where(listed, result.actuator_force, candidate)},
            {'current': result.current, 'limited': result.limited, 'group_load': result.group_load,
             'group_limited': result.group_limited})
