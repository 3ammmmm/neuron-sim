"""Resolves which controller owns each control group and writes the owners' controls into ctrl.

``sim.tool('view_control_ownership', ownership=arbiter, commands=(...), reset_ids=(...))`` advances
the arbiter to ``now`` and writes the resolved group controls (the safe control where no lease is
live) into ``ctrl``. ``now`` defaults to the integer step count ``round(time / timestep)`` of each
environment. The groups' controls, flattened in group order, fill the ctrl columns ``columns``
(default: all ``nu`` columns in order). Returns ``{'ctrl': written ctrl, 'ownership': OwnershipResult}``.
The arbiter is the operator's ``ControlOwnership(safe_ctrl, nsource)``: the reference role's class on
the reference device, the kernel role's (float32) on the simulator. Its kernel step launches in the
simulator, so a simulation on the trainium device is refused.
"""

import numpy as np

from neuron_sim import ops
from neuron_sim.runtime.device_names import LONG_NAMES


def _arbiter(device):
    if device == 'reference':
        return ops.reference('view_control_ownership', 'ControlOwnership')
    if device == 'trn':
        raise NotImplementedError('view_control_ownership: the arbiter step launches in the simulator only; '
                                  'a trainium simulation has no launch for it')
    from neuron_sim.actuation.core.view_control_ownership.kernel import ControlOwnership

    return ControlOwnership


def run(time, ctrl, opt, device, ownership, commands=(), reset_ids=(), now=None, columns=None):
    kind = _arbiter(device)
    if not isinstance(ownership, kind):
        raise TypeError(f'view_control_ownership: on device {LONG_NAMES.get(device, device)!r} the arbiter is '
                        f'{kind.__module__}.ControlOwnership')
    if now is None:
        now = np.rint(np.asarray(time, np.float64) / opt.timestep).astype(np.int64)
    result = ownership.step(now, commands, reset_ids=reset_ids)
    groups = result.ctrl.reshape(ctrl.shape[0], -1).astype(ctrl.dtype)
    columns = np.arange(ctrl.shape[1]) if columns is None else np.asarray(columns)
    if columns.shape != groups.shape[1:]:
        raise ValueError(f'view_control_ownership: {groups.shape[1]} group controls for {columns.size} ctrl columns')
    written = ctrl.copy()
    written[:, columns] = groups
    return {'ctrl': written, 'ownership': result}
