"""Actuator power and signed work per actuator group on the current state: ``sim.query("actuator_work_view", ...)``.

Binds ``actuator_moment``, ``qvel`` and ``actuator_force`` of the simulation. These belong to one frame
after ``sim.forward()``; right after ``sim.step()`` the velocity is the integrated one. Keywords:
``group_ids`` (one group index per actuator, default all in group 0), ``ngroup`` (default the largest
index plus one), ``dt`` (elapsed time, default the model timestep), ``old_work`` (the ``next_work`` of the
previous result: the caller carries the ledger) and ``reset`` (boolean per environment).
The operator has no array-level device entry, so the query runs its NumPy reference on the host on every
device, in the precision of the simulation; ``device`` (the simulation's) is not used.
"""

import numpy as np

from neuron_sim import ops


def run(actuator_moment, qvel, actuator_force, opt, device, group_ids=None, ngroup=None, dt=None, old_work=None,
        reset=None):
    ids = np.zeros(actuator_force.shape[1], np.intp) if group_ids is None else np.asarray(group_ids)
    if ngroup is None:
        ngroup = int(ids.max()) + 1 if ids.size else 1
    return ops.run('actuator_work_view', actuator_moment, qvel, actuator_force, ids, ngroup,
                   opt.timestep if dt is None else dt, old_work, reset=reset, device='reference')
