"""Per-episode joint and DOF load use against two-sided ratings: ``sim.query("joint_load_envelope", ...)``.

The load is the simulation's ``qfrc_actuator`` (generalized actuator force per DOF); ``load`` replaces it
with the caller's ``(nenv, nv)`` array. ``positive`` and ``negative`` are the ``(nv,)`` rating magnitudes
(required; cast to the state precision). The joints are the model's ``jnt_dofadr``. Keywords: ``dt``
(default the model timestep), ``valid``, ``reset_ids`` and ``state`` (the previous result: the caller
carries it). ``valid`` defaults to the axes whose load is finite: an axis whose load is NaN or infinite
(its environment's state blew up) contributes zero and breaks its streak in its own row, and the other
environments are read as usual. An explicit ``valid`` must cover only finite loads, else ValueError. The
operator has no array-level device entry, so the query runs its NumPy reference on the
host on every device, in the precision of the simulation; ``device`` (the simulation's) is not used.
"""

import numpy as np

from neuron_sim import ops


def run(qfrc_actuator, jnt_dofadr, opt, device, positive, negative, load=None, dt=None, valid=None, reset_ids=(),
        state=None):
    load = qfrc_actuator if load is None else load
    dtype = load.dtype
    if valid is None:
        valid = np.isfinite(load)
    return ops.run('joint_load_envelope', load, np.asarray(positive, dtype), np.asarray(negative, dtype), jnt_dofadr,
                   opt.timestep if dt is None else dt, valid=valid, reset_ids=reset_ids, state=state,
                   device='reference')
