"""Restart contract of the NoSlip stage on the attached Newton and NoSlip schedule.

``sim.tool('noslip_restart')`` returns the archive of ``noslip_restart.snapshot`` for the current frame
(NoSlip owns no history, so the archive is empty). ``sim.tool('noslip_restart', archive=archive)``
checks with ``noslip_restart.restore`` that the current frame is a freshly assembled and solved frame
whose contacts, candidates and active rows agree, writes the restored fields (none) and returns them;
``contact_env`` is passed on. Needs ``Options(noslip_iterations=n)``.
"""

from types import SimpleNamespace

import numpy as np

from neuron_sim.solver.noslip import noslip_restart
from neuron_sim.solver.wiring import _read

_FIELDS = ('ncon', 'contact_cand', 'contact_geom', 'contact_dim', 'contact_includemargin', 'contact_dist',
           'contact_pos', 'contact_frame', 'cand_dist', 'cand_pos', 'cand_frame', 'efc_id', 'efc_type',
           'efc_active')


def _frame(sim, names):
    return SimpleNamespace(nenv=sim._data.nenv, dtype=np.dtype(sim._data.dtype), **_read.read(sim, *names))


def run(sim, archive=None, contact_env=None):
    if not sim.solver('solver').options.noslip_iterations:
        raise ValueError('noslip_restart: needs the NoSlip stage; attach ns.solver.Options(noslip_iterations=n)')
    saved = tuple(dict.fromkeys(noslip_restart.RESTORE_MAP.values()))
    if archive is None:
        return noslip_restart.snapshot(_frame(sim, saved))
    restored = noslip_restart.restore(sim._model, _frame(sim, _FIELDS + saved), archive, contact_env=contact_env)
    fields = {name: getattr(restored, name) for name in saved}
    if fields:
        sim.write(**fields)
    return fields
