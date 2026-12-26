"""Checkpoints of the attached sleep advance at a step boundary.

``sim.tool('sleep_restart')`` returns the archive of ``sleep_restart.save_sleep`` (``np.savez``-ready
arrays) for the current sleep state; ``body_ids`` names the body of each column (default: the column).
``sim.tool('sleep_restart', archive=archive)`` restores it with ``sleep_restart.restore_sleep`` into the
current sleep inputs (``body_ids``, ``src_ids`` and ``dst_ids`` are passed on), writes the restored state
for the next step and returns the written fields. The last step's outputs (``active``, ``wake``,
``first_awake``, ``solver_seed``) are not written: the next step computes them. Needs
``Options(sleep=Sleep(...))``.
"""

import numpy as np

from neuron_sim.solver.sleep import sleep_restart
from neuron_sim.solver.sleep.sleep_step.static import BINDING, FIELDS
from neuron_sim.types import make_data_class

_Batch = make_data_class(spec.name for spec in FIELDS)
_STATE = tuple(name for name in BINDING.writes if name in BINDING.reads)


def run(sim, archive=None, body_ids=None, src_ids=None, dst_ids=None):
    solver = sim.solver('solver')
    if solver.options.sleep is None:
        raise ValueError('sleep_restart: saves the sleep advance; attach ns.solver.Options(sleep=Sleep(...))')
    values = solver.read(*(spec.name for spec in FIELDS))
    data = _Batch(sim._data.nenv, np.dtype(sim._data.dtype), **values)
    if archive is None:
        return sleep_restart.save_sleep(data, body_ids=body_ids)
    restored = sleep_restart.restore_sleep(archive, data, body_ids=body_ids, src_ids=src_ids, dst_ids=dst_ids)
    fields = {name: getattr(restored, name) for name in _STATE}
    solver.write(**fields)
    return fields
