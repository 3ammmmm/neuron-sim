"""Per-DOF generalized force by source with the inertial residual: ``sim.query("view_force_budget", ...)``.

Binds the simulation's ``qfrc_passive``, ``qfrc_bias``, ``qfrc_applied``, ``qfrc_actuator`` and
``qfrc_constraint``. ``inertia`` defaults to ``M qacc`` of the current state, from the operator ``support``
(``mul_m``, NumPy reference, on the host); the caller may pass its own ``(nenv, nv)`` array. Keywords:
``dof_ids`` (default every DOF), ``source_mask`` (default every source) and ``valid``. Call it after
``sim.forward()`` for one consistent frame.
"""

from types import SimpleNamespace

import numpy as np

from neuron_sim import ops
from neuron_sim.sensors.observation.view_force_budget.reference import SOURCES


def run(sim, qfrc_passive, qfrc_bias, qfrc_applied, qfrc_actuator, qfrc_constraint, qacc, M, device, dof_ids=None,
        source_mask=None, inertia=None, valid=None):
    nenv, nv = qacc.shape
    model = sim._model.cast(qacc.dtype)
    if inertia is None:
        inertia = ops.reference('support', 'mul_m')(model, SimpleNamespace(nenv=nenv, M=M), qacc)
    data = SimpleNamespace(nenv=nenv, dtype=qacc.dtype, qfrc_passive=qfrc_passive, qfrc_bias=qfrc_bias,
                           qfrc_applied=qfrc_applied, qfrc_actuator=qfrc_actuator, qfrc_constraint=qfrc_constraint)
    return ops.run('view_force_budget', data, np.arange(nv) if dof_ids is None else dof_ids,
                   np.ones(len(SOURCES), bool) if source_mask is None else source_mask, inertia, valid=valid,
                   device=device)
