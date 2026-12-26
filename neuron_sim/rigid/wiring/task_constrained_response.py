"""Mobility and effective mass along a generalized direction under the active equality constraints, for ``sim.query``."""

from types import SimpleNamespace

import numpy as np

from neuron_sim import ops
from neuron_sim.primitives.support.reference import full_m
from neuron_sim.runtime.layout_constraint import make_constraint_layout
from neuron_sim.types import ConstraintType


def run(sim, direction, *, env_ids=None, device):
    """Solve ``M x = direction + J.T f``, ``J x + R f = 0`` over the active equality rows of each environment.

    ``direction`` is ``[nv]`` or ``[N, nv]`` for the ``N`` environments of ``env_ids`` (all when
    None), used as given (not normalized). ``M``, the constraint rows ``J`` and their regularizer
    ``R`` are those of the last forward pass of the simulation (after ``sim.step`` the state at the
    start of that step; call ``sim.forward()`` first for the current positions). Only equality rows
    in use take part: they are the bilateral constraints; limits, friction and contacts are left
    out. Returns ``TaskResponse`` (free and constrained response, row forces, constraint force,
    mobility, effective mass, reachable, valid).

    The equality rows are found from the model's fixed row layout: a Sim keeps key 0 (equality 0) in its
    contact slots, so the Sim's own ``efc_type`` cannot tell contact rows from equality rows.
    """
    state = sim.read('M', 'efc_J', 'efc_D', 'efc_active', env_ids=env_ids)
    count, dtype = len(state['M']), state['M'].dtype
    mass = full_m(sim._model, SimpleNamespace(nenv=count, M=state['M']))
    equality = make_constraint_layout(sim._model).efc_type == ConstraintType.EQUALITY
    active = state['efc_active'].astype(np.bool_) & equality
    diagonal = state['efc_D']
    reg = np.divide(1, diagonal, out=np.zeros_like(diagonal), where=active & (diagonal > 0))
    direction = np.array(np.broadcast_to(np.asarray(direction, dtype), (count, sim._model.nv)))
    return ops.run('task_constrained_response', mass, direction, state['efc_J'], reg, active, device=device)
