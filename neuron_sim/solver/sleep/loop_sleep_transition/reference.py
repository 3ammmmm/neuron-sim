"""Hand the current unique joint graph to one maximal-coordinate sleep step."""

from typing import NamedTuple

import numpy as np

from neuron_sim.runtime.flags import bit
from neuron_sim.constraint.maximal.maximal_loop_step.static import LoopModel
from neuron_sim.solver.sleep.sleep_step import reference as sleep_step
from neuron_sim.constraint.maximal.maximal_loop_step.reference import _cycles
from neuron_sim.types import Data


class Transition(NamedTuple):
    data: Data
    joint_id: np.ndarray
    resident: np.ndarray
    cycle: np.ndarray
    closure: np.ndarray
    loop_active: np.ndarray
    joint_island: np.ndarray
    joint_active: np.ndarray


def run(model, data, joint_id, body_id, resident, enabled) -> Transition:
    """Merge permanent and switchable declarations, then commit sleep once.

    Static joint_id (declaration,) and body_id (declaration, 2) may repeat
    an undirected joint. Boolean resident and enabled broadcast to (env,
    declaration); either supplies a live edge. model.nedge counts distinct
    IDs. Output slots are in ascending ID order, with -1 for absent IDs.

    data follows sleep_step; its edges/valid are replaced, not accumulated.
    Pass result.data into the next call. All live edges participate in sleep,
    even bridges outside loop_active. joint_island names the dynamic side
    or -1 for absent, fixed-only or BAD_STATE rows. joint_active requires
    an advancing endpoint; it does not select a projection algorithm.
    """
    ids, pairs = np.asarray(joint_id), np.asarray(body_id)
    if ids.ndim != 1 or pairs.shape != (ids.size, 2):
        raise ValueError('expected one body pair per joint ID')
    unique, first, slots = np.unique(ids, return_index=True, return_inverse=True)
    if len(unique) != model.nedge:
        raise ValueError('nedge must count distinct joint IDs')
    ends = np.sort(pairs, axis=1)
    graph = LoopModel(model.nbody, ends[first], unique, 0, 0)
    if not np.array_equal(ends, graph.body_id[slots]):
        raise ValueError('conflicting endpoints for repeated joint ID')

    def union(mask):
        values = np.broadcast_to(mask, (data.nenv, ids.size))
        if values.dtype != np.bool_:
            raise ValueError('expected boolean joint masks')
        merged = np.zeros((data.nenv, model.nedge), bool)
        np.logical_or.at(merged.T, slots, values.T)
        return merged

    permanent = union(resident)
    valid = permanent | union(enabled)
    cycle, closure = _cycles(model.nbody, graph.body_id, valid)
    edges = np.broadcast_to(graph.body_id, (*valid.shape, 2))
    state = sleep_step.run(model, data.replace(edges=edges, valid=valid))
    committed = (state.flags & (1 << bit('BAD_STATE'))) == 0
    labels = state.body_island[:, graph.body_id].max(axis=2)
    owner = np.where(valid & committed[:, None], labels, -1)
    active = valid & state.active[:, graph.body_id].any(axis=2)
    return Transition(state, np.where(valid, graph.joint_id, -1), permanent, cycle, closure,
                      permanent | cycle, owner, active)
