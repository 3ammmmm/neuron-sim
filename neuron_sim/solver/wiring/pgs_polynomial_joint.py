"""pgs_polynomial_joint in place of the mixed scan for the joint equalities of the PGS solve.

Each joint equality q1 - q1_0 = P(q2 - q2_0) (``eq_data`` holds the five ascending coefficients)
is solved on its two hinge or slide coordinates, relative to ``qpos0``, with the diagonal of the
generalized inverse mass and the target speed -beta * error / timestep. The previous impulses of
the same rows seed the scan and the impulses are kept as the rows' history.
"""

import numpy as np

from neuron_sim import ops
from neuron_sim.solver.wiring import _coordinates, _pgs
from neuron_sim.types import EqType

FAMILIES = ('joint_equality',)
READS = ('qpos',)
NAME = "pgs_rows='polynomial_joint'"


def _joints(model):
    equalities = np.flatnonzero(np.asarray(model.eq_type) == EqType.JOINT)
    pairs = np.stack((np.asarray(model.eq_obj1id)[equalities], np.asarray(model.eq_obj2id)[equalities]), axis=-1)
    return np.unique(pairs[pairs >= 0])


def check(model):
    """Refuse joint equalities on joints that are not hinge or slide joints."""
    _coordinates.scalar_joints(model, _joints(model), NAME)


def step(state, args, *, beta):
    """Row-family hook of the PGS solve: rows taken, generalized impulse (E,V), impulses to keep (E,R)."""
    model, data = state.model, state.data
    rows = _pgs.family_rows(state, FAMILIES)
    generalized = np.zeros_like(args['qvel'])
    if not rows.any():
        return rows, generalized, None
    equalities = _pgs.row_ids(state, rows)
    joints = _joints(model)
    qposadr, dofadr = _coordinates.scalar_joints(model, joints, NAME)
    ends = np.stack((model.eq_obj1id[equalities], model.eq_obj2id[equalities]), axis=-1)
    joint_id = np.where(ends >= 0, np.searchsorted(joints, ends), -1)
    previous, _ = _pgs.seed(args)
    result = ops.reference('pgs_polynomial_joint')(
        data.qpos[:, qposadr] - model.qpos0[qposadr], args['qvel'][:, dofadr],
        args['inv_mass'][:, dofadr, dofadr], joint_id, model.eq_data[equalities, :5], args['efc_active'][:, rows],
        previous[:, rows], beta, state.dt, args['iterations'])
    generalized[:, dofadr] = np.einsum('erj,er->ej', result.efc_J, result.impulse)
    return rows, generalized, _pgs.scatter(result.impulse, rows)
