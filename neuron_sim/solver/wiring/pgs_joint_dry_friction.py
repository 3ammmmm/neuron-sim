"""pgs_joint_dry_friction in place of the mixed scan for the friction-loss rows of the PGS solve.

DOF and tendon friction-loss rows are scanned on the generalized velocity with the budget
timestep * frictionloss. The previous impulses of the same rows seed the scan (already applied to
the free velocity, as the operator expects) and the impulses are kept as the rows' history.
"""

import numpy as np

from neuron_sim import ops
from neuron_sim.solver.wiring import _pgs

FAMILIES = ('frictionloss',)


def step(state, args):
    """Row-family hook of the PGS solve: rows taken, generalized impulse (E,V), impulses to keep (E,R)."""
    rows = _pgs.family_rows(state, FAMILIES)
    valid = args['efc_active'] & rows
    jac = np.where(valid[..., None], args['efc_J'], 0)
    response = np.einsum('evw,erw->erv', args['inv_mass'], jac)
    previous, _ = _pgs.seed(args)
    previous = np.where(valid, previous, 0)
    qvel = args['qvel'] + np.einsum('erv,er->ev', response, previous)
    result = ops.reference('pgs_joint_dry_friction')(qvel, jac, response, args['efc_frictionloss'], state.dt, valid,
                                                     previous, args['iterations'])
    return rows, np.einsum('erv,er->ev', jac, result.impulse), result.impulse
