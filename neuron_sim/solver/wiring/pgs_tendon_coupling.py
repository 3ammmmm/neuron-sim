"""pgs_tendon_coupling in place of the mixed scan for the tendon equalities of the PGS solve.

Each tendon equality L1 - L1_0 = P(L2 - L2_0) is solved on the tendon lengths and moment arms of
the current state with the dense generalized inverse mass, from zero impulse, with the length error
converted to a target speed by the gain beta / timestep.
"""

import numpy as np

from neuron_sim import ops
from neuron_sim.solver.wiring import _pgs

FAMILIES = ('tendon_equality',)
READS = ('ten_length', 'ten_J')


def step(state, args, *, beta):
    """Row-family hook of the PGS solve: rows taken, generalized impulse (E,V), nothing to keep."""
    model, data = state.model, state.data
    rows = _pgs.family_rows(state, FAMILIES)
    if not rows.any():
        return rows, np.zeros_like(args['qvel']), None
    equalities = _pgs.row_ids(state, rows)
    _, _, jac, impulse, _, _, _ = ops.reference('pgs_tendon_coupling')(
        data.ten_length, data.ten_J, args['qvel'], args['inv_mass'], model.tendon_length0,
        model.eq_obj1id[equalities], model.eq_obj2id[equalities], model.eq_data[equalities],
        args['efc_active'][:, rows], args['iterations'], gain=beta / state.dt)
    return rows, np.einsum('erv,er->ev', jac, impulse), None
