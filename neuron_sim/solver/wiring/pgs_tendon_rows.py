"""pgs_tendon_rows in place of the mixed scan for the tendon equalities and tendon limits of the PGS solve.

A tendon equality with a linear polynomial, L1 - L1_0 = c0 + c1 (L2 - L2_0), is the length
coupling L1 - c1 L2 = L1_0 + c0 - c1 L2_0 (L1 = L1_0 + c0 without a second tendon). Every limited
tendon has a lower and an upper stop at ``tendon_range`` with ``tendon_margin``; unlimited tendons
have none. Each environment is solved on its own, with the couplings of its disabled equalities
left out, from zero impulse; length errors become target speeds through the gain beta / timestep.
"""

import numpy as np

from neuron_sim import ops
from neuron_sim.solver.wiring import _pgs
from neuron_sim.types import EqType

FAMILIES = ('tendon_equality', 'tendon_limit')
READS = ('ten_length', 'ten_J')
NAME = "pgs_rows='tendon_rows'"


def check(model):
    """Refuse tendon equalities with a polynomial of degree above one."""
    from neuron_sim.errors import OptionsError

    equalities = np.flatnonzero(np.asarray(model.eq_type) == EqType.TENDON)
    curved = equalities[np.any(np.asarray(model.eq_data)[equalities, 2:5] != 0, axis=-1)]
    if len(curved):
        raise OptionsError(f'solver Options.pgs_rows: {NAME} solves linear tendon couplings; equalities '
                           f'{curved.tolist()} '
                           "have a polynomial of higher degree (use pgs_rows=('tendon_coupling',))")


def _coupling(model, equalities):
    coupling = np.zeros((len(equalities), model.ntendon), dtype=model.dtype)
    target = np.zeros(len(equalities), dtype=model.dtype)
    for row, equality in enumerate(equalities):
        first, second = model.eq_obj1id[equality], model.eq_obj2id[equality]
        constant, slope = model.eq_data[equality, :2]
        coupling[row, first] += 1
        target[row] = model.tendon_length0[first] + constant
        if second >= 0:
            coupling[row, second] -= slope
            target[row] -= slope * model.tendon_length0[second]
    return coupling, target


def step(state, args, *, beta):
    """Row-family hook of the PGS solve: rows taken, generalized impulse (E,V), nothing to keep."""
    model, data = state.model, state.data
    rows = _pgs.family_rows(state, FAMILIES)
    if not rows.any():
        return rows, np.zeros_like(args['qvel']), None
    equality_rows = _pgs.family_rows(state, ('tendon_equality',))
    equalities = _pgs.row_ids(state, equality_rows)
    coupling, target = _coupling(model, equalities)
    limited = np.asarray(model.tendon_limited, dtype=bool)[:, None]
    bounds = np.where(limited, model.tendon_range, np.array([-np.inf, np.inf], dtype=model.dtype))
    margin = model.tendon_margin[:, None]
    enabled = args['efc_active'][:, equality_rows]
    solve = ops.reference('pgs_tendon_rows')
    tension = np.zeros(data.ten_length.shape, dtype=data.dtype)
    for env in range(data.nenv):
        couple = np.where(enabled[env, :, None], coupling, 0)
        _, impulse, _, _, _ = solve(data.ten_length[env:env + 1], data.ten_J[env:env + 1], args['qvel'][env:env + 1],
                                    args['inv_mass'][env:env + 1], couple, target, bounds, args['iterations'],
                                    margin=margin, gain=beta / state.dt)
        stops = impulse[0, len(equalities):].reshape(model.ntendon, 2)
        tension[env] = couple.T @ impulse[0, :len(equalities)] + stops[:, 0] - stops[:, 1]
    return rows, np.einsum('etv,et->ev', data.ten_J, tension), None
