"""pgs_compliant_joint in place of the mixed scan for the connect and weld rows of the PGS solve.

On models whose moving bodies each have one free joint the rows are written in body space (one
per-body change of coordinates of ``efc_J``) and solved as implicit spring-damper rows from zero
impulse. Each row's stiffness and damping come from its solref and solimp as the assembly reads
them (reference acceleration gains), times the row's effective mass 1 / (J M^-1 J^T); the error is
``efc_pos - efc_margin``.
"""

import numpy as np

from neuron_sim import ops
from neuron_sim.solver.wiring import _pgs

FAMILIES = ('body_equality',)
READS = ('efc_pos', 'efc_margin', 'efc_pos_imp', 'efc_solref', 'efc_solimp')


def check(model):
    """Refuse models whose rows cannot be written in body space."""
    _pgs.free_joint_model(model, "pgs_rows='compliant_joint'", frictionloss=True)


def step(state, args):
    """Row-family hook of the PGS solve: rows taken, generalized impulse (E,V), nothing to keep."""
    model, data = state.model, state.data
    rows, index, bodies, jac, response = _pgs.body_family(state, args, FAMILIES)
    if not rows.any():
        return rows, np.zeros_like(args['qvel']), None
    active = args['efc_active'][:, rows]
    gains = ops.reference('constraint_assemble', 'kbi')
    stiffness, damping, impedance = gains(model, data.efc_solref[:, index], data.efc_solimp[:, index],
                                          data.efc_pos_imp[:, index])
    diagonal = np.einsum('erbi,erbi->er', jac, response)
    mass = np.divide(1, diagonal, out=np.zeros_like(diagonal), where=active & (diagonal > 0))
    result = ops.reference('pgs_compliant_joint')(
        bodies['cvel'], jac, response, data.efc_pos[:, index] - data.efc_margin[:, index],
        stiffness * impedance * mass, damping * mass, active, state.dt, args['iterations'])
    return rows, np.einsum('erv,er->ev', data.efc_J[:, index], result.impulse), None
