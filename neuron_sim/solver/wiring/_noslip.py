"""Layouts shared by the NoSlip variants: post-solve body velocities, contact loads, impulses back to the solve."""

import numpy as np

from neuron_sim.contact.core.contact_force import contact_force
from neuron_sim.rigid.core.solve_m import reference as solve_m
from neuron_sim.runtime.layout_constraint import make_constraint_layout
from neuron_sim.solver.pgs.pgs_solve import reference as pgs_solve
from neuron_sim.solver.wiring import _pgs
from neuron_sim.types import ConeType

READS = ('qvel', 'cdof', 'cvel', 'subtree_com', 'xipos', 'ximat', 'efc_type', 'efc_id', 'contact_cand',
         'contact_geom', 'contact_dim', 'contact_frame', 'contact_pos')
"""Simulation fields the NoSlip variants read besides those of the Newton and NoSlip schedule."""


def solved(model, data):
    """The solved frame in body space.

    Returns the step state, the ``state.rigid`` arguments with each body's velocity after the solve
    (v + dt qacc), the COM position and rotation Jacobians (E,B,V,3), the contact-frame impulses
    (E,C,6) of the solve (normal, two tangents, spin, two rolling; dt times the row forces) and the
    contacts that have tangent rows (condim 3 or more).
    """
    state = pgs_solve._state(model, data)
    args, linear, angular = _pgs.free(state, state.dt * data.qacc)
    load = state.dt * contact_force(state.model, data)
    return state, args, linear, angular, load, args['valid'] & (data.contact_dim >= 3)


def velocity(state, data):
    """Generalized velocity (E,V) after the solve: v + dt qacc."""
    return data.qvel + state.dt * data.qacc


def rows(args, linear, angular, axes):
    """Generalized rows (E,C,K,V) of the relative point velocity (side 1 minus side 0) along world axes (E,C,K,3)."""
    env = np.arange(len(axes))[:, None]
    result = 0
    for side, sign in enumerate((-1, 1)):
        index = env, args['body_id'][..., side]
        moment = np.cross(args['arm'][:, :, side, None], axes)
        result = result + sign * (np.einsum('ecvi,ecki->eckv', linear[index], axes)
                                  + np.einsum('ecvi,ecki->eckv', angular[index], moment))
    return result


def generalized(args, linear, angular, force, torque=None):
    """Generalized impulse (E,V) of world impulses (E,C,3) on side 1 at the contacts, opposite on side 0.

    torque (E,C,3) adds a pure moment on side 1 (opposite on side 0).
    """
    env = np.arange(len(force))[:, None]
    impulse = 0
    for side, sign in enumerate((-1, 1)):
        index = env, args['body_id'][..., side]
        moment = np.cross(args['arm'][:, :, side], force)
        if torque is not None:
            moment = moment + torque
        impulse = impulse + sign * (np.einsum('ecvi,eci->ev', linear[index], force)
                                    + np.einsum('ecvi,eci->ev', angular[index], moment))
    return impulse


def world(frame, components):
    """World vectors (E,C,3) of tangent components (E,C,2) in the contact frames (E,C,3,3)."""
    return np.einsum('eck,ecki->eci', components[..., :2], frame[..., 1:3, :])


def commit(state, data, impulse, change=None):
    """The fields a NoSlip variant writes: its generalized impulse (E,V) added to the solve.

    qfrc_constraint gains impulse / dt and qacc the matching acceleration. With elliptic cones,
    change (E,C,K) adds to the force of the contact rows 1..K (two tangents, then spin); pyramidal
    rows keep the solve's forces.
    """
    model = state.model
    force = (impulse / state.dt).astype(data.qacc.dtype)
    updates = dict(qfrc_constraint=data.qfrc_constraint + force,
                   qacc=data.qacc + solve_m.solve(model, data.qLD, data.qLDiagInv, force))
    if change is not None and model.opt.cone == ConeType.ELLIPTIC:
        address = make_constraint_layout(model).contact_efc_address
        rows_force = data.efc_force.copy()
        for component in range(change.shape[-1]):
            env, slot = np.nonzero(state.valid & (address >= 0) & (data.contact_dim > component + 1))
            rows_force[env, address[slot] + component + 1] += change[env, slot, component] / state.dt
        updates['efc_force'] = rows_force
    return updates
