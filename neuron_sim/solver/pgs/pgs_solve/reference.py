"""Independent fixed-round PGS scans sharing the same smooth velocity increment."""

import numpy as np

from neuron_sim.runtime.layout_constraint import make_constraint_layout
from neuron_sim.solver.core.iterative_step_state import IterativeStepState, PGSHistory
from neuron_sim.solver.pgs.pgs_solve.static import BINDING as BINDING
from neuron_sim.solver.pgs.pgs_solve.static import HISTORY
from neuron_sim.primitives.support import reference as _support
from neuron_sim.rigid.core.solve_m import reference as solve_m
from neuron_sim.solver.pgs.pgs_mixed_history.reference import MixedHistory, pgs_mixed_history
from neuron_sim.solver.pgs.pgs_rigid_step.reference import ContactHistory, pgs_rigid_step
from neuron_sim.types import DisableBit


def _state(model, data):
    """Sim.reset initializes only the noncontact prefix; complete blank slot metadata locally."""
    layout = make_constraint_layout(model)
    start = layout.ne + layout.nf + layout.nl
    if layout.nc:
        blank = ~(data.efc_type[:, start:].any(axis=1) | data.efc_id[:, start:].any(axis=1))
        if blank.any():
            kinds, ids = data.efc_type.copy(), data.efc_id.copy()
            kinds[blank, start:] = layout.efc_type[start:]
            ids[blank, start:] = layout.efc_id[start:]
            data = data.replace(efc_type=kinds, efc_id=ids)
    return IterativeStepState(model, data)


def _previous(model, data):
    if model.opt.disableflags & DisableBit.WARMSTART:
        return None
    used = data.pgs_valid.any(axis=1)
    if np.any(used & ~((data.pgs_timestep > 0) & np.isfinite(data.pgs_timestep))):
        raise ValueError('expected positive finite PGS history timestep')
    return PGSHistory(
        MixedHistory(data.pgs_type, data.pgs_id, data.pgs_direction, data.pgs_valid,
                     data.pgs_impulse, data.pgs_timestep),
        ContactHistory(data.pgs_contact_id, data.pgs_contact_valid, data.pgs_contact_frame,
                       data.pgs_contact_impulse),
    )


def _contact_impulse(state, delta, history, contact=None, warmstart=None):
    model, data = state.model, state.data
    args = state.rigid(model.opt.iterations, history)
    linear, angular = _support.jac(model, data, data.xipos, np.arange(model.nbody))
    args['cvel'][..., :3] += np.einsum('ebvi,ev->ebi', angular, delta)
    args['cvel'][..., 3:] += np.einsum('ebvi,ev->ebi', linear, delta)
    extra = {}
    if warmstart is not None:
        args['history'], extra = warmstart(state, args)
    if contact is None:
        result = pgs_rigid_step(**args)
        point = np.einsum('eci,ecij->ecj', result.impulse[..., :3], args['frame'])
        torque = np.einsum('eci,ecij->ecj', result.impulse[..., 3:], args['frame'])
        cache = result.history
    else:
        point, torque, cache = contact(state, args)
    impulse = np.zeros_like(data.qvel)
    for side, sign in enumerate((-1, 1)):
        index = state.env, args['body_id'][..., side]
        moment = torque + np.cross(args['arm'][:, :, side], point)
        impulse += sign * (np.einsum('ecvi,eci->ev', linear[index], point)
                           + np.einsum('ecvi,eci->ev', angular[index], moment))
    # the impulse of each contact in its own frame: normal, two tangents, spin, two rolling
    frame = np.where(state.valid[..., None, None], args['frame'], 0)
    components = np.concatenate((np.einsum('ecij,ecj->eci', frame, point),
                                 np.einsum('ecij,ecj->eci', frame, torque)), axis=-1)
    return impulse, cache, extra, components


def _row_families(state, args, rows):
    """Run the row-family hooks on the mixed arguments; return what the mixed scan keeps.

    Each hook gets the mixed arguments (free velocity included) and returns the mixed rows it
    solves (R,) or (E,R), their generalized impulse (E,V) and the impulses (E,R) to keep as their
    history (or None). The mixed scan then runs on the other rows only.
    """
    shape = args['efc_active'].shape
    solved_all = np.zeros(shape, dtype=bool)
    impulse = np.zeros_like(args['qvel'])
    kept = []
    for family in rows:
        solved, generalized, saved = family(state, args)
        solved = np.broadcast_to(solved, shape)
        if np.any(solved & solved_all):
            raise ValueError('two PGS row families solve the same rows')
        solved_all |= solved
        impulse += generalized
        if saved is not None:
            kept.append((solved & args['efc_active'], saved))
    if solved_all.any():
        args = {**args, 'efc_active': args['efc_active'] & ~solved_all}
    return args, impulse, kept


def _keep(cache, args, solved, saved):
    """History of the mixed rows with the rows a family solved keyed and valid, holding its impulses."""
    return cache._replace(
        efc_type=np.where(solved, args['efc_type'], cache.efc_type),
        efc_id=np.where(solved, args['efc_id'], cache.efc_id),
        direction=np.where(solved, args['direction'], cache.direction),
        valid=cache.valid | solved,
        impulse=np.where(solved, saved, cache.impulse).astype(cache.impulse.dtype))


def _inserts(state, delta, impulse, inverse, inserts):
    """Run the inserted rows after the mixed scan, in order; return their generalized impulse and state.

    Each hook gets the velocity after the free step and the impulses so far (E,V) and the dense
    generalized inverse mass (E,V,V); it returns its generalized impulse (E,V) and the state fields
    it writes. The next hook sees the velocity with that impulse applied.
    """
    model, data = state.model, state.data
    total = np.zeros_like(impulse)
    updates = {}
    for insert in inserts:
        velocity = data.qvel + delta + solve_m.solve(model, data.qLD, data.qLDiagInv, impulse + total)
        taken, extra = insert(state, velocity, inverse)
        total += taken
        updates.update(extra)
    return total, updates


def run(model, data, *, contact=None, warmstart=None, solve=None, rows=(), inserts=()):
    """Target J v + dt aref from v + dt a_smooth; zero rounds commit only projected seeds.

    Mixed keys use type, object and component/side; rigid keys use the original
    candidate. Only the preceding frame participates, including empty frames.
    The keyword hooks replace a part of the solve (``contact``, ``warmstart``), the whole solve
    (``solve``), solve row families of the mixed rows (``rows``) or add rows after the mixed scan
    (``inserts``); their defaults compute the solve unchanged.

    When the batch has ``efc_force`` (the solve's binding commits it), it gets the
    row forces of the step, impulse / dt: the mixed rows from the mixed scan (the rows a row family
    solves from the impulses it keeps), the contact rows from the rigid contact step in the row
    encoding of the model's cone (``IterativeStepState.efc_force``). A ``solve`` hook leaves every
    row at zero.
    """
    state = _state(model, data)
    if not np.isfinite(state.dt) or state.dt <= 0:
        raise ValueError('expected positive finite PGS timestep')
    updates = {name: np.zeros_like(getattr(data, name)) for name in HISTORY}
    updates['pgs_timestep'].fill(state.dt)
    row_forces = hasattr(data, 'efc_force')       # not ``rows``: that names the row-family hooks
    if row_forces:
        updates['efc_force'] = np.zeros_like(data.efc_force)
    if solve is not None:
        impulse, extra = solve(state, state.dt * data.qacc_smooth)
        updates.update(extra)
        force = impulse / state.dt
        acceleration = data.qacc_smooth + solve_m.solve(model, data.qLD, data.qLDiagInv, force)
        return data.replace(qacc=acceleration, qfrc_constraint=force, **updates)
    if not data.efc_active.any() and not inserts:
        return data.replace(qacc=data.qacc_smooth.copy(), qfrc_constraint=np.zeros_like(data.qvel), **updates)

    history = _previous(model, data)
    delta = state.dt * data.qacc_smooth
    impulse = np.zeros_like(data.qvel)
    mixed_force = contact_force = None
    mixed = data.efc_active[:, state.mixed_rows].any()
    if mixed or inserts:
        basis = np.broadcast_to(np.eye(model.nv, dtype=data.dtype), (data.nenv, model.nv, model.nv))
        inverse = solve_m.solve(model, data.qLD, data.qLDiagInv, basis).swapaxes(1, 2)
    if mixed:
        args = state.mixed(inverse, model.opt.iterations, history)
        args['qvel'] += delta
        args, taken, kept = _row_families(state, args, rows)
        impulse += taken
        result = pgs_mixed_history(**args)
        impulse += np.einsum('erv,er->ev', args['efc_J'], result.impulse)
        cache = result.history
        row_impulse = result.impulse
        for solved, saved in kept:
            cache = _keep(cache, args, solved, saved)
            row_impulse = np.where(solved, saved, row_impulse)
        updates.update(zip(HISTORY[:6], cache, strict=True))
        mixed_force = row_impulse / state.dt
    if inserts:
        taken, extra = _inserts(state, delta, impulse, inverse, inserts)
        impulse += taken
        updates.update(extra)
    if state.valid.any():
        contact_impulse, cache, extra, components = _contact_impulse(state, delta, history, contact, warmstart)
        impulse += contact_impulse
        updates.update(zip(HISTORY[6:], cache, strict=True))
        updates.update(extra)
        contact_force = components / state.dt
    if row_forces:
        updates['efc_force'] = state.efc_force(mixed=mixed_force, contacts=contact_force)

    force = impulse / state.dt
    acceleration = data.qacc_smooth + solve_m.solve(model, data.qLD, data.qLDiagInv, force)
    return data.replace(qacc=acceleration, qfrc_constraint=force, **updates)
