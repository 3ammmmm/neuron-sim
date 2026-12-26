"""Commit one already integrated TGS frame from assembled Data and the frame's free velocity.

The caller refreshes kinematics, COM velocities, contacts and constraint rows
before every call. The smooth kick enters before the sweeps (``free``); no rigid
integrator or history replay follows the joint/contact sweeps. Derived Data
fields remain the entry snapshot.
"""

import numpy as np

from neuron_sim.rigid.integrators.integrate_euler.static import integration_tables
from neuron_sim.runtime.layout_constraint import make_constraint_layout
from neuron_sim.solver.core.iterative_step_state import IterativeStepState
from neuron_sim.solver.tgs.tgs_integrated_solve.static import BINDING as BINDING
from neuron_sim.solver.tgs.tgs_integrated_solve.static import joint_groups
from neuron_sim.primitives.vector_math import reference as _math
from neuron_sim.primitives.support import reference as _support
from neuron_sim.solver.tgs.tgs_contact_joint.reference import tgs_contact_joint
from neuron_sim.types import ConstraintType, DynType


def _generalized(model, data, groups, exit_state, found=None):
    """qpos and qvel from the exit body motion; ``found`` holds the per-environment body records or None.

    ``found`` is ``IterativeStepState.records()``: its centre of mass in the body frame replaces the
    model's ``body_ipos``.
    """
    quat = exit_state.xquat
    spin = exit_state.cvel[..., :3]
    arm = _math.rotate(model.body_ipos if found is None else found[2], quat)
    origin = exit_state.xpos - arm
    velocity = exit_state.cvel[..., 3:] - np.cross(spin, arm)
    qpos, qvel = data.qpos.copy(), data.qvel.copy()
    free, slide = groups
    _, body, position, dof = free
    xyz = np.arange(3)
    qpos[:, position[:, None] + xyz] = origin[:, body]
    qpos[:, position[:, None] + 3 + np.arange(4)] = quat[:, body]
    qvel[:, dof[:, None] + xyz] = velocity[:, body]
    qvel[:, dof[:, None] + 3 + xyz] = _math.rotate(spin[:, body], _math.quat_inv(quat[:, body]))

    joint, child, position, dof = slide
    parent = model.body_parentid[child]
    basis = quat[:, parent]
    axis = _math.rotate(_math.rotate(model.jnt_axis[joint], model.body_quat[child]), basis)
    offset = origin[:, child] - origin[:, parent]
    travel = offset - _math.rotate(model.body_pos[child], basis)
    relative = velocity[:, child] - velocity[:, parent] - np.cross(spin[:, parent], offset)
    qpos[:, position] = model.qpos0[position] + np.sum(axis * travel, axis=-1)
    qvel[:, dof] = np.sum(axis * relative, axis=-1)
    return qpos, qvel


def _activation(model, data, dt):
    act = data.act.copy()
    for kind, limited, disabled, index, owner in integration_tables(model)[1]:
        if not disabled:
            scale = dt
            if kind == DynType.FILTEREXACT:
                tau = np.maximum(model.actuator_dynprm[owner, 0], data.dtype.type(1e-15))
                scale = tau * (1 - np.exp(-dt / tau))
            act[:, index] += scale * data.act_dot[:, index]
        if limited:
            act[:, index] = np.clip(act[:, index], *model.actuator_actrange[owner].T)
    return act


def _constraint_force(model, data, args, exit_state, dt, found=None):
    """Frame-average impulses at entry COM Jacobians, with the fixed inertia of the contact and joint sweeps.

    ``found`` is ``IterativeStepState.records()`` (per-environment mass and world inertia) or None for
    the model's.
    """
    bodies = np.flatnonzero(model.body_treeid >= 0)
    linear = exit_state.cvel[..., 3:] - args['linear']
    angular = exit_state.cvel[..., :3] - args['angular']
    if found is None:
        force = linear[:, bodies] * model.body_mass[bodies, None]
        basis = data.ximat[:, bodies]
        local = np.einsum('...ij,...i->...j', basis, angular[:, bodies])
        torque = np.einsum('...ij,...j->...i', basis, local * model.body_inertia[bodies])
    else:
        force = linear[:, bodies] * found[0][:, bodies, None]
        torque = np.einsum('...ij,...j->...i', found[1][:, bodies], angular[:, bodies])
    return _support.apply_ft(model, data, force, torque, data.xipos[:, bodies], bodies) / dt


def _row_forces(state, trace, dt):
    """efc_force of the frame from the sweeps' contact and slide-limit impulses (see ``solve``)."""
    contact = getattr(trace, 'contact_impulse', None)
    joint = getattr(trace, 'joint_impulse', None)
    contacts = joints = None
    if contact is not None:
        total = contact.sum(axis=2)
        contacts = np.zeros((*total.shape[:2], 6), total.dtype)
        contacts[..., :3] = total / dt
    if joint is not None and len(state.joint_rows):
        # signed impulse along the joint axis: positive at a lower limit, negative at an upper one
        side = state.direction[state.joint_rows].astype(joint.dtype)
        joints = side * joint.sum(axis=2) / dt
    return state.efc_force(contacts=contacts, joints=joints)


def solve(model, data, substeps=1, iterations=1, *, restitution=0, threshold=0, contact=None, tangential=None,
          seed=None, inserts=(), frictionloss=False, record=None, free=None):
    """Return (new Data, frame-local TGSExit). Only Data crosses frames.

    qacc is the generalized velocity difference per full step, not another
    integration input. efc_force holds the frame's row forces, impulse summed over
    the substeps / dt: the contact rows (normal and sliding friction, in the
    encoding of the model's cone; spin and rolling rows zero) and the slide-limit
    rows; other rows, and every row under a ``contact`` hook whose trace has no
    impulses, stay zero. The iteration counter counts complete sweeps across all
    substeps.

    The keyword hooks default to the solve above. ``contact(state, args, seed)`` replaces the
    joint and contact sweeps and returns (trace with post-substep ``xpos``, ``xquat``, ``linear``,
    ``angular``, state fields to commit). ``tangential(state, args)`` and ``seed(state, args)`` return
    (the hook of the same name of tgs_contact_joint, ``done``); ``done()`` of ``tangential`` and
    ``done(total)`` of ``seed``, with the frame's net contact impulses (env, slot, 3), return the state
    fields to commit. Each of ``inserts`` is called as ``insert(state, args)`` and returns (place, hook,
    done): the insert of tgs_contact_joint (place ``'entry'``, ``'sweep'`` or ``'exit'``) and ``done()``,
    which returns the state fields to commit.
    ``frictionloss=True`` admits DOF friction-loss rows, which an insert then solves; the sweeps
    leave them out. ``record(exit_state)`` receives the step's TGSExit and returns state fields to
    commit, so that the exit crosses the frame as declared state.
    ``free`` (env, nv) is the generalized velocity increment of the smooth forces over the frame
    (gravity, passive, actuator and applied forces: timestep * qacc_smooth); the body velocities the sweeps
    start from take it, and qacc stays the whole velocity difference per step; every form of the step passes it
    (the kernel and the resident plan built with ``free=True`` compute it on the device from ``qacc_smooth``).
    None: the entry velocities already hold it (the kernel and resident plan with ``free=False``).
    """
    state = IterativeStepState(model, data)
    model, dt = state.model, state.dt
    groups = joint_groups(model)
    admitted = len(state.joint_rows)
    if frictionloss:
        admitted += np.count_nonzero(make_constraint_layout(model).efc_type[state.mixed_rows]
                                     == ConstraintType.FRICTION_DOF)
    if len(state.mixed_rows) != admitted:
        raise NotImplementedError('TGS supports only contacts and slide limits')
    if contact is not None and inserts:
        raise ValueError('a contact hook replaces the sweeps that inserts run in')
    args = state.temporal(substeps, iterations, joints=True, restitution=restitution, threshold=threshold)
    if free is not None:
        # the COM twists of the free velocity: the smooth kick through the body Jacobians at the COM
        linear, angular = _support.jac(model, data, data.xipos, np.arange(model.nbody))
        args['angular'] += np.einsum('ebvi,ev->ebi', angular, free)
        args['linear'] += np.einsum('ebvi,ev->ebi', linear, free)
    updates = {}
    if contact is not None:
        trace, updates = contact(state, args, seed)
    else:
        hooks = {}
        if tangential is not None:
            hooks['tangential'], tangential_done = tangential(state, args)
        if seed is not None:
            hooks['seed'], seed_done = seed(state, args)
        entries = [insert(state, args) for insert in inserts]
        trace = tgs_contact_joint(**args, **hooks, inserts=tuple((place, hook) for place, hook, _ in entries))
        if tangential is not None:
            updates.update(tangential_done())
        if seed is not None:
            updates.update(seed_done(trace.contact_impulse.sum(axis=2)))
        for _, _, done in entries:
            updates.update(done())
    exit_state = state.temporal_exit(trace)
    if record is not None:
        updates.update(record(exit_state))
    found = state.records()
    efc_force = _row_forces(state, trace, dt)
    qpos, qvel = _generalized(model, data, groups, exit_state, found)
    qacc = (qvel - data.qvel) / dt
    result = data.replace(qpos=qpos, qvel=qvel, qacc=qacc, qacc_warmstart=qacc.copy(),
                          qfrc_constraint=_constraint_force(model, data, args, exit_state, dt, found),
                          efc_force=efc_force,
                          solver_niter=np.full_like(data.solver_niter, substeps * iterations),
                          act=_activation(model, data, dt), time=data.time + dt, **updates)
    return result, exit_state


def run(model, data, substeps=1, iterations=1, **options):
    """Standalone Data entry; do not append a second integration stage."""
    return solve(model, data, substeps, iterations, **options)[0]
