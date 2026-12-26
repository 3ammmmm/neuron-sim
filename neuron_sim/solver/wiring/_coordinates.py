"""Coordinate tables shared by the solver glue: free-joint bodies, scalar joints, blocks of the inverse mass."""

import numpy as np

from neuron_sim.rigid.core.solve_m import reference as solve_m
from neuron_sim.types import JointType


def free_bodies(model, name, *, rigid=False):
    """Return ``(body, qpos address, dof address)`` per joint of a model whose joints are all free.

    With ``rigid`` every other body is fixed to the world, so each moving body is one free body.
    """
    kinds = np.asarray(model.jnt_type)
    if not len(kinds) or np.any(kinds != JointType.FREE):
        raise ValueError(f'{name}: needs a model whose joints are all free joints')
    bodies = np.asarray(model.jnt_bodyid)
    if rigid:
        weld = np.asarray(model.body_weldid)
        other = np.flatnonzero((weld != 0) & (weld != np.arange(len(weld))))
        if len(other):
            raise ValueError(f'{name}: bodies {other.tolist()} are fixed to a free body; '
                             'every moving body must have its own free joint')
    return bodies, np.asarray(model.jnt_qposadr), np.asarray(model.jnt_dofadr)


def scalar_joints(model, joints, name):
    """Return ``(qpos address, dof address)`` of hinge and slide joints; refuse other joints."""
    joints = np.asarray(joints)
    if joints.ndim != 1 or (joints.size and joints.dtype.kind not in 'iu'):
        raise ValueError(f'{name}: expected a one-dimensional sequence of joint ids')
    if np.any((joints < 0) | (joints >= model.njnt)):
        raise ValueError(f'{name}: joint id out of range')
    kinds = np.asarray(model.jnt_type)[joints]
    wrong = joints[(kinds != JointType.HINGE) & (kinds != JointType.SLIDE)]
    if len(wrong):
        raise ValueError(f'{name}: joints {wrong.tolist()} are not hinge or slide joints')
    return np.asarray(model.jnt_qposadr)[joints], np.asarray(model.jnt_dofadr)[joints]


def _host_factor(sim, rows, dtype):
    """``(qLD, qLDiagInv)`` of the environments ``rows`` from their current positions, on the host.

    The same chain a forward runs for the mass matrix (kinematics, the centre-of-mass pass of the
    step, per-environment body records included, tendon armature, composite inertia), then the
    sparse factor. Nothing is written to the simulation.
    """
    from types import SimpleNamespace

    from neuron_sim.primitives.support.static import mass_indices
    from neuron_sim.rigid.core.body_override_com_pos.static import body_records
    from neuron_sim.rigid.core.dynamics_query.host import query
    from neuron_sim.rigid.core.dynamics_query.static import DERIVED, STATE
    from neuron_sim.rigid.core.factor_m import reference as factor_m

    found = body_records(sim._model)
    names = (*STATE, *DERIVED, *(() if found is None else found[1]))
    fields = {name: np.asarray(value).astype(dtype, copy=False) if np.asarray(value).dtype.kind == 'f'
              else np.asarray(value) for name, value in sim._read(*names, env_ids=rows).items()}
    count = len(rows)
    frame = SimpleNamespace(dtype=np.dtype(dtype), nenv=count, **fields)
    dense = query(sim._model, frame, np.zeros(count, np.int32), np.zeros((count, 3), dtype)).mass
    lower_rows, lower_cols, _, _ = mass_indices(sim._model)
    return factor_m.factor(sim._model.cast(dtype), np.ascontiguousarray(dense[:, lower_rows, lower_cols]))


def unfactored_rows(model, qLDiagInv):
    """The environments whose factor is all zero: a fresh Sim or a row of ``sim.reset`` with no forward since.

    Their position-derived fields (lengths, moments, the mass factor) still hold the values of the reset,
    not of their current positions. A model with no DOFs has none.
    """
    if not model.nv:
        return np.zeros(0, np.intp)
    return np.flatnonzero(np.all(np.asarray(qLDiagInv) == 0, axis=1))


def host_transmission(sim, rows, dtype, name):
    """``(actuator_length, actuator_moment)`` of the environments ``rows`` from their current positions, on the host.

    The chain a forward runs before the transmission (kinematics, the centre-of-mass pass of the step with
    per-environment body records, tendons), then the actuator transmission. Nothing is written to the
    simulation. The shapes are the stored ones, ``(len(rows), nout)`` and ``(len(rows), nout, nv)``.
    """
    from neuron_sim.actuation.core.transmission import reference as transmission
    from neuron_sim.actuation.core.transmission.static import BINDING as TRANSMISSION
    from neuron_sim.rigid.core.body_override_com_pos import reference as body_override_com_pos
    from neuron_sim.rigid.core.body_override_com_pos.static import OVERRIDES
    from neuron_sim.rigid.core.body_override_com_pos.static import body_records
    from neuron_sim.rigid.core.com_pos import reference as com_pos
    from neuron_sim.rigid.core.dynamics_query.static import DERIVED, STATE
    from neuron_sim.rigid.core.kinematics import reference as kinematics
    from neuron_sim.rigid.tendons.tendon import reference as tendon
    from neuron_sim.types import make_data_class

    found = body_records(sim._model)
    records = () if found is None else tuple(found[1])
    columns = (*STATE, *DERIVED, *TRANSMISSION.writes)
    values = sim._read(*columns, *records, env_ids=rows)

    def real(value):
        value = np.asarray(value)
        return value.astype(dtype, copy=False) if value.dtype.kind == 'f' else value

    fields = {column: real(values[column]) for column in columns}
    if found is not None:
        fields.update({override: real(values[field]) for override, field in zip(OVERRIDES, records, strict=True)})
    frame_class = make_data_class(tuple(fields))
    model = sim._model.cast(dtype)
    frame = frame_class(nenv=len(rows), dtype=np.dtype(dtype), **fields)
    frame = kinematics.run(model, frame)
    if found is None:
        frame = com_pos.run(model, frame)
    else:
        frame = body_override_com_pos.run(model, frame, {override: getattr(frame, override) for override in OVERRIDES})
    if model.ntendon:
        frame = tendon.run(model, frame)
    frame = transmission.run(model, frame)
    length, moment = frame.actuator_length, frame.actuator_moment
    stored = values['actuator_length'].shape, values['actuator_moment'].shape
    if (length.shape, moment.shape) != stored:
        raise ValueError(f'{name}: the actuator transmission gives lengths {length.shape} and moments '
                         f'{moment.shape}, the simulation stores {stored[0]} and {stored[1]}; call sim.forward() '
                         'after a reset')
    return length.astype(dtype, copy=False), moment.astype(dtype, copy=False)


def _factored(model, qLD, qLDiagInv, name, sim):
    """``(qLD, qLDiagInv)`` with every environment factored.

    A fresh Sim and a row restored by ``sim.reset`` hold a zero factor until a forward or a step; with
    ``sim`` those rows are factored on the host from their current positions, the others keep their
    stored factor. A factor that is non-finite or not positive anywhere else is refused, naming its
    environments.
    """
    if not model.nv:
        return qLD, qLDiagInv
    missing = ~np.all(qLDiagInv > 0, axis=1)
    if not np.any(missing):
        return qLD, qLDiagInv
    zero = missing & np.all(qLDiagInv == 0, axis=1)
    broken = np.flatnonzero(missing & ~zero)
    if len(broken):
        raise ValueError(f'{name}: the factored mass matrix of environments {broken.tolist()} is not finite '
                         'and positive')
    if sim is None:
        raise ValueError(f'{name}: the mass matrix of environments {np.flatnonzero(zero).tolist()} is not '
                         'factored; call sim.forward() after a reset')
    rows = np.flatnonzero(zero)
    factor, inverse = _host_factor(sim, rows, qLD.dtype)
    bad = rows[~np.all(np.isfinite(factor), axis=1) | ~np.all(inverse > 0, axis=1)]
    if len(bad):
        raise ValueError(f'{name}: the mass matrix of environments {bad.tolist()} at their current positions '
                         'is not finite and positive')
    qLD, qLDiagInv = qLD.copy(), qLDiagInv.copy()
    qLD[rows], qLDiagInv[rows] = factor.astype(qLD.dtype, copy=False), inverse.astype(qLDiagInv.dtype, copy=False)
    return qLD, qLDiagInv


def inverse_mass(model, qLD, qLDiagInv, dofs, name, sim=None):
    """Return the block ``(nenv, k, k)`` of ``M^-1`` on the DOFs ``dofs`` from the factored mass matrix.

    Entry ``[e, i, j]`` is ``(M^-1)[dofs[i], dofs[j]]`` of environment ``e`` at the positions the
    factor was computed for, with the coupling between the DOFs. An environment whose factor was
    never computed (a fresh Sim, or a row of ``sim.reset``, holds zeros until ``sim.forward()`` or a
    step) is factored on the host from its current positions when ``sim`` is given, and refused
    otherwise; a non-finite factor is refused naming its environments.
    """
    qLD, qLDiagInv = _factored(model, qLD, qLDiagInv, name, sim)
    dofs = np.asarray(dofs, np.intp)
    columns = np.zeros((len(qLD), len(dofs), model.nv), qLD.dtype)
    columns[:, np.arange(len(dofs)), dofs] = 1
    return solve_m.solve(model, qLD, qLDiagInv, columns)[..., dofs].swapaxes(-1, -2)


def inverse_mass_diagonal(model, qLD, qLDiagInv, dofs, name, sim=None):
    """Return the diagonal ``(nenv, k)`` of ``M^-1`` on the DOFs ``dofs`` (see ``inverse_mass``)."""
    return np.diagonal(inverse_mass(model, qLD, qLDiagInv, dofs, name, sim), axis1=-2, axis2=-1).copy()
