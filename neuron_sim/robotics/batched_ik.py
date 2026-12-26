"""Batched inverse kinematics: damped least squares over every environment at once.

``inverse_kinematics`` moves the hinge and slide joints of an entity so that chosen links reach world-frame
targets, in all selected environments together. Each link can have a position target (a point fixed in the
link reaches a world point), an orientation target (the link frame reaches a world orientation), or both.

What runs where
    Every iteration needs the world pose and the point Jacobians of the target links at the current joint
    positions. They come from the engine's ``kinematics``, ``com_pos`` (and ``tendon`` when the model has
    tendon armature) and ``dynamics_query`` operators:

    * ``device="cpu"``: their NumPy reference, on the host, in float64;
    * ``device="simulator"``: their NKI kernels in the NKI simulator, on host frames, in float32;
    * ``device="trainium"``: the NeuronCore that holds the simulation. The candidate joint positions are written
      to the simulation, a forward pass computes the link poses and the resident dynamics query the Jacobians.
      The state (``qpos``, ``qvel``, ``act``, ``ctrl``, ...) is saved before and restored after, and a last
      forward pass recomputes the derived fields (body poses, contacts, sensor values, forces) from it. So
      the state ends as it started, but derived fields read right after a step hold forward-pass values, not
      the values of that step. A simulation that keeps several environments per partition
      (``envs_per_partition`` above 1) or is split across several cores is refused before anything changes;
      use ``device="cpu"`` or ``"simulator"`` there.

    The update itself is a small damped least-squares system per environment. It is solved on the host in
    float64, factored by Cholesky with the NumPy form of the ``chol`` primitive.

Algorithm
    With ``e`` the weighted pose error of the targeted rows (``m`` of them, 3 per position target and 3 per
    orientation target) and ``J`` their Jacobian over the ``k`` selected dofs, each step is

        ``dq = J^T (J J^T + damping^2 I)^-1 e``   when ``m <= k``,
        ``dq = (J^T J + damping^2 I)^-1 J^T e``   otherwise,

    scaled by ``step_size``; a step longer than ``max_step`` (Euclidean norm over the dofs) is shortened to
    ``max_step``, and limited joints are clamped to their range. An environment stops moving once its error is
    at most ``tol``; the loop stops when every environment has. Each environment returns the best joint
    positions it visited (the lowest error), not necessarily the last.

Units
    Positions in metres, angles in radians, quaternions ``(w, x, y, z)``. Targets are in the world frame.
"""

from typing import NamedTuple

import numpy as np

from neuron_sim.ops.operator import Operator
from neuron_sim.primitives.chol import reference as _chol
from neuron_sim.primitives.vector_math import reference as _vm
from neuron_sim.sim import device_code

OPERATOR = Operator(
    name="batched_ik",
    summary="Solve inverse kinematics for link targets in every environment at once by damped least squares.",
    reference=(),
    kernel=(),
    static=(),
    host=("IKResult", "pose_error", "inverse_kinematics"),
    device_entry=None,
    status="reference",
    internal=False,
    pattern="host",
)


class IKResult(NamedTuple):
    """The answer of :func:`inverse_kinematics`, one row per selected environment.

    Attributes
    ----------
    qpos : numpy.ndarray
        ``(n, entity.n_qpos)`` in the simulation dtype: the entity's ``qpos`` columns (the order of
        ``Entity.get_qpos``) at the best joint positions found. Columns of dofs that were not selected keep their
        starting values.
    error : numpy.ndarray
        ``(n,)``: the largest over the links of ``sqrt(pos_error**2 + rot_error**2)``.
    pos_error : numpy.ndarray
        ``(n, L)`` metres: distance from each link point to its position target; 0 where a link has none.
    rot_error : numpy.ndarray
        ``(n, L)`` radians: angle from each link orientation to its orientation target; 0 where a link has none.
    converged : numpy.ndarray
        ``(n,)`` bool: ``error <= tol``.

        An environment whose starting entity ``qpos`` is not finite (a diverged environment) is left out of
        the solve, on every device: its ``qpos`` row is the starting one, its errors are NaN and ``converged``
        is false. ``apply=True`` writes only the solved environments.
    iterations : int
        Number of update steps taken (the loop stops early when every environment has converged).
    """

    qpos: np.ndarray
    error: np.ndarray
    pos_error: np.ndarray
    rot_error: np.ndarray
    converged: np.ndarray
    iterations: int


def pose_error(pos, quat, target_pos=None, target_quat=None) -> np.ndarray:
    """Return the world-frame error that takes a pose to its target.

    Parameters
    ----------
    pos : array-like
        ``(..., 3)`` current positions.
    quat : array-like
        ``(..., 4)`` current orientations ``(w, x, y, z)``; normalised here (a zero quaternion counts as the
        identity).
    target_pos : array-like, optional
        ``(..., 3)`` target positions, broadcast against ``pos``. A row of NaN means "no position target" for
        that pose.
    target_quat : array-like, optional
        ``(..., 4)`` target orientations, normalised here, broadcast against ``quat``. A row of NaN means "no
        orientation target" for that pose.

    Returns
    -------
    numpy.ndarray
        ``(..., 6)`` float64: ``[target_pos - pos, rotation vector of target_quat * conj(quat)]``. The rotation
        vector is world-frame, along the shortest rotation, so its length is at most ``pi``; a quaternion and
        its negative give the same error. Parts without a target are zero.

    Raises
    ------
    ShapeError
        A last axis has the wrong length, or the shapes do not broadcast.
    InvalidArgumentError
        A target row mixes NaN and numbers, holds an infinity, or a target quaternion is zero.
    """
    from neuron_sim.errors import ShapeError

    pos = _last_axis(pos, 3, "pos")
    quat = _last_axis(quat, 4, "quat")
    shapes = [pos.shape[:-1], quat.shape[:-1]]
    if target_pos is not None:
        target_pos = _last_axis(target_pos, 3, "target_pos")
        shapes.append(target_pos.shape[:-1])
    if target_quat is not None:
        target_quat = _last_axis(target_quat, 4, "target_quat")
        shapes.append(target_quat.shape[:-1])
    try:
        shape = np.broadcast_shapes(*shapes)
    except ValueError:
        raise ShapeError("pose_error: the leading shapes of " + ", ".join(str(item) for item in shapes)
                         + " do not broadcast") from None
    result = np.zeros((*shape, 6))
    if target_pos is not None:
        has = _target_rows(target_pos, "target_pos")
        result[..., :3] = np.where(has[..., None], target_pos, pos) - pos
    if target_quat is not None:
        has = _target_rows(target_quat, "target_quat")
        target = _unit_targets(target_quat, has, "target_quat")
        delta = _vm.quat_mul(target, _vm.quat_inv(_unit(quat)))
        axis, angle = _vm.quat_to_axis_angle(delta)
        result[..., 3:] = np.where(has[..., None], axis * angle[..., None], 0.0)
    return result


def inverse_kinematics(entity, link, pos=None, quat=None, *, local_pos=None, dofs=None, env_ids=None,
                       init_qpos=None, iters=100, tol=1e-4, damping=1e-2, step_size=1.0, max_step=0.5,
                       pos_weight=1.0, rot_weight=1.0, respect_limits=True, apply=False, device=None) -> IKResult:
    """Find joint positions that bring links of an entity to world-frame targets, in every environment.

    Parameters
    ----------
    entity : Entity
        A bound entity handle (``sim.entity(name)`` or a handle of a built scene).
    link : str, int or sequence of them
        The target link, or ``L`` links for a multi-link target: names (with or without the entity prefix) or
        entity-local link indices.
    pos : array-like, optional
        Position targets: ``(3,)`` (the same for every link and environment), ``(L, 3)`` or ``(n, L, 3)``; when
        ``link`` is one name or index, also ``(n, 3)`` (one target per environment). A row of NaN leaves that
        link without a position target.
    quat : array-like, optional
        Orientation targets ``(w, x, y, z)``: ``(4,)``, ``(L, 4)`` or ``(n, L, 4)``; for one link also
        ``(n, 4)``. Normalised here. A row of NaN leaves that link without an orientation target. At least one
        of ``pos`` and ``quat`` is needed.
    local_pos : array-like, optional
        ``(3,)`` or ``(L, 3)``: the point in each link frame that should reach ``pos``; default the link origin.
    dofs : str, int or sequence of them, optional
        The dofs the solver may move, as ``Entity.dofs`` takes them; default every hinge and slide dof of the
        entity. Other joints keep their positions.
    env_ids : sequence of int, optional
        Environments to solve, in the order of the result rows; all by default. On ``"trainium"`` an
        environment may appear only once per call.
    init_qpos : array-like, optional
        Starting point: ``(entity.n_qpos,)`` or ``(n, entity.n_qpos)`` in the order of ``Entity.get_qpos``;
        default the current ``qpos``.
    iters : int, optional
        Largest number of update steps (default 100).
    tol : float, optional
        Convergence threshold on ``IKResult.error`` (metres and radians; default ``1e-4``).
    damping : float, optional
        Damping of the least-squares step (default ``1e-2``); larger values give shorter, steadier steps near
        singular poses.
    step_size : float, optional
        Factor on each step (default 1).
    max_step : float or None, optional
        Longest step, as the Euclidean norm of the joint change (default 0.5); ``None`` for no limit.
    pos_weight, rot_weight : float, optional
        Weights of the position rows (per metre) and the orientation rows (per radian) in the solve
        (default 1). The reported errors are not weighted.
    respect_limits : bool, optional
        Clamp limited joints to their range after every step (default ``True``); the start is clamped too.
    apply : bool, optional
        Write the answer to the simulation (``entity.set_qpos(..., zero_velocity=True)``, then
        ``sim.forward()``). By default the state is left unchanged; on ``"trainium"`` the derived fields are
        recomputed by a forward pass (see "What runs where" in the module notes).
    device : str, optional
        Where kinematics and Jacobians run: ``None`` (the simulation's device), ``"cpu"`` (any simulation),
        ``"simulator"`` (any float32 simulation) or ``"trainium"`` (a simulation on trainium with one
        environment per partition).

    Returns
    -------
    IKResult
        The best joint positions per environment, their errors and whether each converged.

    Raises
    ------
    NotBuiltError
        The handle is not bound.
    InvalidArgumentError
        Neither ``pos`` nor ``quat`` is given, every target row is NaN, a target quaternion is zero, a value is
        not finite, a setting is out of range, or ``env_ids`` repeats an environment on ``"trainium"``. Raised
        before anything changes.
    InvalidTypeError
        ``entity`` is not a rigid Entity (a deformable handle, a Scene or a name is refused), or ``iters`` is
        not an integer.
    ShapeError
        A target, ``local_pos`` or ``init_qpos`` has the wrong shape.
    ControlError
        A selected dof belongs to a ball or free joint, or no hinge or slide dof is selected.
    UnknownNameError, OutOfRangeError
        A link or dof name or index is not the entity's, or an environment id is out of range.
    DeviceError
        Unknown device, ``"simulator"`` on a float64 simulation, or ``"trainium"`` on a simulation that is not
        on trainium, keeps several environments per partition or is split across several cores. Raised
        before anything changes.

    Notes
    -----
    The links of one call share their dofs: the solver moves the whole chain to satisfy every target together,
    in the least-squares sense when they conflict. A target out of reach ends with ``converged`` false and the
    closest pose found. Example::

        result = inverse_kinematics(arm, ["link4", "hand"], pos=[[0.2, 0.0, 0.5], [0.4, 0.1, 0.3]],
                                    quat=[[np.nan] * 4, [0.0, 1.0, 0.0, 0.0]])
    """
    from neuron_sim.entity import Entity
    from neuron_sim.errors import ControlError, InvalidArgumentError, InvalidTypeError

    if not isinstance(entity, Entity):
        raise InvalidTypeError(f"inverse_kinematics needs a rigid Entity (robot or object handle), got "
                               f"{type(entity).__name__}")
    sim = entity._need()
    code = _device(sim, device)
    if pos is None and quat is None:
        raise InvalidArgumentError("inverse_kinematics needs a position target (pos), an orientation target "
                                   "(quat) or both")
    bodies = entity._link_ids(link)
    count = int(bodies.size)
    if not count:
        raise InvalidArgumentError("inverse_kinematics needs at least one link")
    local = np.asarray(list(dict.fromkeys(int(d) for d in entity._position_dofs(dofs))), dtype=np.intp)
    if not local.size:
        raise ControlError(f"entity {entity.name!r}: no hinge or slide dof is selected, so inverse kinematics "
                           "has nothing to move")
    columns = entity._dof_qpos[local]
    velocity_columns = entity._dof_cols[local]
    lower, upper = _limits(entity, local)
    settings = _settings(iters, tol, damping, step_size, max_step, pos_weight, rot_weight)
    ids = sim._env_ids(env_ids, explain=True)
    n = int(ids.size)
    _once_per_call(code, ids)

    mask = np.zeros((n, count, 6), dtype=bool)
    target_pos = target_quat = None
    single = _single_link(link)
    if pos is not None:
        target_pos = _targets(pos, 3, n, count, "pos", single)
        mask[..., :3] = _target_rows(target_pos, "pos")[..., None]
    if quat is not None:
        target_quat = _targets(quat, 4, n, count, "quat", single)
        has = _target_rows(target_quat, "quat")
        target_quat = np.where(has[..., None], _unit_targets(target_quat, has, "quat"), np.nan)
        mask[..., 3:] = has[..., None]
    if n and not mask.any():
        raise InvalidArgumentError("every target row is NaN: there is nothing to reach")
    points = _local_points(local_pos, count)

    q = np.array(sim.read("qpos", env_ids=ids)["qpos"], dtype=np.float64)
    if init_qpos is not None:
        q[:, entity._qpos_cols] = _initial(init_qpos, n, entity._qpos_cols.size)
    # An environment whose starting entity qpos is not finite (a diverged environment) is left out of the solve
    # on every device: it keeps its starting qpos and reports a NaN error, not converged.
    good = np.isfinite(q[:, entity._qpos_cols]).all(axis=1)
    start = q[:, entity._qpos_cols].copy()
    if respect_limits:
        q[:, columns] = np.clip(q[:, columns], lower, upper)

    if not n:
        empty = np.zeros((0, count))
        return IKResult(np.zeros((0, entity._qpos_cols.size), dtype=sim.dtype), np.zeros(0), empty, empty.copy(),
                        np.zeros(0, dtype=bool), 0)

    qpos = start
    error = np.full(n, np.nan)
    pos_error = np.full((n, count), np.nan)
    rot_error = np.full((n, count), np.nan)
    iterations = 0
    if good.any():
        solve_ids = ids if good.all() else ids[good]
        solve_q = q if good.all() else q[good]

        def rows(value):
            return value if value is None or good.all() else value[good]

        problem = dict(columns=columns, velocity_columns=velocity_columns, lower=lower, upper=upper,
                       target_pos=rows(target_pos), target_quat=rows(target_quat), mask=rows(mask),
                       respect_limits=bool(respect_limits), **settings)
        if code == "trn":
            restore = _save(sim, solve_ids)
            try:
                best = _solve(lambda current: _resident_frames(sim, solve_ids, current, bodies, points), solve_q,
                              problem)
            finally:
                restore()
                sim.forward()
        else:
            mocap = sim.read("mocap_pos", "mocap_quat", env_ids=solve_ids)
            model = sim._model

            def evaluate(current):
                return _frames(model, code, current, mocap["mocap_pos"], mocap["mocap_quat"], bodies, points)

            best = _solve(evaluate, solve_q, problem)

        best_q, best_error, best_pos, best_rot, iterations = best
        qpos[good] = best_q[:, entity._qpos_cols]
        error[good] = best_error
        pos_error[good] = best_pos
        rot_error[good] = best_rot
    result = IKResult(qpos=qpos.astype(sim.dtype), error=error, pos_error=pos_error, rot_error=rot_error,
                      converged=error <= settings["tol"], iterations=iterations)
    if apply and good.any():
        entity.set_qpos(result.qpos[good], ids[good], zero_velocity=True)
        sim.forward()
    return result


# ---------------------------------------------------------------------------------------------- the solver


def _solve(evaluate, q, problem):
    """Run the damped least-squares loop from ``q`` (``(n, nq)`` float64, changed in place).

    ``evaluate(q)`` returns the link points ``(n, L, 3)``, link quaternions ``(n, L, 4)`` and the point and
    rotation Jacobians ``(n, L, 3, nv)``. Returns ``(best_q, error, pos_error, rot_error, steps)``.
    """
    n = q.shape[0]
    mask = problem["mask"]
    count = mask.shape[1]
    columns, velocity_columns = problem["columns"], problem["velocity_columns"]
    weights = np.asarray([problem["pos_weight"]] * 3 + [problem["rot_weight"]] * 3)
    rows = mask.reshape(n, 6 * count)
    keep = rows.any(axis=0)
    row_weight = (mask * weights).reshape(n, 6 * count)[:, keep]

    best_q = q.copy()
    best_error = np.full(n, np.inf)
    best_pos = np.zeros((n, count))
    best_rot = np.zeros((n, count))
    steps = 0
    for iteration in range(problem["iters"] + 1):
        points, quats, jacp, jacr = evaluate(q)
        error6 = pose_error(points, quats, problem["target_pos"], problem["target_quat"])
        pos_error = np.linalg.norm(error6[..., :3], axis=-1)
        rot_error = np.linalg.norm(error6[..., 3:], axis=-1)
        error = np.sqrt(pos_error ** 2 + rot_error ** 2).max(axis=1)
        better = (error < best_error) | (iteration == 0)
        best_q[better] = q[better]
        best_error[better] = error[better]
        best_pos[better] = pos_error[better]
        best_rot[better] = rot_error[better]
        active = ~(best_error <= problem["tol"])
        if iteration == problem["iters"] or not active.any():
            break
        jacobian = np.concatenate((jacp[..., velocity_columns], jacr[..., velocity_columns]), axis=2)
        jacobian = jacobian.reshape(n, 6 * count, -1)[:, keep] * row_weight[..., None]
        residual = error6.reshape(n, 6 * count)[:, keep] * row_weight
        step = np.zeros((n, columns.size))
        step[active] = _damped_step(jacobian[active], residual[active], problem["damping"])
        step *= problem["step_size"]
        if problem["max_step"] is not None:
            length = np.linalg.norm(step, axis=1)
            long = length > problem["max_step"]
            step[long] *= (problem["max_step"] / length[long])[:, None]
        q[:, columns] += step
        if problem["respect_limits"]:
            q[:, columns] = np.clip(q[:, columns], problem["lower"], problem["upper"])
        steps += 1
    return best_q, best_error, best_pos, best_rot, steps


def _damped_step(jacobian, residual, damping):
    """Damped least-squares step for a batch: ``jacobian`` ``(b, m, k)``, ``residual`` ``(b, m)`` -> ``(b, k)``.

    Solves the smaller of the two normal forms with the Cholesky reference of the ``chol`` primitive.
    """
    jacobian = np.ascontiguousarray(jacobian, dtype=np.float64)
    residual = np.ascontiguousarray(residual, dtype=np.float64)
    m, k = jacobian.shape[1:]
    regular = damping * damping
    if m <= k:
        matrix = jacobian @ jacobian.transpose(0, 2, 1) + regular * np.eye(m)
        factor, _ = _chol.factor(matrix)
        return np.einsum("bmk,bm->bk", jacobian, _chol.solve(factor, residual))
    matrix = jacobian.transpose(0, 2, 1) @ jacobian + regular * np.eye(k)
    factor, _ = _chol.factor(matrix)
    return _chol.solve(factor, np.einsum("bmk,bm->bk", jacobian, residual))


# ------------------------------------------------------------------------------- link frames and Jacobians


def _frames(model, code, q, mocap_pos, mocap_quat, bodies, local_pos):
    """Link points, quaternions and Jacobians from host frames (devices ``"reference"`` and ``"sim"``).

    One frame row per (environment, link) pair, as ``dynamics_query.host.query`` builds them: the state rows
    are repeated ``L`` times. The kinematics, COM and (with tendon armature) tendon stages run first; the world
    points are then placed in the frame and the dynamics-query stage computes the Jacobians. Nothing of the
    simulation is changed.
    """
    from neuron_sim.rigid.core.dynamics_query.static import DERIVED, STATE, Frame
    from neuron_sim.runtime import layout

    n, count = q.shape[0], bodies.size
    rows = n * count
    dtype = np.dtype(np.float32 if code == "sim" else np.float64)
    model = model.cast(dtype)
    width = model.nv
    state = {"qpos": q, "mocap_pos": mocap_pos, "mocap_quat": mocap_quat,
             "qvel": np.zeros((n, width))}
    fields = {name: np.repeat(np.asarray(state[name], dtype=dtype), count, axis=0) for name in STATE}
    specs = layout.table(model)
    kinds = {"real": dtype, "int": np.dtype(np.int32), "bool": np.dtype(np.bool_)}
    for name in DERIVED:
        spec = specs[name]
        tail = layout.field_shapes(spec, model)[0]
        fields[name] = np.broadcast_to(np.zeros((), kinds[spec.kind]), (rows, *tail))
    body_ids = np.tile(bodies, n).astype(np.int32)
    fields["points"] = np.zeros((rows, 3), dtype)
    fields["body_ids"] = body_ids
    for name, tail in (("jacp", (width, 3)), ("jacr", (width, 3)), ("mass", (width, width)),
                       ("gravity", (width,)), ("coriolis", (width,))):
        fields[name] = np.broadcast_to(np.zeros((), dtype), (rows, *tail))
    frame = Frame(rows, dtype, **fields)

    if code == "reference":
        from neuron_sim.rigid.core.com_pos import reference as com_pos
        from neuron_sim.rigid.core.dynamics_query import reference as dynamics_query
        from neuron_sim.rigid.core.kinematics import reference as kinematics
        from neuron_sim.rigid.tendons.tendon import reference as tendon

        def execute(stage, current):
            return stage.run(model, current)
    else:
        from neuron_sim.rigid.core.com_pos import kernel as com_pos
        from neuron_sim.rigid.core.dynamics_query import kernel as dynamics_query
        from neuron_sim.rigid.core.kinematics import kernel as kinematics
        from neuron_sim.rigid.tendons.tendon import kernel as tendon

        def execute(stage, current):
            return stage.build(model).simulate(current)

    frame = execute(kinematics, frame)
    frame = execute(com_pos, frame)
    if np.any(model.tendon_armature):
        frame = execute(tendon, frame)
    index = np.arange(rows)
    xpos = np.asarray(frame.xpos, dtype=np.float64)[index, body_ids]
    xquat = np.asarray(frame.xquat, dtype=np.float64)[index, body_ids]
    xmat = np.asarray(frame.xmat, dtype=np.float64).reshape(rows, -1, 3, 3)[index, body_ids]
    points = xpos + np.einsum("rij,rj->ri", xmat, np.tile(local_pos, (n, 1)))
    frame = execute(dynamics_query, frame.replace(points=points.astype(dtype)))
    jacp = np.asarray(frame.jacp, dtype=np.float64).swapaxes(1, 2)
    jacr = np.asarray(frame.jacr, dtype=np.float64).swapaxes(1, 2)
    return (points.reshape(n, count, 3), xquat.reshape(n, count, 4), jacp.reshape(n, count, 3, width),
            jacr.reshape(n, count, 3, width))


def _resident_frames(sim, ids, q, bodies, local_pos):
    """Link points, quaternions and Jacobians on trainium: write ``q``, forward, then the resident query.

    Changes the simulation (its ``qpos`` rows of ``ids`` and every kinematic field); the caller restores it.
    """
    from neuron_sim.rigid.core.dynamics_query import host as dynamics_query

    n, count = q.shape[0], bodies.size
    width = sim._model.nv
    sim.write(qpos=np.ascontiguousarray(q, dtype=sim.dtype), env_ids=ids)
    sim.forward()
    rows = sim.read("xpos", "xquat", "xmat", env_ids=ids)
    xpos = np.asarray(rows["xpos"], dtype=np.float64)[:, bodies]
    xquat = np.asarray(rows["xquat"], dtype=np.float64)[:, bodies]
    xmat = np.asarray(rows["xmat"], dtype=np.float64).reshape(n, -1, 3, 3)[:, bodies]
    points = xpos + np.einsum("nlij,lj->nli", xmat, local_pos)
    answer = dynamics_query.query(sim._model, sim._data, np.tile(bodies, n), points.reshape(n * count, 3),
                                  env_ids=np.repeat(ids, count), device="trn")
    jacp = np.asarray(answer.jacp, dtype=np.float64).reshape(n, count, 3, width)
    jacr = np.asarray(answer.jacr, dtype=np.float64).reshape(n, count, 3, width)
    return points, xquat, jacp, jacr


def _save(sim, ids):
    """Save what the trainium solve changes; return a function that puts it back.

    The whole state when it can be saved; otherwise the rows of every writable field of ``ids``.
    """
    from neuron_sim.errors import StateError

    try:
        snapshot = sim.get_state()
    except StateError:
        readable = set(sim.fields())
        names = [name for name in sim.writable_fields() if name in readable]
        saved = sim.read(*names, env_ids=ids)
        return lambda: sim.write(env_ids=ids, **saved)
    return lambda: sim.set_state(snapshot)


# ---------------------------------------------------------------------------------------------- arguments


def _device(sim, device):
    """The internal code of the device the kinematics run on, checked against the simulation."""
    from neuron_sim.errors import DeviceError

    code = sim._device if device is None else device_code(device)
    if code == "sim" and sim.dtype != np.dtype(np.float32):
        raise DeviceError('inverse kinematics on device "simulator" needs a float32 simulation; use device="cpu"')
    if code == "trn" and sim._device != "trn":
        raise DeviceError(f'inverse kinematics on device "trainium" needs a simulation on trainium; this one is '
                          f'on "{sim.device}". Use device="cpu" or "simulator"')
    group = getattr(sim._data, "envs_per_partition", 1)
    if code == "trn" and group > 1:
        raise DeviceError(f'inverse kinematics on device "trainium" needs one environment per partition; this '
                          f'simulation keeps {group} (envs_per_partition). Use device="cpu" or "simulator"')
    shards = getattr(sim._data, "shards", ())
    if code == "trn" and shards:
        raise DeviceError(f'inverse kinematics on device "trainium" needs a simulation on one core; this one is '
                          f'split across {len(shards)} cores. Use device="cpu" or "simulator"')
    return code


def _once_per_call(code, ids):
    """Refuse repeated environment ids on trainium, where each id holds one ``qpos`` row of the simulation."""
    from neuron_sim.errors import InvalidArgumentError

    if code == "trn" and np.unique(ids).size != np.size(ids):
        raise InvalidArgumentError('env_ids repeats an environment; on device "trainium" each environment can be '
                                   'solved once per call (use device="cpu" or split the call)')


def _settings(iters, tol, damping, step_size, max_step, pos_weight, rot_weight):
    """The loop settings, checked; ``InvalidTypeError`` or ``InvalidArgumentError`` otherwise."""
    from numbers import Integral

    from neuron_sim.errors import InvalidArgumentError, InvalidTypeError

    if isinstance(iters, (bool, np.bool_)) or not isinstance(iters, Integral):
        raise InvalidTypeError(f"iters must be an integer, got {iters!r}")
    if iters < 0:
        raise InvalidArgumentError(f"iters must be nonnegative, got {iters}")

    def number(value, name, *, positive):
        try:
            value = float(value)
        except (TypeError, ValueError):
            raise InvalidTypeError(f"{name} must be a number, got {value!r}") from None
        if not np.isfinite(value) or value < 0 or (positive and value == 0):
            raise InvalidArgumentError(f"{name} must be finite and {'positive' if positive else 'nonnegative'}, "
                                       f"got {value}")
        return value

    return dict(iters=int(iters), tol=number(tol, "tol", positive=False),
                damping=number(damping, "damping", positive=False),
                step_size=number(step_size, "step_size", positive=True),
                max_step=None if max_step is None else number(max_step, "max_step", positive=True),
                pos_weight=number(pos_weight, "pos_weight", positive=True),
                rot_weight=number(rot_weight, "rot_weight", positive=True))


def _limits(entity, local):
    """Lower and upper bounds of the selected dofs: the joint range when limited, else infinite."""
    lower = np.full(local.size, -np.inf)
    upper = np.full(local.size, np.inf)
    for index, dof in enumerate(local):
        span = entity._joint_infos[entity._dof_joint[int(dof)]].range
        if span is not None:
            lower[index], upper[index] = span
    return lower, upper


def _single_link(link):
    """Whether ``link`` names one link (a name or an integer index) rather than a sequence of links."""
    from numbers import Integral

    return isinstance(link, str) or (isinstance(link, Integral) and not isinstance(link, (bool, np.bool_)))


def _targets(value, width, n, count, what, single=False):
    """A target array as ``(n, L, width)`` float64.

    Accepts ``(width,)``, ``(L, width)`` or ``(n, L, width)``; for a single link (``single``) also
    ``(n, width)``, one target per environment.
    """
    from neuron_sim.errors import ShapeError

    array = np.asarray(value, dtype=np.float64)
    if single and array.shape == (n, width):
        array = array[:, None, :]
    expected = {1: (width,), 2: (count, width), 3: (n, count, width)}.get(array.ndim)
    if expected is None or array.shape != expected:
        shapes = f"({width},), ({count}, {width}), " + (f"({n}, {width}) " if single else "")
        raise ShapeError(f"{what} must have shape {shapes}or ({n}, {count}, {width}) for {count} link(s) and "
                         f"{n} environment(s), got {array.shape}")
    return np.array(np.broadcast_to(array, (n, count, width)))


def _target_rows(values, what):
    """Which rows of a target array hold a target: finite rows do, all-NaN rows do not; nothing else is valid."""
    from neuron_sim.errors import InvalidArgumentError

    finite = np.isfinite(values)
    has = finite.all(axis=-1)
    if not np.all(has | np.isnan(values).all(axis=-1)):
        raise InvalidArgumentError(f"every row of {what} must be finite (a target) or all NaN (no target)")
    return has


def _unit_targets(values, has, what):
    """Target quaternions normalised; rows without a target become the identity. A zero target is an error."""
    from neuron_sim.errors import InvalidArgumentError

    identity = np.zeros(4)
    identity[0] = 1.0
    values = np.where(has[..., None], values, identity)
    norm = np.linalg.norm(values, axis=-1)
    if np.any(norm == 0):
        raise InvalidArgumentError(f"{what} must not hold a zero quaternion")
    return values / norm[..., None]


def _unit(quat):
    """Unit quaternions along the last axis; a zero quaternion becomes the identity."""
    norm = np.linalg.norm(quat, axis=-1, keepdims=True)
    identity = np.zeros(quat.shape[-1])
    identity[0] = 1.0
    return np.where(norm > 0, quat / np.where(norm > 0, norm, 1.0), identity)


def _last_axis(value, width, what):
    """``value`` as float64 with a last axis of length ``width``; ``ShapeError`` otherwise."""
    from neuron_sim.errors import ShapeError

    array = np.asarray(value, dtype=np.float64)
    if array.ndim < 1 or array.shape[-1] != width:
        raise ShapeError(f"{what} must have a last axis of length {width}, got shape {array.shape}")
    return array


def _local_points(local_pos, count):
    """``local_pos`` as ``(L, 3)`` float64 (zeros by default)."""
    from neuron_sim.errors import InvalidArgumentError, ShapeError

    if local_pos is None:
        return np.zeros((count, 3))
    array = np.asarray(local_pos, dtype=np.float64)
    if array.shape not in ((3,), (count, 3)):
        raise ShapeError(f"local_pos must have shape (3,) or ({count}, 3), got {array.shape}")
    if not np.isfinite(array).all():
        raise InvalidArgumentError("local_pos must be finite")
    return np.array(np.broadcast_to(array, (count, 3)))


def _initial(init_qpos, n, width):
    """``init_qpos`` as ``(n, width)`` float64; ``ShapeError`` or ``InvalidArgumentError`` otherwise."""
    from neuron_sim.errors import InvalidArgumentError, ShapeError

    array = np.asarray(init_qpos, dtype=np.float64)
    if array.shape not in ((width,), (n, width)):
        raise ShapeError(f"init_qpos must have shape ({width},) or ({n}, {width}), got {array.shape}")
    if not np.isfinite(array).all():
        raise InvalidArgumentError("init_qpos must be finite")
    return np.broadcast_to(array, (n, width))
