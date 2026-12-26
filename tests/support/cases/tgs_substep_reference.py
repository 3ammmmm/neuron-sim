"""Independent one-joint, one-contact TGS replay in constraint space."""

from types import SimpleNamespace

import mujoco
import numpy as np


def _rows(count, pair, arms, directions):
    rows = np.zeros((len(directions), count, 6))
    for body, arm, sign in zip(pair, arms, (-1, 1), strict=True):
        rows[:, body, :3] = sign * directions
        rows[:, body, 3:] = sign * np.cross(arm, directions)
    return rows.reshape(len(directions), -1)


def _project(response, free, bounds, friction, iterations):
    """Solve each block against all *other* current totals, not a mutated velocity."""
    total = np.zeros(4)
    changes = []
    tangent = response[2:, 2:]
    for _ in range(iterations):
        previous = total.copy()
        for index, (lower, upper) in enumerate(bounds):
            total[index] = 0
            if response[index, index] > 0:
                rhs = -free[index] - response[index] @ total
                total[index] = np.clip(rhs / response[index, index], lower, upper)
        if tangent[0, 0] > 0 and np.linalg.det(tangent) > 0:
            trial = np.linalg.solve(tangent, -free[2:] - response[2:, :2] @ total[:2])
            length = np.linalg.norm(trial)
            radius = friction * total[1]
            total[2:] = trial if length <= radius else trial * (radius / length)
        changes.append(total - previous)
    return total, np.stack(changes)


def _replay(scene, duration, substeps, iterations):
    position, quat = scene.xpos.copy(), scene.xquat.copy()
    count = len(position)
    velocity = np.column_stack((scene.linear, scene.angular)).ravel()
    inverse = np.zeros((count, 6, 6))
    inverse[:, :3, :3] = scene.inv_mass[:, None, None] * np.eye(3)
    inverse[:, 3:, 3:] = scene.inv_inertia
    closed = False
    history = []
    for step in range(substeps):
        rotation = np.empty((count, 3, 3))
        for matrix, orientation in zip(rotation, quat, strict=True):
            mujoco.mju_quat2Mat(matrix.ravel(), orientation)
        rows = np.zeros((4, 6 * count))
        arm = np.zeros((2, 3))
        points = np.zeros((2, 3))
        axis = np.zeros(3)
        gap = error = bias = goal = 0.
        active = False
        limits = (0., 0.)
        if scene.joint_valid:
            pair = scene.joint_body
            points = position[pair] + np.einsum('ijk,ik->ij', rotation[pair], scene.local_anchor)
            axis = rotation[pair[0]] @ scene.local_axis
            error = axis @ (points[1] - points[0]) - scene.target
            rows[:1] = _rows(count, pair, points[1] - position[pair], axis[None])
            active = scene.side * error <= 0
            if active:
                bias = -scene.beta * error / duration
                cap = scene.max_impulse
                limits = (0 if scene.side == 1 else -cap, 0 if scene.side == -1 else cap)
        if scene.valid:
            pair = scene.body
            arm = np.einsum('ijk,ik->ij', rotation[pair], scene.anchor)
            separation = (position[pair] + arm)[1] - (position[pair] + arm)[0]
            if step == 0:
                initial = separation
            gap = scene.gap0 + scene.frame[0] @ (separation - initial)
            rows[1:] = _rows(count, pair, arm, scene.frame)
        push = (inverse @ rows.T.reshape(count, 6, 4)).reshape(-1, 4)
        response = rows @ push
        free = rows @ velocity
        if scene.valid:
            goal = -gap / duration
            incoming = free[1]
            if not closed and response[1, 1] > 0 and incoming < 0 and incoming <= goal:
                closed = True
                if incoming < -scene.threshold and scene.restitution > 0:
                    goal = max(goal, -scene.restitution * incoming)
        free[:2] -= (bias, goal)
        total, delta = _project(response, free, (limits, (0, np.inf)), scene.friction, iterations)
        residual = free + response @ total
        velocity += push @ total
        linear, angular = np.split(velocity.reshape(count, 6), 2, axis=1)
        position = position + duration * linear
        for body, spin in enumerate(angular):
            if np.any(spin):
                mujoco.mju_quatIntegrate(quat[body], rotation[body].T @ spin, duration)
        history.append(dict(
            xpos=position, xquat=quat.copy(), linear=linear.copy(), angular=angular.copy(),
            arm=arm, gap=gap, normal_response=response[1, 1], tangent_response=response[2:, 2:],
            contact_target=goal, contact_active=total[1] > 0, contact_impulse=total[1:],
            contact_residual=residual[1:], joint_anchor=points, axis=axis, error=error,
            joint_response=response[0, 0], joint_active=active, joint_impulse=total[0],
            joint_residual=residual[0] if active else 0., delta=delta, push=push,
        ))
    return history


def tgs_substep_reference(time, *, timestep, substeps, iterations, **fields):
    """Replay explicit batched slot inputs in float64; time includes both boundaries.

    Body and slot histories follow ContactJointTrace. delta[env,step,sweep,:]
    uses joint, normal, tangent 1, tangent 2 order. push maps those impulses
    to interleaved world (linear, angular) changes. exit holds the full step.
    """
    if fields['valid'].shape != (len(time), 1) or fields['joint_valid'].shape != (len(time), 1):
        raise ValueError('expected one contact and one joint slot per environment')
    bodies = ('xpos', 'xquat', 'linear', 'angular', 'inv_mass', 'inv_inertia')
    duration = float(timestep) / substeps
    batch = []
    for env in range(len(time)):
        scene = SimpleNamespace()
        for name, array in fields.items():
            value = array[env] if name in bodies else array[env, 0]
            setattr(scene, name, value.astype(float) if array.dtype.kind == 'f' else value)
        batch.append(_replay(scene, duration, substeps, iterations))
    trace = {}
    for name in batch[0][0]:
        values = np.array([[entry[name] for entry in history] for history in batch])
        if name in bodies:
            values = values.swapaxes(1, 2)
        elif name not in ('delta', 'push'):
            values = values[:, None]
        trace[name] = values
    trace['time'] = np.asarray(time, float)[:, None] + np.linspace(0, float(timestep), substeps + 1)
    trace['exit'] = {name: trace[name][:, :, -1] for name in bodies[:4]}
    trace['exit']['time'] = trace['time'][:, -1]
    return SimpleNamespace(**trace)
