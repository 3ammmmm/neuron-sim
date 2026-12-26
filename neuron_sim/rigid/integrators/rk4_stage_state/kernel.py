"""Construct a single RK4 stage on caller-owned resident state and rate tiles."""

from neuron_sim.primitives.vector_math.kernel import emit_quat_integrate
from neuron_sim.types import JointType


def _advance(cx, dest, initial, rate, step):
    if rate.shape[1]:
        cx.issue('scale', dest, rate, step)
        cx.issue('add', dest, initial, dest)


def emit(cx, model, qpos, qvel, act, time, position_rate, qacc, act_dot, stage_step):
    """Return fresh (qpos, qvel, act, time) tiles; inputs are single-row views.

    Supply the step-start state, the selected (rotation-corrected) position
    rate and physical derivatives, and the static half or full timestep.
    All seven inputs remain live and unchanged across successive calls.
    """
    for tile, width in zip((qpos, qvel, act, time, position_rate, qacc, act_dot),
                           (model.nq, model.nv, model.na, 1, model.nv, model.nv, model.na), strict=True):
        if tile.shape != (1, width):
            raise ValueError(f'expected a single-row tile of width {width}, got {tile.shape}')
    step = float(stage_step)
    position, velocity, activation = (cx.temp(*field.shape) for field in (qpos, qvel, act))
    _advance(cx, velocity, qvel, qacc, step)
    _advance(cx, activation, act, act_dot, step)
    rotations = []
    for kind, pos, dof in zip(model.jnt_type, model.jnt_qposadr, model.jnt_dofadr, strict=True):
        if kind in (JointType.BALL, JointType.FREE):
            offset = 3 if kind == JointType.FREE else 0
            rotations.append((int(pos) + offset, int(dof) + offset))
    start, tangent = 0, 0
    for pos, dof in [*rotations, (model.nq, model.nv)]:
        width = pos - start
        _advance(cx, position.cols(start, width), qpos.cols(start, width), position_rate.cols(tangent, width), step)
        start, tangent = pos + 4, dof + 3
    if rotations:
        count = len(rotations)
        quat, spin, dt = (cx.temp(count, width) for width in (4, 3, 1))
        for row, (pos, dof) in enumerate(rotations):
            cx.issue('copy', quat.rows(row, 1), qpos.cols(pos, 4))
            cx.issue('copy', spin.rows(row, 1), position_rate.cols(dof, 3))
        cx.issue('fill', dt, dt, step)
        rotated = emit_quat_integrate(cx, quat, spin, dt)
        for row, (pos, _) in enumerate(rotations):
            cx.issue('copy', position.cols(pos, 4), rotated.rows(row, 1))
        for tile in (rotated, quat, spin, dt):
            cx.release(tile)
    return position, velocity, activation, cx.binary('offset', time, step)
