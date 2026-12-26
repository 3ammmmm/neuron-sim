"""Apply an already weighted tangent displacement on caller-owned RK4 tiles."""

from neuron_sim.primitives.vector_math.kernel import emit_quat_integrate
from neuron_sim.types import JointType


def emit(cx, model, qpos, increment):
    """Return a fresh step-end position; both single-row inputs remain live."""
    if qpos.shape != (1, model.nq) or increment.shape != (1, model.nv):
        raise ValueError('expected step-start qpos (1,nq) and final increment (1,nv)')
    result = cx.temp(1, model.nq)
    rotations = []
    pos_start, dof_start = 0, 0
    for kind, pos, dof in zip(model.jnt_type, model.jnt_qposadr, model.jnt_dofadr, strict=True):
        if kind not in (JointType.BALL, JointType.FREE):
            continue
        offset = 3 if kind == JointType.FREE else 0
        rotations.append((int(pos) + offset, int(dof) + offset))
    for pos, dof in [*rotations, (model.nq, model.nv)]:
        width = pos - pos_start
        if width:
            cx.issue('add', result.cols(pos_start, width), qpos.cols(pos_start, width),
                     increment.cols(dof_start, width))
        pos_start, dof_start = pos + 4, dof + 3
    if rotations:
        quat, spin, unit_step = (cx.temp(len(rotations), width) for width in (4, 3, 1))
        for row, (pos, dof) in enumerate(rotations):
            cx.issue('copy', quat.rows(row, 1), qpos.cols(pos, 4))
            cx.issue('copy', spin.rows(row, 1), increment.cols(dof, 3))
        cx.issue('fill', unit_step, unit_step, 1.0)
        rotated = emit_quat_integrate(cx, quat, spin, unit_step)
        for row, (pos, _) in enumerate(rotations):
            cx.issue('copy', result.cols(pos, 4), rotated.rows(row, 1))
        for tile in (quat, spin, unit_step, rotated):
            cx.release(tile)
    return result
