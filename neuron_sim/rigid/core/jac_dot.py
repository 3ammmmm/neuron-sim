"""Point Jacobian rates, handwritten from MuJoCo 4.1.0 engine_core_util.c (mj_jacDot)."""

from neuron_sim.ops.operator import Operator
from neuron_sim.primitives.vector_math.kernel import emit_cross, emit_motion_cross
from neuron_sim.primitives.support.static import body_dof_mask, quaternion_dofs

OPERATOR = Operator(
    name="jac_dot",
    summary="Time derivatives of the point Jacobians of body-fixed points.",
    reference=(),
    kernel=("emit",),
    static=(),
    host=(),
    device_entry=None,
    status="chip",
    internal=True,
)


def _shift(cx, motion, offset):
    linear = emit_cross(cx, motion.cols(0, 3), offset)
    cx.issue('add', linear, motion.cols(3, 3), linear)
    return linear


def emit(cx, model, points, bodies):
    """Emit (jacp_dot, jacr_dot) for k body-fixed points given in world coordinates.

    All tiles are float32 with prefix [128,G]. Supply points [k,3] in the
    order of the static body ids and resident cx.fields cdof and cdof_dot
    [nv,6], cvel [nbody,6] and subtree_com [nbody,3]. Each result has shape
    [128,G,k*nv,3]; row point_index*nv+dof holds xyz, zero for non-ancestors.
    The caller retains the inputs and owns both returned SBUF slots.
    """
    fields = cx.fields
    ancestors, quaternion = body_dof_mask(model), quaternion_dofs(model)
    linear = cx.temp(len(bodies) * model.nv, 3)
    angular = cx.temp(len(bodies) * model.nv, 3)
    for output in (linear, angular):
        cx.issue('fill', output, output, 0.)
    for index, body in enumerate(bodies):
        offset = cx.binary('sub', points.rows(index, 1), fields['subtree_com'].rows(int(model.body_rootid[body]), 1))
        velocity = _shift(cx, fields['cvel'].rows(int(body), 1), offset)
        for dof in ancestors[body].nonzero()[0]:
            dof = int(dof)
            axis = fields['cdof'].rows(dof, 1)
            derivative = (emit_motion_cross(cx, fields['cvel'].rows(int(model.dof_bodyid[dof]), 1), axis)
                          if quaternion[dof] else fields['cdof_dot'].rows(dof, 1))
            row = index * model.nv + dof
            cx.issue('copy', angular.rows(row, 1), derivative.cols(0, 3))
            shifted = _shift(cx, derivative, offset)
            transport = emit_cross(cx, axis.cols(0, 3), velocity)
            cx.issue('add', linear.rows(row, 1), shifted, transport)
            cx.release(shifted)
            cx.release(transport)
            if quaternion[dof]:
                cx.release(derivative)
        cx.release(offset)
        cx.release(velocity)
    return linear, angular
