"""Angular-only contraction of MuJoCo 4.1 mj_Jdotv, factored before quaternion mapping."""

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.ops.operator import Operator
from neuron_sim.runtime import conv as _conv
from neuron_sim.primitives.vector_math import kernel as _math
from neuron_sim.constraint.core.constraint_equality_weld.kernel import _constant
from neuron_sim.primitives.support.static import body_dof_mask, quaternion_dofs
from neuron_sim.types import Binding, EqType, ObjType

OPERATOR = Operator(
    name="weld_rotation_jdotv",
    summary="Rotational Jacobian time derivative times velocity for one weld equality.",
    reference=(),
    kernel=("build", "BINDING", "emit"),
    static=(),
    host=(),
    device_entry=None,
    status="chip",
    internal=False,
)

BINDING = Binding('weld_rotation_jdotv', ('xquat', 'cvel', 'cdof', 'cdof_dot', 'qvel'), ('weld_rotation_jdotv',))


def _angular_rate(cx, model, first, second):
    """Contract only the non-common angular rows of the Jacobian time derivative with qvel."""
    fields = cx.fields
    ancestors = body_dof_mask(model)
    quaternion = quaternion_dofs(model)
    rate = cx.temp(1, 3)
    cx.issue('fill', rate, rate, 0.)
    for index in (ancestors[first] ^ ancestors[second]).nonzero()[0]:
        dof = int(index)
        if quaternion[dof]:
            velocity = fields['cvel'].rows(int(model.dof_bodyid[dof]), 1)
            axis = fields['cdof'].rows(dof, 1)
            derivative = _math.emit_cross(cx, velocity.cols(0, 3), axis.cols(0, 3))
        else:
            derivative = fields['cdof_dot'].rows(dof, 1).cols(0, 3)
        term = _math._scale(cx, fields['qvel'].rows(dof, 1), derivative)
        cx.issue('add' if ancestors[first, dof] else 'sub', rate, rate, term)
        cx.release(term)
        if quaternion[dof]:
            cx.release(derivative)
    return rate


def _orientation(cx, body, rotation):
    local = _constant(cx, rotation)
    world = _math.emit_quat_mul(cx, cx.fields['xquat'].rows(body, 1), local)
    cx.release(local)
    return world


def emit(cx, model, eq):
    """Return a caller-owned [128,G,1,3] positive Jdot*v tile for one active weld.

    Resident xquat, cvel, cdof, cdof_dot and qvel remain caller-owned. With
    world angular velocities a,b and d=a-b, the two endpoint derivatives
    inside conj(q1) * (...) * q0r reduce to (d*a - b*d)/2 = (-d.d/2, a×b).
    """
    if not 0 <= eq < model.neq or model.eq_type[eq] != EqType.WELD:
        raise ValueError('expected a weld equality index')
    data = model.eq_data[eq]
    obj1, obj2 = int(model.eq_obj1id[eq]), int(model.eq_obj2id[eq])
    if model.eq_objtype[eq] == ObjType.SITE:
        first, second = int(model.site_bodyid[obj1]), int(model.site_bodyid[obj2])
        right = _orientation(cx, first, model.site_quat[obj1])
        other = _orientation(cx, second, model.site_quat[obj2])
        left = _math.emit_quat_inv(cx, other)
        cx.release(other)
    else:
        first, second = obj1, obj2
        right = _orientation(cx, first, data[6:10])
        left = _math.emit_quat_inv(cx, cx.fields['xquat'].rows(second, 1))

    omega1 = cx.fields['cvel'].rows(first, 1).cols(0, 3)
    omega2 = cx.fields['cvel'].rows(second, 1).cols(0, 3)
    delta = cx.binary('sub', omega1, omega2)
    real = _math.emit_dot3(cx, delta, delta)
    cx.release(delta)
    cx.issue('scale', real, real, -.5)
    rate = _angular_rate(cx, model, first, second)
    cross = _math.emit_cross(cx, omega1, omega2)
    cx.issue('add', rate, rate, cross)
    cx.release(cross)
    middle = _math._join(cx, real, rate)
    _math._release(cx, real, rate)
    product = _math.emit_quat_mul(cx, left, middle)
    _math._release(cx, left, middle)
    mapped = _math.emit_quat_mul(cx, product, right)
    _math._release(cx, product, right)
    result = cx.binary('scale', mapped.cols(1, 3), .5 * float(data[10]))
    cx.release(mapped)
    return result


class _RotationKernel(_conv.Kernel):
    def simulate(self, data):
        """Return [nenv,3] directly: the intermediate is not a Data field."""
        if data.dtype != np.float32:
            raise TypeError('kernel simulation requires float32 Data')
        chunks = [self.simulate_batch(*args).reshape(-1, 3) for args in self.batches(data)]
        return np.concatenate(chunks)[:data.nenv] if chunks else np.empty((0, 3), np.float32)


def _build(model, group, eq):
    cx = _conv.Context(group)
    sizes = ((model.nbody, 4), (model.nbody, 6), (model.nv, 6), (model.nv, 6), (model.nv, 1))
    for name, shape in zip(BINDING.reads, sizes, strict=True):
        cx.fields[name] = cx.temp(*shape)
    resident = cx.live
    target = emit(cx, model, eq).slot
    assert cx.live == resident + 12 * group
    shapes, ops = tuple(cx.shapes), tuple(cx.ops)

    @nki.jit
    def kernel(xquat, cvel, cdof, cdof_dot, qvel):
        slots = [nl.ndarray(shape, dtype=nl.float32, buffer=nl.sbuf) for shape in shapes]
        for index, field in enumerate((xquat, cvel, cdof, cdof_dot, qvel)):
            nisa.dma_copy(dst=slots[index], src=field)
        _conv.execute_ops(slots, ops)
        output = nl.ndarray(shapes[target], dtype=nl.float32, buffer=nl.shared_hbm)
        nisa.dma_copy(dst=output, src=slots[target])
        return output

    cx.instructions['DMA'] += len(sizes) + 1
    return _RotationKernel(BINDING.segment, BINDING.reads, BINDING.writes, group, cx.instructions, cx.peak,
                           kernel, shapes[:len(sizes)])


def build(m, G=1, *, eq=0):
    """Specialize the standalone probe for one static weld equality id."""
    return m.cache((__name__, G, eq), lambda: _build(m, G, eq))
