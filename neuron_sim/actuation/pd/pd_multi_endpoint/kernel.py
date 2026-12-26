"""Joint implicit endpoint drives on resident environment tiles."""

from collections import namedtuple
from dataclasses import dataclass, field

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.primitives.chol import kernel as _chol
from neuron_sim.runtime import conv as _conv
from neuron_sim.primitives.vector_math import kernel as _math
from neuron_sim.primitives.prim_rsqrt import emit_normalize3, emit_rsqrt
from neuron_sim.primitives.prim_trig import emit_atan2
from neuron_sim.types import Binding, make_data_class

BINDING = Binding(
    "pd_multi_endpoint",
    ("xpos", "xquat", "jac", "qvel", "mass_response", "target_xpos", "target_xquat", "target_vel", "kp", "kd",
     "timestep", "force_min", "force_max", "enabled", "weight"),
    ("error", "response", "unlimited_feedback", "unlimited_force", "qfrc_actuator", "qacc", "qvel", "velocity",
     "end_error", "feedback", "valid"),
)
MultiEndpointResult = namedtuple("MultiEndpointResult", BINDING.writes)
_NAMES = tuple(dict.fromkeys(BINDING.reads + BINDING.writes))
_Data = make_data_class(_NAMES)


@dataclass(frozen=True)
class Spec:
    ntask: int
    nv: int
    _cache: dict = field(default_factory=dict, compare=False, repr=False)

    def cache(self, key, factory):
        if key not in self._cache:
            self._cache[key] = factory()
        return self._cache[key]


def _view(cx, tile, rows=None, cols=None, stride=None, step=1):
    return _chol._pattern(cx, tile, rows or tile.shape[0], cols or tile.shape[1],
                          cx.shapes[tile.slot][-1] if stride is None else stride, step)


def _copy(cx, dst, src):
    _chol._binary(cx, "strided_copy", dst, src, None)


def _execute(slots, ops):
    for op, dst, left, right in ops:
        if op == "strided_copy":
            nisa.tensor_copy(dst=_chol._ap(slots, dst), src=_chol._ap(slots, left), engine=nisa.vector_engine)
        else:
            _chol.execute_ops(slots, ((op, dst, left, right),))


def _mul(cx, dst, left, right):
    _chol._binary(cx, "broadcast_mul", _view(cx, dst), left, right)


def _product(cx, dst, left, right, transpose=False):
    """Sum outer products along the shared DoF dimension."""
    rows, cols = dst.shape
    scratch = cx.temp(rows, cols)
    for index in range(left.shape[1]):
        column = _view(cx, left.cols(index), rows, cols, left.shape[1], 0)
        if transpose:
            row = _view(cx, right.cols(index), rows, cols, 0, right.shape[1])
        else:
            row = _view(cx, right.rows(index, 1), rows, cols, 0)
        _mul(cx, scratch if index else dst, column, row)
        if index:
            cx.issue("add", dst, dst, scratch)
    cx.release(scratch)


def _matvec(cx, dst, matrix, vector, transpose=False, absolute=False):
    rows, cols = dst.shape[0], vector.shape[0]
    scratch = cx.temp(rows, cols)
    source = _view(cx, matrix, rows, cols, 1, rows) if transpose else _view(cx, matrix)
    _mul(cx, scratch, source, _view(cx, vector, rows, cols, 0))
    if absolute:
        cx.issue("abs", scratch, scratch)
    cx.issue("sum_cols", dst, scratch)
    cx.release(scratch)


def _errors(cx, fields, ntask):
    error = fields["error"]
    linear = cx.binary("sub", fields["target_xpos"], fields["xpos"])
    _copy(cx, _view(cx, error, ntask, 3, 6), _view(cx, linear))
    cx.release(linear)
    inverse = _math.emit_quat_inv(cx, fields["xquat"])
    delta = _math.emit_quat_mul(cx, fields["target_xquat"], inverse)
    cx.release(inverse)
    scalar = delta.cols(0)
    pivot = cx.binary("copy", delta.cols(1))
    for index in (2, 3):
        candidate = delta.cols(index)
        current = cx.binary("abs", pivot)
        magnitude = cx.binary("abs", candidate)
        larger = cx.binary("greater", magnitude, current)
        cx.issue("copy_if", pivot, candidate, larger)
        _math._release(cx, current, magnitude, larger)
    magnitude = cx.binary("abs", scalar)
    tie = cx.binary("le", magnitude, 0.)
    key = cx.select(tie, pivot, scalar)
    flip = cx.binary("lt", key, 0.)
    _math._release(cx, tie, pivot, key)
    axis, length = emit_normalize3(cx, delta.cols(1, 3))
    angle = emit_atan2(cx, length, magnitude)
    negative = cx.binary("neg", angle)
    cx.issue("copy_if", angle, negative, flip)
    cx.issue("scale", angle, angle, 2.)
    _math._release(cx, delta, length, magnitude, negative, flip)
    angular = _math._scale(cx, angle, axis)
    _copy(cx, _view(cx, error.rows(3, 1), ntask, 3, 6), _view(cx, angular))
    _math._release(cx, angle, axis, angular)


def _feedback(cx, fields, spring, damping, dst):
    velocity = fields["velocity"]
    end_error = fields["end_error"]
    cx.issue("mul_rows", end_error, velocity, fields["timestep"])
    cx.issue("sub", end_error, fields["error"], end_error)
    cx.issue("mul", dst, spring, end_error)
    drag = cx.binary("sub", fields["target_vel"], velocity)
    cx.issue("mul", drag, damping, drag)
    cx.issue("add", dst, dst, drag)
    cx.release(drag)


def _solve(cx, fields, spring, damping, valid):
    response = fields["response"]
    size = response.shape[0]
    dt = fields["timestep"]
    slope = cx.binary("mul_rows", spring, dt)
    cx.issue("add", slope, slope, damping)
    cx.issue("mul_rows", slope, slope, dt)
    diagonal = cx.temp(size, 1)
    _copy(cx, _view(cx, diagonal), _view(cx, response, size, 1, size + 1))
    zero = cx.binary("fill", slope, 0.)
    mobile = cx.binary("greater", diagonal, zero)
    cx.issue("greater", valid, slope, zero)
    cx.issue("mul", valid, valid, mobile)
    _math._release(cx, diagonal, mobile, zero)
    safe = cx.select(valid, slope, 1.)
    inverse = emit_rsqrt(cx, safe)
    cx.release(safe)
    cx.issue("mul", inverse, inverse, valid)
    scale = cx.binary("mul", slope, inverse)
    cx.release(slope)
    system = cx.temp(size, size)
    _mul(cx, system, _view(cx, response), _view(cx, scale, size, size, 1, 0))
    _mul(cx, system, _view(cx, system), _view(cx, scale, size, size, 0))
    diagonal = cx.temp(size, 1)
    diag_view = _view(cx, system, size, 1, size + 1)
    _copy(cx, _view(cx, diagonal), diag_view)
    cx.issue("offset", diagonal, diagonal, 1.)
    _copy(cx, diag_view, _view(cx, diagonal))
    cx.release(diagonal)
    rhs = fields["unlimited_feedback"]
    _feedback(cx, fields, spring, damping, rhs)
    cx.issue("mul", rhs, rhs, inverse)
    cx.release(inverse)
    pivots, failed = _chol.emit_factor(cx, system)
    _chol.emit_solve(cx, system, pivots, rhs)
    cx.issue("mul", rhs, rhs, scale)
    _math._release(cx, system, pivots, failed, scale)


def emit(cx, model, constants):
    fields = cx.fields
    ntask, nv = model.ntask, model.nv
    size = ntask * 6
    _errors(cx, fields, ntask)
    jac = cx.temp(size, nv)
    for task in range(ntask):
        source = fields["jac"].rows(task * nv, nv)
        _copy(cx, _view(cx, jac.rows(task * 6, 6)), _view(cx, source, 6, nv, 1, 6))
    mass = fields["mass_response"]
    mobility = cx.temp(size, nv)
    _product(cx, mobility, jac, mass)
    _product(cx, fields["response"], mobility, jac, transpose=True)
    cx.release(mobility)
    weight = cx.temp(ntask, 1)
    cx.issue("copy", weight, fields["enabled"])
    cx.issue("mul", weight, weight, fields["weight"])
    spring, damping = cx.temp(size, 1), cx.temp(size, 1)
    for dst, name in ((spring, "kp"), (damping, "kd")):
        _chol._binary(cx, "broadcast_mul", _view(cx, dst, ntask, 6, 6),
                      _view(cx, fields[name], ntask, 6, 6), _view(cx, weight, ntask, 6, 1, 0))
    cx.release(weight)
    valid = cx.temp(size, 1)
    _matvec(cx, fields["velocity"], jac, fields["qvel"])
    _solve(cx, fields, spring, damping, valid)
    cx.issue("copy", fields["valid"], valid)
    raw, submitted = fields["unlimited_force"], fields["qfrc_actuator"]
    _matvec(cx, raw, jac, fields["unlimited_feedback"], transpose=True)
    _matvec(cx, submitted, jac, valid, transpose=True, absolute=True)
    diag = cx.temp(nv, 1)
    _copy(cx, _view(cx, diag), _view(cx, mass, nv, 1, nv + 1))
    zero = cx.binary("fill", diag, 0.)
    driven = cx.binary("greater", submitted, zero)
    cx.issue("greater", diag, diag, zero)
    cx.issue("mul", driven, driven, diag)
    _math._release(cx, diag, zero)
    low, high = fields["force_min"], fields["force_max"]
    below = cx.binary("greater", low, raw)
    above = cx.binary("greater", raw, high)
    cx.issue("copy", submitted, raw)
    cx.issue("copy_if", submitted, low, below)
    cx.issue("copy_if", submitted, high, above)
    cx.issue("mul", submitted, submitted, driven)
    _math._release(cx, below, above, driven)
    _matvec(cx, fields["qacc"], mass, submitted)
    change = cx.binary("mul_rows", fields["qacc"], fields["timestep"])
    cx.issue("add", fields["qvel"], fields["qvel"], change)
    cx.release(change)
    _matvec(cx, fields["velocity"], jac, fields["qvel"])
    _feedback(cx, fields, spring, damping, fields["feedback"])
    cx.issue("mul", fields["feedback"], fields["feedback"], valid)
    _math._release(cx, jac, spring, damping, valid)


def _shapes(ntask, nv):
    size = ntask * 6
    shapes = dict.fromkeys(_NAMES, (size, 1))
    for name in ("qvel", "force_min", "force_max", "unlimited_force", "qfrc_actuator", "qacc"):
        shapes[name] = (nv, 1)
    shapes.update(xpos=(ntask, 3), target_xpos=(ntask, 3), xquat=(ntask, 4), target_xquat=(ntask, 4),
                  jac=(ntask * nv, 6), mass_response=(nv, nv), response=(size, size), timestep=(1, 1),
                  enabled=(ntask, 1), weight=(ntask, 1))
    return shapes


def build(m=None, G=1, *, ntask=None, nv=None) -> _conv.Kernel:
    if m is not None:
        return m.cache((__name__, G), lambda: build(G=G, ntask=m.ntask, nv=m.nv))
    if not ntask or not nv or min(ntask, nv) < 1:
        raise ValueError("expected positive ntask and nv")
    cx = _conv.Context(G)
    for name, shape in _shapes(ntask, nv).items():
        cx.fields[name] = cx.temp(*shape, dtype=nl.int32 if name in ("enabled", "valid") else nl.float32)
    emit(cx, Spec(ntask, nv), ())
    shapes, dtypes, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    outputs = tuple(cx.fields[name].slot for name in BINDING.writes)
    cx.instructions["DMA"] = len(BINDING.reads) + len(outputs)

    @nki.jit
    def kernel(xpos, xquat, jac, qvel, mass_response, target_xpos, target_xquat, target_vel, kp, kd, timestep,
               force_min, force_max, enabled, weight):
        inputs = (xpos, xquat, jac, qvel, mass_response, target_xpos, target_xquat, target_vel, kp, kd, timestep,
                  force_min, force_max, enabled, weight)
        slots = [nl.ndarray(shapes[index], dtypes[index], buffer=nl.sbuf) for index in range(len(shapes))]
        for index, value in enumerate(inputs):
            nisa.dma_copy(dst=slots[index], src=value)
        _execute(slots, ops)
        result = []
        for index in outputs:
            out = nl.ndarray(shapes[index], dtype=dtypes[index], buffer=nl.shared_hbm)
            nisa.dma_copy(dst=out, src=slots[index])
            result.append(out)
        return tuple(result)

    types = tuple(np.int32 if name == "enabled" else np.float32 for name in BINDING.reads)
    return _conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions, cx.peak,
                        kernel, shapes[:len(types)], types)


def bind(xpos, xquat, jac, qvel, mass_response, target_xpos, target_xquat, target_vel, kp, kd, timestep,
         force_min=-np.inf, force_max=np.inf, enabled=True, weight=1):
    """Pack float32 tasks. Inverse mass must be PSD, and orientations must be unit wxyz."""
    mass = np.asarray(mass_response)
    if mass.dtype != np.float32 or mass.ndim != 3 or mass.shape[1] != mass.shape[2]:
        raise ValueError("expected float32 inverse mass (nenv, nv, nv)")
    nenv, nv = mass.shape[:2]
    jac = np.asarray(jac, np.float32)
    if jac.ndim != 4 or jac.shape[0] != nenv or jac.shape[2:] != (nv, 6) or np.shape(qvel) != (nenv, nv):
        raise ValueError("incompatible jac or qvel shape")
    ntask = jac.shape[1]
    if not nv or not ntask or not np.isfinite(mass).all() or not np.array_equal(mass, mass.swapaxes(1, 2)):
        raise ValueError("expected nonempty tasks and finite symmetric inverse mass")
    shapes = _shapes(ntask, nv)
    shapes.update(jac=(ntask, nv, 6), timestep=(), weight=(ntask,), enabled=(ntask,))
    for name in ("target_vel", "kp", "kd", "error", "unlimited_feedback", "velocity", "end_error", "feedback", "valid"):
        shapes[name] = (ntask, 6)
    for name in ("qvel", "force_min", "force_max", "unlimited_force", "qfrc_actuator", "qacc"):
        shapes[name] = (nv,)
    values = (xpos, xquat, jac, qvel, mass, target_xpos, target_xquat, target_vel, kp, kd, timestep,
              force_min, force_max, enabled, weight)
    data = {}
    for name, value in zip(BINDING.reads, values, strict=True):
        array = np.asarray(value, np.float32)
        if name == "enabled":
            if not ((array == 0) | (array == 1)).all():
                raise ValueError("expected binary enabled mask")
            array = array.astype(bool)
        if name not in ("force_min", "force_max") and not np.isfinite(array).all():
            raise ValueError("expected finite task data")
        if name in ("weight", "kp", "kd") and (array < 0).any():
            raise ValueError("expected nonnegative weights and gains")
        data[name] = np.broadcast_to(array, (nenv, *shapes[name]))
    lower, upper = data["force_min"], data["force_max"]
    if not ((lower <= upper) & (lower < np.inf) & (upper > -np.inf)).all() or (data["timestep"] <= 0).any():
        raise ValueError("expected ordered bounds and positive timestep")
    for name in BINDING.writes:
        if name not in data:
            data[name] = np.empty((nenv, *shapes[name]), bool if name == "valid" else np.float32)
    return _Data(nenv, np.float32, **data)


def step(*args, **kwargs) -> MultiEndpointResult:
    data = bind(*args, **kwargs)
    kernel = build(ntask=data.jac.shape[1], nv=data.qvel.shape[1])
    result = kernel.simulate(data)
    return MultiEndpointResult(*(getattr(result, name) for name in BINDING.writes))
