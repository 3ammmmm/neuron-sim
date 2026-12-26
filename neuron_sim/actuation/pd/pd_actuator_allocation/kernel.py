"""Implicit PD with a device-resident weighted, bounded free-set solve."""

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.primitives.chol import kernel as _chol
from neuron_sim.runtime import conv as _conv
from neuron_sim.primitives.prim_recip import emit_recip_or
from neuron_sim.primitives.prim_rsqrt import emit_rsqrt
from neuron_sim.types import Binding, make_data_class

BINDING = Binding(
    "pd_actuator_allocation",
    ("inertia", "actuator_moment", "qpos", "qvel", "target_qpos", "target_qvel", "kp", "kd", "timestep",
     "available", "weight", "force_min", "force_max", "qfrc_applied"),
    ("target", "actuator_force", "qfrc_actuator", "unmet", "delta_qvel", "active"),
)
_Data = make_data_class(BINDING.reads + BINDING.writes)


def _execute(slots, ops):
    for op, dst, left, right in ops:
        if op == "expand":
            nisa.tensor_copy(dst=_conv._view(slots, dst), src=_conv._view(slots, left).broadcast(3, right),
                             engine=nisa.vector_engine)
        else:
            _chol.execute_ops(slots, ((op, dst, left, right),))


def _iterate(slots, body, rounds):
    def iteration(index):
        _execute(slots, body)
    nl.fori_loop(0, rounds, iteration, unroll=False)


def execute_ops(slots, ops):
    for op, dst, left, right in ops:
        if op == "allocation_loop":
            _iterate(slots, left, right)
        else:
            _execute(slots, ((op, dst, left, right),))


def _solve(cx, rhs, diagonal=None):
    matrix = cx.binary("copy", cx.fields["inertia"])
    if diagonal is not None:
        for axis in range(matrix.shape[0]):
            entry = matrix.rows(axis, 1).cols(axis)
            cx.issue("add", entry, entry, diagonal.rows(axis, 1))
    inverse, failed = _chol.emit_factor(cx, matrix)
    _chol.emit_solve(cx, matrix, inverse, rhs)
    for tile in (matrix, inverse, failed):
        cx.release(tile)


def _dot(cx, left, right):
    result = cx.temp(1, 1)
    cx.issue("sum_cols", result, cx.binary("mul", left, right))
    return result


def _expand(cx, scalar, width):
    if width == 1:
        return scalar
    result = cx.temp(1, width)
    cx.ops.append(("expand", result.ref(), scalar.ref(), width))
    cx.instructions["Vector"] += 1
    return result


def _combine(cx, columns, coefficients):
    result = cx.temp(*columns[0].shape)
    cx.issue("fill", result, result, 0.)
    for column, value in zip(columns, coefficients, strict=True):
        product = cx.binary("mul", column, _expand(cx, value, column.shape[1]))
        cx.issue("add", result, result, product)
    return result


def _pinv(cx, design, eps):
    """Greville row updates: independent projection or dependent minimum-norm update."""
    op = cx.binary
    norm = _dot(cx, design[0], design[0])
    for row in design[1:]:
        cx.issue("add", norm, norm, _dot(cx, row, row))
    cutoff = op("scale", norm, eps * eps)
    inverse = []
    for axis, row in enumerate(design):
        coeff = [_dot(cx, column, row) for column in inverse]
        perpendicular = row
        if axis:
            perpendicular = op("sub", row, _combine(cx, design[:axis], coeff))
            correction = [_dot(cx, column, perpendicular) for column in inverse]
            perpendicular = op("sub", perpendicular, _combine(cx, design[:axis], correction))
            coeff = [op("add", old, delta) for old, delta in zip(coeff, correction, strict=True)]
        squared = _dot(cx, perpendicular, perpendicular)
        independent = op("greater", squared, cutoff)
        numerator = perpendicular
        if axis:
            dependent = _combine(cx, inverse, coeff)
            denom = op("mul", coeff[0], coeff[0])
            for value in coeff[1:]:
                cx.issue("add", denom, denom, op("mul", value, value))
            squared = cx.select(independent, squared, op("offset", denom, 1.))
            numerator = cx.select(_expand(cx, independent, row.shape[1]), perpendicular, dependent)
        valid = op("lt", op("neg", squared), 0.) if axis else independent
        reciprocal = emit_recip_or(cx, squared, valid, 0.)
        column = op("mul", numerator, _expand(cx, reciprocal, row.shape[1]))
        for index, value in enumerate(coeff):
            change = op("mul", column, _expand(cx, value, row.shape[1]))
            inverse[index] = op("sub", inverse[index], change)
        inverse.append(column)
    return inverse


def _first_max(cx, scores, floor=0.):
    """Return maximum and first winner; scores at or below floor never win."""
    width = scores.shape[1]
    best = cx.temp(1, 1)
    cx.issue("fill", best, best, floor)
    wins = []
    for index in range(width):
        score = scores.cols(index)
        wins.append(cx.binary("greater", score, best))
        cx.issue("copy_if", best, score, wins[-1])
    mask = cx.temp(1, width)
    later = cx.temp(1, 1)
    cx.issue("fill", later, later, 0.)
    for index in reversed(range(width)):
        cx.issue("greater", mask.cols(index), wins[index], later)
        cx.issue("copy_if", later, wins[index], wins[index])
    return best, mask


def _clip(cx, value, lower, upper):
    result = cx.select(cx.binary("greater", lower, value), lower, value)
    cx.issue("copy_if", result, upper, cx.binary("greater", result, upper))
    return result


def _allocation(cx, target, moment, weight, lower, upper):
    op = cx.binary
    force = cx.fields["actuator_force"]
    active = cx.temp(*force.shape)
    width = force.shape[1]
    eps = float(np.finfo(np.float32).eps * max(width, len(moment)))
    scale = emit_rsqrt(cx, weight)
    movable = op("greater", upper, lower)
    cx.issue("le", active, movable, 0.)
    cx.issue("fill", force, force, 0.)
    cx.issue("copy", force, _clip(cx, force, lower, upper))
    running = op("fill", force, 1.)
    start = len(cx.ops)
    counts = cx.instructions.copy()
    fixed = cx.select(active, force, 0.)
    free = cx.select(op("le", active, 0.), scale, 0.)
    remainder = [op("sub", value, _dot(cx, row, fixed)) for value, row in zip(target, moment, strict=True)]
    design = [op("mul", row, free) for row in moment]
    inverse = _pinv(cx, design, eps)
    scaled = _combine(cx, inverse, remainder)
    trial = op("add", fixed, op("mul", free, scaled))
    clipped = _clip(cx, trial, lower, upper)
    tolerance = op("scale", op("offset", op("abs", clipped), 1.), eps)
    outside = op("greater", op("abs", op("sub", trial, clipped)), tolerance)
    direction = op("sub", trial, force)
    fraction = op("mul", op("sub", clipped, force), emit_recip_or(cx, direction, outside, 0.))
    priority = cx.select(outside, op("neg", fraction), -2.)
    best, block = _first_max(cx, priority, -2.)
    hit = _expand(cx, op("ge", best, -1.5), width)
    step = _expand(cx, _dot(cx, fraction, block), width)
    moved = _clip(cx, op("add", force, op("mul", direction, step)), lower, upper)
    cx.issue("copy_if", clipped, moved, op("greater", hit, block))
    cx.issue("copy_if", force, clipped, running)

    residual = [op("sub", value, _dot(cx, row, scaled)) for value, row in zip(remainder, design, strict=True)]
    sign = op("offset", op("scale", op("greater", force, lower), -2.), 1.)
    gain = op("mul", sign, _combine(cx, moment, residual))
    magnitude = op("abs", scaled)
    terms = [op("add", op("abs", value), _dot(cx, op("abs", row), magnitude))
             for value, row in zip(remainder, design, strict=True)]
    noise = op("scale", op("offset", _combine(cx, [op("abs", row) for row in moment], terms), 1.), eps)
    dual = [_dot(cx, column, scaled) for column in inverse]
    cost = op("mul", weight, force)
    saving = op("mul", sign, op("sub", _combine(cx, moment, dual), cost))
    eligible = op("mul", movable, op("greater", active, hit))
    improve = op("mul", eligible, op("greater", gain, noise))
    cheap = op("greater", saving, op("scale", op("offset", op("abs", cost), 1.), eps))
    cheap = op("mul", cheap, op("greater", eligible, op("greater", op("abs", gain), noise)))
    any_gain = _expand(cx, op("ge", _dot(cx, improve, improve), 0.5), width)
    score = cx.select(any_gain, op("mul", improve, gain), op("mul", cheap, saving))
    maximum, release = _first_max(cx, score)
    changed = op("add", hit, _expand(cx, op("lt", op("neg", maximum), 0.), width))
    cx.issue("mul", running, running, changed)
    cx.issue("copy_if", active, block, op("mul", running, block))
    cx.issue("greater", active, active, op("mul", running, release))
    rounds = 4 * width + 1
    cx.ops[start:] = [("allocation_loop", None, tuple(cx.ops[start:]), rounds)]
    for engine, before in counts.items():
        cx.instructions[engine] = before + rounds * (cx.instructions[engine] - before)
    cx.issue("copy", cx.fields["active"], active)


def emit(cx, model, constants):
    """Emit the entire step into resident fields; lower with execute_ops."""
    resident = set(range(len(cx.shapes))) - cx.free
    fields, op = cx.fields, cx.binary
    mass, arms, pos, vel, goal, speed, kp, kd, dt, available, weight, lower, upper, load = (
        fields[name] for name in BINDING.reads)
    target, force, actual, unmet, delta, active = (fields[name] for name in BINDING.writes)
    error = op("sub", op("sub", goal, pos), op("mul_rows", vel, dt))
    feedback = op("add", op("mul", kp, error), op("mul", kd, op("sub", speed, vel)))
    diagonal = op("mul_rows", op("add", kd, op("mul_rows", kp, dt)), dt)
    accel = op("add", feedback, load)
    _solve(cx, accel, diagonal)
    cx.issue("sub", target, feedback, op("mul", diagonal, accel))
    nv, nu = mass.shape[0], arms.shape[0]
    if nu:
        moment = []
        for axis in range(nv):
            row = cx.temp(1, nu)
            for index in range(nu):
                cx.issue("copy", row.cols(index), arms.rows(index, 1).cols(axis))
            moment.append(cx.select(available, row, 0.))
        _allocation(cx, [target.rows(axis, 1) for axis in range(nv)], moment, cx.select(available, weight, 1.),
                    cx.select(available, lower, 0.), cx.select(available, upper, 0.))
        for axis, row in enumerate(moment):
            cx.issue("copy", actual.rows(axis, 1), _dot(cx, row, force))
    else:
        cx.issue("fill", actual, actual, 0.)
    cx.issue("sub", unmet, target, actual)
    cx.issue("mul_rows", delta, op("add", actual, load), dt)
    _solve(cx, delta)
    for slot in set(range(len(cx.shapes))) - resident - cx.free:
        cx.release(_conv.Tile(slot, 0, cx.shapes[slot][2], 0, cx.shapes[slot][3]))


def build(m=None, G=1, *, nv=None, nu=None):
    if m is not None:
        return m.cache((__name__, G), lambda: build(G=G, nv=m.nv, nu=m.nu))
    if not nv or nv < 0 or nu is None or nu < 0:
        raise ValueError("expected nv > 0 and nu >= 0")
    cx = _conv.Context(G)
    sizes = dict.fromkeys(BINDING.reads + BINDING.writes, (nv, 1))
    sizes.update(inertia=(nv, nv), actuator_moment=(nu, nv), timestep=(1, 1))
    for name in ("available", "weight", "force_min", "force_max", "actuator_force", "active"):
        sizes[name] = (1, nu)
    for name, size in sizes.items():
        cx.fields[name] = cx.temp(*size, nl.int32 if name in ("available", "active") else nl.float32)
    emit(cx, m, ())
    sources = tuple(name for name in BINDING.reads if all(sizes[name]))
    targets = tuple(name for name in BINDING.writes if all(sizes[name]))
    reads = tuple(cx.fields[name].slot for name in sources)
    writes = tuple(cx.fields[name].slot for name in targets)
    shapes, types, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    cx.instructions["DMA"] = len(reads) + len(writes)

    @nki.jit
    def kernel(arg0, arg1, arg2, arg3, arg4, arg5, arg6, arg7, arg8, arg9=None, arg10=None, arg11=None,
               arg12=None, arg13=None):
        args = (arg0, arg1, arg2, arg3, arg4, arg5, arg6, arg7, arg8, arg9, arg10, arg11, arg12, arg13)
        slots = [nl.ndarray(shape, types[index], buffer=nl.sbuf) if all(shape) else None
                 for index, shape in enumerate(shapes)]
        for index, slot in enumerate(reads):
            nisa.dma_copy(dst=slots[slot], src=args[index])
        execute_ops(slots, ops)
        outputs = []
        for slot in writes:
            out = nl.ndarray(shapes[slot], types[slot], buffer=nl.shared_hbm)
            nisa.dma_copy(dst=out, src=slots[slot])
            outputs.append(out)
        return tuple(outputs)

    return _conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions, cx.peak, kernel,
                        tuple(shapes[slot] for slot in reads),
                        tuple(np.int32 if name == "available" else np.float32 for name in sources), sources, targets)


def bind(inertia, actuator_moment, qpos, qvel, target_qpos, target_qvel, kp, kd, timestep,
         available=True, weight=1, force_min=-np.inf, force_max=np.inf, qfrc_applied=0):
    """Broadcast runtime inputs only. No mask, factor or free solve is cached."""
    mass = np.asarray(inertia, np.float32)
    arms = np.asarray(actuator_moment, np.float32)
    if mass.ndim != 3 or not np.array_equal(mass, mass.swapaxes(1, 2)):
        raise ValueError("expected symmetric inertia batch")
    if arms.ndim != 3 or arms.shape[::2] != mass.shape[:2]:
        raise ValueError("expected actuator_moment of shape (nenv, nu, nv)")
    nenv, nv = mass.shape[:2]
    dt = np.asarray(timestep, np.float32)
    dt = np.broadcast_to(dt[:, None] if dt.ndim == 1 else dt, (nenv, 1))
    state = [np.broadcast_to(np.asarray(value, np.float32), (nenv, nv))
             for value in (qpos, qvel, target_qpos, target_qvel, kp, kd, qfrc_applied)]
    valid = np.broadcast_to(np.asarray(available, bool), arms.shape[:2])
    costs, lower, upper = [np.broadcast_to(np.asarray(value, np.float32), valid.shape)
                           for value in (weight, force_min, force_max)]
    if (dt <= 0).any() or (state[4] < 0).any() or (state[5] < 0).any():
        raise ValueError("expected positive timestep and nonnegative gains")
    if (valid & ~((costs > 0) & np.isfinite(costs))).any():
        raise ValueError("expected positive finite weights")
    if (valid & ~((lower <= upper) & (lower < np.inf) & (upper > -np.inf))).any():
        raise ValueError("expected ordered force limits")
    outputs = [np.empty((nenv, nv), np.float32) for name in range(4)]
    return _Data(nenv, np.float32, mass, arms, *state[:-1], dt, valid, costs, lower, upper, state[-1],
                 outputs[0], np.empty_like(costs), *outputs[1:], np.empty_like(valid))


def step(*args, **kwargs):
    """Return the five reference fields; Kernel.simulate also exposes the frozen set."""
    data = bind(*args, **kwargs)
    _, nu, nv = data.actuator_moment.shape
    result = build(nv=nv, nu=nu).simulate(data)
    return tuple(getattr(result, name) for name in BINDING.writes[:-1])
