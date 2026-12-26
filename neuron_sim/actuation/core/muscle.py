"""Packed SBUF expressions for the three independent MUSCLE actuator modes."""

import numpy as np

from neuron_sim.ops.operator import Operator
from neuron_sim.runtime import conv
from neuron_sim.primitives.prim_recip import emit_recip
from neuron_sim.types import BiasType, DynType, GainType

OPERATOR = Operator(
    name="muscle",
    summary="Packed state-buffer expressions for muscle activation dynamics, gain and bias.",
    reference=(),
    kernel=("coefficients", "emit"),
    static=(),
    host=(),
    device_entry=None,
    status="chip",
    internal=True,
)


def _inverse(value):
    return 1 / max(value, np.float32(1e-15))


def _parameters(model, mode, idx):
    prm = getattr(model, "actuator_" + mode + "prm")[idx]
    if mode == "dyn":
        hard = prm[2] < 1e-15
        return prm[0], prm[1], hard, 1 if hard else _inverse(prm[2])
    out = model.actuator_outadr[idx]
    low, high = model.actuator_lengthrange[out]
    optimum = (high - low) / max(np.float32(1e-15), prm[1] - prm[0])
    force = prm[3] / max(np.float32(1e-15), model.actuator_acc0[out]) if prm[2] < 0 else prm[2]
    upper = (1 + prm[5]) * .5
    if mode == "bias":
        rest = (1 - prm[0]) * max(np.float32(1e-15), optimum)
        return low, _inverse(optimum), rest, -force, upper - 1, _inverse(upper - 1), prm[7]
    shared = (low, _inverse(optimum), prm[0], -force, upper, _inverse(upper - 1))
    lower = (prm[4] + 1) * .5
    return (*shared, prm[4], lower, prm[5], _inverse(lower - prm[4]), _inverse(1 - lower),
            _inverse(prm[5] - upper), _inverse(optimum * prm[6]), prm[8], prm[8] - 1, _inverse(prm[8] - 1))


def coefficients(model, groups):
    result = {}
    for mode, kind in (("dyn", DynType.MUSCLE), ("gain", GainType.MUSCLE), ("bias", BiasType.MUSCLE)):
        for typ, indices in groups[mode]:
            if typ != kind:
                continue
            result[mode] = indices, np.array([_parameters(model, mode, idx) for idx in indices], dtype=np.float32)
    return result


class _Curve:
    def __init__(self, cx):
        self.cx = cx
        self.temps = []

    def keep(self, tile):
        self.temps.append(tile)
        return tile

    def op(self, name, left, right=None):
        return self.keep(self.cx.binary(name, left, right))

    def choose(self, mask, yes, no):
        return self.keep(self.cx.select(mask, yes, no))

    def gather(self, tile, indices):
        return self.keep(conv.gather_static(self.cx, tile, indices))

    def unit(self, value):
        zero = self.op("fill", value, 0.)
        one = self.op("fill", value, 1.)
        return self.choose(self.op("greater", value, one), one,
                           self.choose(self.op("lt", value, 0.), zero, value))


def _dynamics(curve, ctrl, state, params):
    op, choose = curve.op, curve.choose
    activation, deactivation, hard, inv_width = params
    factor = op("offset", op("scale", curve.unit(state), 1.5), .5)
    fast = op("mul", activation, factor)
    slow = op("mul", deactivation, curve.keep(emit_recip(curve.cx, factor)))
    delta = op("sub", curve.unit(ctrl), state)
    arg = curve.unit(op("offset", op("mul", choose(hard, op("fill", delta, 0.), delta), inv_width), .5))
    square = op("mul", arg, arg)
    cubic = op("mul", square, arg)
    poly = op("offset", op("mul", op("scale", arg, 3.), op("offset", op("scale", arg, 2.), -5.)), 10.)
    smooth = op("add", slow, op("mul", op("sub", fast, slow), op("mul", cubic, poly)))
    tau = choose(hard, choose(op("le", delta, 0.), slow, fast), smooth)
    safe = choose(op("lt", tau, 1e-15), op("fill", tau, 1e-15), tau)
    return op("mul", delta, curve.keep(emit_recip(curve.cx, safe)))


def _gain(curve, length, velocity, params):
    op, choose = curve.op, curve.choose
    (_, _, _, negative_force, upper, inv_upper, low, lower, high, inv_left, inv_lower, inv_right,
     inv_speed, maximum, threshold, inv_threshold) = params
    zero = op("fill", length, 0.)
    one = op("fill", length, 1.)

    def segment(start, end, center, inverse, inner):
        outside = op("add", op("greater", start, length), op("greater", length, end))
        safe = choose(outside, center, length)
        arg = op("mul", op("sub", safe, center), inverse)
        half_square = op("scale", op("mul", arg, arg), .5)
        return choose(outside, zero, op("sub", one, half_square) if inner else half_square)

    outer_left = segment(low, lower, low, inv_left, False)
    inner_left = segment(lower, one, one, inv_lower, True)
    inner_right = segment(one, upper, one, inv_upper, True)
    outer_right = segment(upper, high, high, inv_right, False)
    active = choose(op("greater", length, lower), choose(op("greater", length, one),
                    choose(op("greater", length, upper), outer_right, inner_right), inner_left), outer_left)
    speed = op("mul", velocity, inv_speed)
    shortening = op("offset", choose(op("add", op("le", speed, -1.), op("greater", speed, zero)),
                                    zero, speed), 1.)
    stretch = op("sub", threshold, choose(op("add", op("le", speed, 0.), op("greater", speed, threshold)),
                                         threshold, speed))
    rising = op("sub", maximum, op("mul", op("mul", stretch, stretch), inv_threshold))
    speed_gain = choose(op("le", speed, -1.), zero,
                        choose(op("le", speed, 0.), op("mul", shortening, shortening), rising))
    return op("mul", op("mul", negative_force, active), speed_gain)


def _bias(curve, displacement, params):
    op, choose = curve.op, curve.choose
    _, inverse, rest, negative_force, upper, inv_upper, passive = params
    length = op("mul", op("sub", displacement, rest), inverse)
    beyond = op("greater", length, upper)
    inactive = op("le", length, 0.)
    short = choose(op("add", inactive, beyond), op("fill", length, 0.), length)
    arg = op("mul", short, inv_upper)
    tail = op("mul", op("sub", choose(beyond, length, upper), upper), inv_upper)
    profile = choose(beyond, op("offset", tail, .5), op("scale", op("mul", arg, arg), .5))
    return op("mul", op("mul", negative_force, passive), profile)


def emit(cx, model, control, plans, constants):
    packed = {}
    for mode, (indices, values) in plans.items():
        curve = _Curve(cx)
        if mode in constants:
            table = constants[mode]
        else:
            table = curve.keep(cx.temp(*values.shape))
            for row, data in enumerate(values):
                for col, value in enumerate(data):
                    cell = table.rows(row, 1).cols(col)
                    cx.issue("fill", cell, cell, float(value))
        params = tuple(table.cols(col) for col in range(values.shape[1]))
        if mode == "dyn":
            adr = model.actuator_actadr[indices]
            result = _dynamics(curve, curve.gather(control, model.actuator_ctrladr[indices]),
                               curve.gather(cx.fields["act"], adr), params)
            conv.scatter_static(cx, cx.fields["act_dot"], adr, result)
        else:
            out = model.actuator_outadr[indices]
            raw = curve.gather(cx.fields["actuator_length"], out)
            displacement = curve.op("sub", raw, params[0])
            if mode == "gain":
                length = curve.op("add", params[2], curve.op("mul", displacement, params[1]))
                result = _gain(curve, length, curve.gather(cx.fields["actuator_velocity"], out), params)
            else:
                result = _bias(curve, displacement, params)
            packed[mode] = result, {idx: result.rows(row, 1) for row, idx in enumerate(indices)}
        for tile in curve.temps:
            if mode == "dyn" or tile is not result:
                cx.release(tile)
    return packed
