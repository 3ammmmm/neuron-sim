"""Standalone NKI diffuse lighting with the tensor ports of the reference implementation."""

from math import cos, prod, radians
from types import SimpleNamespace

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.runtime import conv as _conv
from neuron_sim.primitives.vector_math.kernel import emit_dot3
from neuron_sim.primitives.prim_recip import emit_recip_or
from neuron_sim.primitives.prim_rsqrt import emit_rsqrt
from neuron_sim.types import Binding

_SPOT, _DIRECTIONAL, _POINT = 0, 1, 2
BINDING = Binding("lighting_diffuse", ("position", "normal", "valid", "material_diffuse", "light_xpos", "light_xdir"),
                  ("per_light", "total"))


def _execute(slots, ops):
    for name, dest, left, right in ops:
        if name == "power":
            nisa.tensor_tensor(dst=_conv._view(slots, dest), data1=_conv._view(slots, left),
                               data2=_conv._view(slots, right), op=nl.power, engine=nisa.engine.gpsimd)
        elif name in ("min", "max"):
            nisa.tensor_scalar(dst=_conv._view(slots, dest), data=_conv._view(slots, left),
                               op0=nl.minimum if name == "min" else nl.maximum, operand0=right,
                               engine=nisa.vector_engine)
        else:
            _conv.execute_ops(slots, ((name, dest, left, right),))


def _clamp(cx, tile, op, value):
    cx.ops.append((op, tile.ref(), tile.ref(), value))
    cx.instructions["Vector"] += 1


def _cone(cx, toward, direction, cutoff, exponent):
    cosine = emit_dot3(cx, direction, toward)
    cx.issue("neg", cosine, cosine)
    limit = 0. if cutoff == 90 else cos(radians(cutoff))
    inside = cx.binary("ge", cosine, limit)
    if exponent == 0:
        cx.release(cosine)
        return inside
    _clamp(cx, cosine, "max", 0.)
    _clamp(cx, cosine, "min", 1.)
    power = cx.binary("fill", cosine, exponent)
    factor = cx.temp(*cosine.shape)
    cx.ops.append(("power", factor.ref(), cosine.ref(), power.ref()))
    cx.instructions["GpSimd"] += 1
    cx.release(power)
    cx.release(cosine)
    result = cx.select(inside, factor, 0.)
    cx.release(inside)
    cx.release(factor)
    return result


def _positional(cx, source, attenuation):
    delta = cx.binary("sub", source, cx.fields["position"])
    squared = emit_dot3(cx, delta, delta)
    zero = cx.binary("fill", squared, 0.)
    positive = cx.binary("greater", squared, zero)
    safe = cx.select(positive, squared, 1.)
    inverse = emit_rsqrt(cx, safe)
    cx.release(safe)
    cx.release(positive)
    for axis in range(3):
        cx.issue("mul", delta.cols(axis), delta.cols(axis), inverse)
    distance = cx.binary("mul", squared, inverse) if attenuation is not None else None
    cx.release(squared)
    cx.release(inverse)
    if distance is None:
        cx.release(zero)
        return delta, None
    constant, linear, quadratic = map(float, attenuation)
    divisor = cx.binary("scale", distance, quadratic)
    cx.issue("offset", divisor, divisor, linear)
    cx.issue("mul", divisor, divisor, distance)
    cx.issue("offset", divisor, divisor, constant)
    cx.release(distance)
    positive = cx.binary("greater", divisor, zero)
    cx.release(zero)
    weight = emit_recip_or(cx, divisor, positive, 0., seed=lambda ctx, value: ctx.binary("recip_exact", value),
                           steps=0)
    cx.release(divisor)
    cx.release(positive)
    return delta, weight


def emit(cx, model):
    """Broadcast one world pose over all surface rows, retaining light order."""
    fields = cx.fields
    rows = fields["position"].shape[0]
    total = cx.temp(rows, 3)
    cx.issue("fill", total, total, 0.)
    if not len(model.light_type):
        return (total,)
    per_light = cx.temp(rows, 3 * len(model.light_type))
    ones = cx.binary("fill", total, 1.)
    for index, kind in enumerate(model.light_type):
        if kind not in (_SPOT, _DIRECTIONAL, _POINT):
            raise NotImplementedError(f"unsupported light_type: {kind}")
        rgb = per_light.cols(3 * index, 3)
        cx.issue("fill", rgb, rgb, 0.)
        if not model.light_active[index]:
            continue
        weight = None
        if kind == _DIRECTIONAL:
            toward = cx.binary("mul_rows", ones, fields["light_xdir"].rows(index, 1))
            cx.issue("neg", toward, toward)
        else:
            source = cx.binary("mul_rows", ones, fields["light_xpos"].rows(index, 1))
            attenuation = getattr(model, "light_attenuation", None)
            toward, weight = _positional(cx, source, None if attenuation is None else attenuation[index])
            cx.release(source)
            if kind == _SPOT:
                cutoffs = getattr(model, "light_cutoff", None)
                cutoff = 45. if cutoffs is None else float(cutoffs[index])
                if cutoff != 180:
                    exponents = getattr(model, "light_exponent", None)
                    exponent = 10. if exponents is None else float(exponents[index])
                    direction = cx.binary("mul_rows", ones, fields["light_xdir"].rows(index, 1))
                    cone = _cone(cx, toward, direction, cutoff, exponent)
                    if weight is None:
                        weight = cone
                    else:
                        cx.issue("mul", weight, weight, cone)
                        cx.release(cone)
                    cx.release(direction)
        lambert = emit_dot3(cx, fields["normal"], toward)
        cx.release(toward)
        _clamp(cx, lambert, "max", 0.)
        if weight is not None:
            cx.issue("mul", lambert, lambert, weight)
            cx.release(weight)
        for channel, color in enumerate(model.light_diffuse[index]):
            value = cx.binary("scale", fields["material_diffuse"].cols(channel), float(color))
            cx.issue("mul", value, value, lambert)
            cx.issue("copy_if", rgb.cols(channel), value, fields["valid"])
            cx.release(value)
        cx.release(lambert)
        cx.issue("add", total, total, rgb)
    cx.release(ones)
    return per_light, total


class DiffuseKernel(_conv.Kernel):
    def simulate(self, data):
        if any(getattr(data, name).dtype != np.float32 for name in self.reads if name != "valid"):
            raise TypeError("kernel simulation requires float32")
        shape = data.valid.shape
        count = self.shapes[4][2] if len(self.output_names) == 2 else 0
        per_light = np.empty((*shape, count, 3), np.float32)
        total = np.empty((*shape, 3), np.float32)
        if not data.valid.size:
            return per_light, total
        batch = 128 * self.G
        targets = (per_light, total) if count else (total,)
        for number, args in enumerate(self.batches(data)):
            outputs = self.simulate_batch(*args)
            for target, output in zip(targets, outputs, strict=True):
                rows = target[number * batch:(number + 1) * batch]
                rows[:] = output.reshape(batch, *target.shape[1:])[:len(rows)]
        return per_light, total


def build(m, G=1, *, rows=1):
    """Specialize only static model parameters and the flattened surface count."""
    cx = _conv.Context(G)
    count = len(m.light_type)
    names = BINDING.reads if count else BINDING.reads[:4]
    for name in names:
        size = count if name.startswith("light_") else rows
        cx.fields[name] = cx.temp(size, 1, nl.int32) if name == "valid" else cx.temp(size, 3)
    targets = tuple(tile.slot for tile in emit(cx, m))
    shapes, types, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    inputs = len(names)

    @nki.jit
    def kernel(position, normal, valid, material_diffuse, light_xpos=None, light_xdir=None):
        args = (position, normal, valid, material_diffuse, light_xpos, light_xdir)
        slots = [nl.ndarray(shape, types[num], buffer=nl.sbuf) for num, shape in enumerate(shapes)]
        for num in range(inputs):
            nisa.dma_copy(dst=slots[num], src=args[num])
        _execute(slots, ops)
        results = tuple(nl.ndarray(shapes[slot], nl.float32, buffer=nl.shared_hbm) for slot in targets)
        for num, slot in enumerate(targets):
            nisa.dma_copy(dst=results[num], src=slots[slot])
        return results

    cx.instructions["DMA"] = inputs + len(targets)
    return DiffuseKernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions, cx.slot_bytes,
                         kernel, shapes[:inputs], tuple(np.int32 if name == "valid" else np.float32 for name in names),
                         names, BINDING.writes if count else ("total",))


def run(position, normal, valid, material_diffuse, *, light_xpos, light_xdir, light_type, light_active,
        light_diffuse, light_attenuation=None, light_cutoff=None, light_exponent=None, G=1):
    """Like the reference, using float32 NKI simulation and batches of 128*G environments."""
    data = SimpleNamespace(nenv=len(valid), position=position, normal=normal, valid=valid,
                           material_diffuse=material_diffuse, light_xpos=light_xpos, light_xdir=light_xdir)
    model = SimpleNamespace(light_type=light_type, light_active=light_active, light_diffuse=light_diffuse,
                            light_attenuation=light_attenuation, light_cutoff=light_cutoff,
                            light_exponent=light_exponent)
    return build(model, G, rows=prod(valid.shape[1:]) if valid.size else 1).simulate(data)
