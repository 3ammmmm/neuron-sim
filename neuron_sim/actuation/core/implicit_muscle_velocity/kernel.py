"""Resident muscle force slopes and dense implicitfast velocity derivative."""

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.runtime import conv
from neuron_sim.actuation.core.muscle import _Curve, _parameters
from neuron_sim.rigid.integrators.integrate_implicit.kernel import _clip, _entry
from neuron_sim.actuation.core.implicit_muscle_velocity.static import READS, muscle_tables
from neuron_sim.types import BiasType, Binding, DisableBit, DynType

BINDING = Binding('implicit_muscle_velocity', READS, ('slopes', 'matrix'))


def _gain_velocity(curve, model, index, out):
    (start, inv_length, base, force, upper, inv_upper, low, lower, high, inv_left, inv_lower,
     inv_right, inv_speed, _, threshold, inv_threshold) = map(float, _parameters(model, 'gain', index))
    fields = curve.cx.fields
    op, choose = curve.op, curve.choose
    relative = op('offset', _entry(fields['actuator_length'], out), -start)
    length = op('offset', op('scale', relative, inv_length), base)
    zero = op('fill', length, 0.)

    def quadratic(center, inverse, inner):
        distance = op('scale', op('offset', length, -center), inverse)
        square = op('mul', distance, distance)
        return op('offset', op('scale', square, -.5), 1.) if inner else op('scale', square, .5)

    left = choose(op('le', length, lower), quadratic(low, inv_left, False), quadratic(1., inv_lower, True))
    right = choose(op('le', length, upper), quadratic(1., inv_upper, True), quadratic(high, inv_right, False))
    active = choose(op('le', length, 1.), left, right)
    active = choose(op('lt', length, low), zero, choose(op('le', length, high), active, zero))
    speed = op('scale', _entry(fields['actuator_velocity'], out), inv_speed)
    shortening = op('offset', op('scale', speed, 2.), 2.)
    stretching = op('scale', op('offset', speed, -threshold), -2 * inv_threshold)
    slope = choose(op('le', speed, 0.), shortening, choose(op('le', speed, threshold), stretching, zero))
    slope = choose(op('le', speed, -1.), zero, slope)
    return op('scale', op('mul', op('scale', active, force), slope), inv_speed)


def _activation(curve, model, index):
    cx = curve.cx
    kind = model.actuator_dyntype[index]
    if kind == DynType.NONE:
        address = model.actuator_ctrladr[index]
        value = curve.op('copy', _entry(cx.fields['ctrl'], address))
        if not model.opt.disableflags & DisableBit.CLAMPCTRL and model.actuator_ctrllimited[address]:
            _clip(cx, value, model.actuator_ctrlrange[address])
        return value
    address = model.actuator_actadr[index]
    value = _entry(cx.fields['act'], address)
    if model.actuator_actearly[index]:
        step = np.float32(model.opt.timestep)
        if kind == DynType.FILTEREXACT:
            tau = np.maximum(model.actuator_dynprm[index, 0], 1e-15)
            step = tau * (1 - np.exp(-step / tau))
        delta = curve.op('scale', _entry(cx.fields['act_dot'], address), float(step))
        value = curve.op('add', value, delta)
        if model.actuator_actlimited[index]:
            _clip(cx, value, model.actuator_actrange[index])
    return value


def _effective(cx, model, record, dst):
    index, out, joint, tendon = record
    curve = _Curve(cx)
    gain = _gain_velocity(curve, model, index, out)
    cx.issue('mul', dst, gain, _activation(curve, model, index))
    if model.actuator_biastype[index] == BiasType.AFFINE:
        cx.issue('offset', dst, dst, float(model.actuator_biasprm[index, 2]))
    forces = cx.fields['actuator_force']

    def limit(force, lower, upper):
        zero = curve.op('fill', dst, 0.)
        for op, bound in (('le', lower), ('ge', upper)):
            cx.issue('copy_if', dst, zero, curve.op(op, force, float(bound)))

    if model.actuator_forcelimited[index]:
        limit(_entry(forces, out), *model.actuator_forcerange[index])
    if joint is not None:
        limit(_entry(cx.fields['qfrc_actuator'], model.jnt_dofadr[joint]), *model.jnt_actfrcrange[joint])
    if tendon is not None:
        target, owners = tendon
        total = curve.op('fill', dst, 0.)
        for owner in owners:
            cx.issue('add', total, total, _entry(forces, owner))
        lower, upper = model.tendon_actfrcrange[target]
        limit(total, lower + 1e-5 * abs(lower), upper - 1e-5 * abs(upper))
    for tile in curve.temps:
        cx.release(tile)


def emit(cx, model, constants=()):
    """Write caller-owned slopes and matrix without modifying any input tile."""
    model = model.cast(np.float32)
    slopes, matrix = (cx.fields[name] for name in BINDING.writes)
    cx.issue('fill', slopes, slopes, 0.)
    cx.issue('fill', matrix, matrix, 0.)
    for record in muscle_tables(model):
        out = record[1]
        slope = _entry(slopes, out)
        _effective(cx, model, record, slope)
        if not model.nv:
            continue
        moment = _entry(cx.fields['actuator_moment'], out)
        column = cx.temp(model.nv, 1)
        for axis in range(model.nv):
            cx.issue('copy', _entry(column, axis), moment.cols(axis))
        weighted = cx.binary('mul_rows', column, slope)
        for axis in range(model.nv):
            cx.issue('mul_rows', column, weighted, moment.cols(axis))
            cx.issue('add', matrix.cols(axis), matrix.cols(axis), column)
        cx.release(weighted)
        cx.release(column)
    return slopes, matrix


class MuscleKernel(conv.Kernel):
    def simulate(self, d):
        if d.dtype != np.float32:
            raise TypeError('kernel simulation requires float32 Data')
        nv = d.qfrc_actuator.shape[1]
        outputs = (np.empty_like(d.actuator_force), np.empty((d.nenv, nv, nv), np.float32))
        for batch, args in enumerate(self.batches(d)):
            start = batch * 128 * self.G
            for dst, src in zip(outputs, self.simulate_batch(*args), strict=True):
                view = dst[start:start + 128 * self.G]
                if view.size:
                    view[:] = src.reshape(-1, *dst.shape[1:])[:len(view)]
        return outputs


def _build(model, group):
    cx = conv.Context(group)
    sizes = ((model.nout,), (model.nout,), (model.nout, model.nv), (model.na,), (model.na,),
             (model.nu,), (model.nout,), (model.nv,))
    inputs = {name: tail for name, tail in zip(READS, sizes, strict=True) if all(tail)}
    for name, tail in inputs.items():
        cx.fields[name] = cx.temp(tail[0], tail[1] if len(tail) == 2 else 1)
    nout, nv = max(1, model.nout), max(1, model.nv)
    cx.fields['slopes'] = cx.temp(nout, 1)
    cx.fields['matrix'] = cx.temp(nv, nv)
    destinations = tuple(tile.slot for tile in emit(cx, model))
    shapes, ops = tuple(cx.shapes), tuple(cx.ops)
    output_shapes = ((128, group, nout), (128, group, nv, nv))
    input_shapes = tuple((128, group, *tail) for tail in inputs.values())
    cx.instructions['DMA'] += len(inputs) + 2

    @nki.jit
    def muscle_velocity(first=None, second=None, third=None, fourth=None, fifth=None, sixth=None,
                        seventh=None, eighth=None):
        fields = (first, second, third, fourth, fifth, sixth, seventh, eighth)
        slots = [nl.ndarray(shape, dtype=nl.float32, buffer=nl.sbuf) for shape in shapes]
        for index in range(len(input_shapes)):
            nisa.dma_copy(dst=slots[index], src=fields[index].reshape(shapes[index]))
        conv.execute_ops(slots, ops)
        outputs = []
        for index, source in enumerate(destinations):
            result = nl.ndarray(output_shapes[index], dtype=nl.float32, buffer=nl.shared_hbm)
            nisa.dma_copy(dst=result, src=slots[source].reshape(output_shapes[index]))
            outputs.append(result)
        return tuple(outputs)

    return MuscleKernel(BINDING.segment, READS, BINDING.writes, group, cx.instructions, cx.peak,
                        muscle_velocity, input_shapes, input_names=tuple(inputs))


def build(m, G=1):
    if type(G) is not int or G < 1:
        raise ValueError('G must be a positive integer')
    return m.cache((__name__, G), lambda: _build(m.cast(np.float32), G))


def sbuf_bytes(m, G=1):
    return build(m, G).sbuf_peak
