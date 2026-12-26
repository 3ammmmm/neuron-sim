"""Runtime speed/command calibration inversion on resident drive tiles."""

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.runtime import conv as _conv
from neuron_sim.primitives.prim_recip import emit_recip
from neuron_sim.types import Binding, make_data_class

BINDING = Binding('drive_inverse_map',
                  ('actuator_velocity', 'target', 'previous', 'speed', 'command', 'torque',
                   'valid', 'dt', 'rise', 'fall'), ('ctrl', 'actuator_force', 'residual'))
_Data = make_data_class(BINDING.reads + BINDING.writes)


def bind(actuator_velocity, target, previous, speed, command, torque, *, valid=True, dt=1, rise=None, fall=None):
    """Return a float32 Data for Kernel.batches and Kernel.simulate; -1 encodes an unrestricted rate.

    The outputs ctrl, actuator_force and residual are empty host arrays shaped like previous.
    """
    nenv, nu = previous.shape
    if any(array.dtype != np.float32 for array in (actuator_velocity, target, previous, speed, command, torque)):
        raise TypeError('expected float32 state and calibration')
    if actuator_velocity.shape != previous.shape or target.shape != previous.shape:
        raise ValueError('expected matching state shapes')
    if speed.shape[0] != nu or command.shape[0] != nu or torque.shape != (nu, speed.shape[1], command.shape[1]):
        raise ValueError('inconsistent drive calibration shapes')
    if np.asarray(valid).dtype != np.bool_:
        raise ValueError('expected boolean interval mask')
    intervals = np.broadcast_to(valid, (nu, command.shape[1] - 1))

    def shared(array):
        return np.broadcast_to(array, (nenv, *array.shape))

    def rate(value):
        return np.broadcast_to(np.asarray(-1 if value is None else value, np.float32), previous.shape)

    return _Data(nenv, np.float32, actuator_velocity, target, previous, shared(speed), shared(command),
                 shared(torque), shared(intervals), np.broadcast_to(np.asarray(dt, np.float32), previous.shape),
                 rate(rise), rate(fall), *(np.empty_like(previous) for _ in BINDING.writes))


def emit(cx, fields):
    """Scan in increasing command order, retaining the first exact tie."""
    speed, command, torque = (fields[name] for name in ('speed', 'command', 'torque'))
    velocity, target, previous = (fields[name] for name in BINDING.reads[:3])
    nu, nc = command.shape
    scratch = []

    def keep(tile):
        scratch.append(tile)
        return tile

    def clear(mark=0):
        while len(scratch) > mark:
            cx.release(scratch.pop())

    def reciprocal(value):
        return keep(emit_recip(cx, value, seed=lambda ctx, arg: ctx.binary('recip_exact', arg), steps=0))

    def op(kind, left, right=None):
        return keep(cx.binary(kind, left, right))

    def choose(mask, yes, no):
        return keep(cx.select(mask, yes, no))

    def minimum(left, right):
        return choose(op('greater', left, right), right, left)

    def maximum(left, right):
        return choose(op('greater', right, left), right, left)

    def clip(value, low, high):
        return minimum(maximum(value, low), high)

    def equal(left, right):
        return op('le', op('abs', op('sub', left, right)), 0.)

    def lerp(left, right, weight):
        rest = op('offset', op('neg', weight), 1.)
        value = op('add', op('mul', rest, left), op('mul', weight, right))
        return choose(equal(left, right), left, value)

    def fraction(value, start, end, inverse):
        ratio = op('mul', op('sub', value, start), inverse)
        return choose(equal(value, end), op('fill', end, 1.), ratio)

    lower = op('copy', speed.cols(0))
    upper = op('copy', speed.cols(1))
    first = op('copy', torque.cols(0, nc))
    second = op('copy', torque.cols(nc, nc))
    for row in range(1, speed.shape[1] - 1):
        above = cx.binary('greater', velocity, speed.cols(row))
        cx.issue('copy_if', lower, speed.cols(row), above)
        cx.issue('copy_if', upper, speed.cols(row + 1), above)
        for col in range(nc):
            cx.issue('copy_if', first.cols(col), torque.cols(row * nc + col), above)
            cx.issue('copy_if', second.cols(col), torque.cols((row + 1) * nc + col), above)
        cx.release(above)
    weight = fraction(clip(velocity, lower, upper), lower, upper, reciprocal(op('sub', upper, lower)))
    curve = cx.temp(nu, nc)
    mark = len(scratch)
    for col in range(nc):
        cx.issue('copy', curve.cols(col), lerp(first.cols(col), second.cols(col), weight))
        clear(mark)
    clear()

    def limit(name, kind, outer):
        rate = fields[name]
        bound = op(kind, previous, op('mul', rate, fields['dt']))
        return cx.select(op('lt', rate, 0.), outer, bound)

    floor = limit('fall', 'sub', command.cols(0))
    ceiling = limit('rise', 'add', command.cols(nc - 1))
    clear()
    found, error, distance, ctrl, force = (cx.binary('fill', previous, 0.) for _ in range(5))
    for index in range(nc - 1):
        start, end = command.cols(index), command.cols(index + 1)
        left, right = curve.cols(index), curve.cols(index + 1)
        low, high = maximum(start, floor), minimum(end, ceiling)
        legal = choose(fields['valid'].cols(index), op('le', op('sub', low, high), 0.), 0.)
        low, high = choose(legal, low, start), choose(legal, high, end)
        inverse = reciprocal(op('sub', end, start))
        bottom = lerp(left, right, fraction(low, start, end, inverse))
        top = lerp(left, right, fraction(high, start, end, inverse))
        goal = clip(target, minimum(bottom, top), maximum(bottom, top))
        delta = op('sub', right, left)
        flat = equal(left, right)
        slope_inverse = reciprocal(choose(flat, op('fill', delta, 1.), delta))
        root = lerp(start, end, op('mul', op('sub', goal, left), slope_inverse))
        root = choose(equal(goal, bottom), low, choose(equal(goal, top), high, root))
        candidate = clip(choose(flat, previous, root), low, high)
        miss = op('abs', op('sub', goal, target))
        travel = op('abs', op('sub', candidate, previous))
        better = choose(equal(error, miss), op('greater', distance, travel), op('greater', error, miss))
        take = choose(found, op('mul', legal, better), legal)
        actual = lerp(left, right, fraction(candidate, start, end, inverse))
        for dest, value in ((error, miss), (distance, travel), (ctrl, candidate), (force, actual)):
            cx.issue('copy_if', dest, value, take)
        cx.issue('copy_if', found, legal, legal)
        clear()
    for tile in (curve, floor, ceiling, found, error, distance):
        cx.release(tile)
    return ctrl, force, cx.binary('sub', target, force)


def build(m=None, G=1, *, nu=None, ns=None, nc=None):
    if m is not None:
        sizes = (m.nu if nu is None else nu, m.ns if ns is None else ns, m.nc if nc is None else nc)
        return m.cache((__name__, G, *sizes), lambda: build(G=G, nu=sizes[0], ns=sizes[1], nc=sizes[2]))
    if any(type(size) is not int for size in (nu, ns, nc)) or nu < 1 or min(ns, nc) < 2:
        raise ValueError('expected nu >= 1, ns and nc >= 2')
    cx = _conv.Context(G)
    widths = dict(speed=ns, command=nc, torque=ns * nc, valid=nc - 1)
    for name in BINDING.reads:
        cx.fields[name] = cx.temp(nu, widths.get(name, 1), nl.int32 if name == 'valid' else nl.float32)
    outputs = tuple(tile.slot for tile in emit(cx, cx.fields))
    if cx.slot_bytes > _conv.CAPACITY:
        raise _conv.CapacityError(f'{cx.slot_bytes} bytes/partition exceeds {_conv.CAPACITY}')
    shapes, types, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    count = len(BINDING.reads)
    cx.instructions['DMA'] += count + len(outputs)

    @nki.jit
    def kernel(actuator_velocity, target, previous, speed, command, torque, valid, dt, rise, fall):
        inputs = (actuator_velocity, target, previous, speed, command, torque, valid, dt, rise, fall)
        slots = [nl.ndarray(shapes[index], dtype=types[index], buffer=nl.sbuf) for index in range(len(shapes))]
        for index in range(count):
            nisa.dma_copy(dst=slots[index], src=inputs[index])
        _conv.execute_ops(slots, ops)
        result = []
        for index in outputs:
            out = nl.ndarray(shapes[index], dtype=nl.float32, buffer=nl.shared_hbm)
            nisa.dma_copy(dst=out, src=slots[index])
            result.append(out)
        return tuple(result)

    dtypes = tuple(np.int32 if name == 'valid' else np.float32 for name in BINDING.reads)
    return _conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions, cx.slot_bytes,
                        kernel, shapes[:count], dtypes)
