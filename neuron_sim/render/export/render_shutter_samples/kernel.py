"""Runtime two-frame shutter sampling for an external renderer."""

from collections import namedtuple
from dataclasses import dataclass, field

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.runtime import conv as _conv
from neuron_sim.primitives.vector_math import kernel as _math
from neuron_sim.primitives.prim_recip import emit_recip_or
from neuron_sim.primitives.prim_trig import emit_acos
from neuron_sim.types import Binding, make_data_class

BINDING = Binding('render_shutter_samples',
                  ('time', 'instance_id', 'xpos', 'xquat', 'previous_time', 'previous_id',
                   'previous_xpos', 'previous_xquat', 'shutter_open', 'shutter_close', 'fractions', 'reset'),
                  ('time', 'instance_id', 'xpos', 'xquat', 'world', 'valid', 'history_valid'))
ShutterSamples = namedtuple('ShutterSamples', BINDING.writes)
_Inputs = make_data_class(BINDING.reads)


@dataclass(frozen=True)
class ShutterSpec:
    current: int
    previous: int
    cameras: int
    samples: int
    _kernels: dict = field(default_factory=dict, compare=False)

    def cache(self, key, factory):
        if key not in self._kernels:
            self._kernels[key] = factory()
        return self._kernels[key]


def bind(current, previous, shutter_open, shutter_close, fractions, reset=False):
    """Only capacities specialize the program. Clocks and poses travel as float32."""
    nenv, size = current.instance_id.shape
    fields = []
    for frame in (current, previous):
        ids = frame.instance_id
        if (ids.ndim != 2 or ids.shape[0] != nenv or ids.dtype.kind not in 'iu'
                or (ids < -1).any() or (ids > 2147483647).any()):
            raise ValueError('expected int32-compatible instance IDs')
        for row in ids:
            active = row[row >= 0]
            if len(set(active)) != len(active):
                raise ValueError('duplicate instance ID')
        for value, width in ((frame.xpos, 3), (frame.xquat, 4)):
            if value.shape != (*ids.shape, width) or value.dtype != np.float32:
                raise ValueError('expected float32 per-instance pose')
        fields.extend((np.broadcast_to(np.asarray(frame.time, np.float32), (nenv,)), ids, frame.xpos, frame.xquat))
    intervals = (np.asarray(shutter_open, np.float64), np.asarray(shutter_close, np.float64))
    cameras = next((value.shape[-1] for value in intervals if value.ndim and value.shape[-1] != 1), 1)
    opened, closed = (np.broadcast_to(value, (nenv, cameras)) for value in intervals)
    fractions = np.asarray(fractions, dtype=np.float64)
    if (closed < opened).any():
        raise ValueError('expected ordered intervals (E,C)')
    if fractions.ndim != 1 or not fractions.size or ((fractions < 0) | (fractions > 1)).any():
        raise ValueError('expected sample fractions in [0,1]')
    opened, closed, fractions = (value.astype(np.float32) for value in (opened, closed, fractions))
    if not all(np.isfinite(value).all() for value in (fields[0], fields[4], opened, closed, fractions)):
        raise ValueError('expected finite clocks')
    spec = ShutterSpec(size, previous.instance_id.shape[1], opened.shape[1], fractions.size)
    return spec, _Inputs(nenv, np.float32, *fields, opened, closed, np.broadcast_to(fractions, (nenv, fractions.size)),
                         np.broadcast_to(np.asarray(reset, bool), (nenv,)))


@dataclass(kw_only=True)
class ShutterKernel(_conv.Kernel):
    spec: ShutterSpec

    def batches(self, data):
        batch = 128 * self.G
        for start in range(0, data.nenv, batch):
            rows = np.arange(start, start + batch)
            rows[rows >= data.nenv] = 0
            args = []
            for name, shape, dtype in zip(self.reads, self.shapes, self.dtypes, strict=True):
                value = getattr(data, name)
                if value.size:
                    args.append(np.ascontiguousarray(value[rows], dtype).reshape(shape))
                else:
                    args.append(np.full(shape, -1 if dtype == np.int32 else 0, dtype))
            yield tuple(args)

    def execute(self, data, launch):
        spec = self.spec
        size, cams, samples = spec.current, spec.cameras, spec.samples
        if (data.dtype != np.float32 or data.instance_id.shape != (data.nenv, size)
                or data.previous_id.shape != (data.nenv, spec.previous)
                or data.shutter_open.shape != (data.nenv, cams) or data.fractions.shape != (data.nenv, samples)):
            raise ValueError('input does not match shutter specialization')
        clocks = (cams, samples)
        poses = (*clocks, size)
        tails = (clocks, (size,), (*poses, 3), (*poses, 4), (*poses, 4, 4), poses, (size,))
        types = (np.float64, data.instance_id.dtype, np.float32, np.float32, np.float32, bool, bool)
        outputs = [np.empty((data.nenv, *tail), dtype) for tail, dtype in zip(tails, types, strict=True)]
        batch = 128 * self.G
        for index, args in enumerate(self.batches(data)):
            for target, result in zip(outputs, launch(*args), strict=True):
                part = target[index * batch:(index + 1) * batch]
                if part.size:
                    part[:] = result.reshape(batch, *part.shape[1:])[:len(part)]
        return ShutterSamples(*outputs)

    def simulate(self, data):
        return self.execute(data, self.simulate_batch)


def _execute(slots, ops):
    for kind, dest, left, right in ops:
        if kind == 'equal_id':
            nisa.tensor_tensor(dst=_conv._view(slots, dest), data1=_conv._view(slots, left),
                               data2=_conv._view(slots, right), op=nl.equal, engine=nisa.engine.gpsimd)
        elif kind == 'expand':
            dst = _conv._view(slots, dest)
            src = _conv._view(slots, left)
            nisa.tensor_copy(dst=dst, src=src.broadcast(right, dst.shape[right]), engine=nisa.vector_engine)
        else:
            _conv.execute_ops(slots, ((kind, dest, left, right),))


def _expand(cx, source, count, axis=2):
    shape = (count, source.shape[1]) if axis == 2 else (source.shape[0], count)
    result = cx.temp(*shape, cx.dtypes[source.slot])
    cx.ops.append(('expand', result.ref(), source.ref(), axis))
    cx.instructions['Vector'] += 1
    return result


def _usable(cx, ids, pose):
    exponent = cx.binary('mask_bits', pose, 0x7f800000)
    finite = cx.binary('lt', exponent, float('inf'))
    valid = cx.temp(ids.shape[0], 1)
    cx.issue('min_cols', valid, finite)
    nonempty = cx.binary('lt', cx.binary('signbit', ids), 1.)
    zero = cx.binary('le', cx.binary('abs', pose.cols(3, 4)), 0.)
    all_zero = cx.temp(*valid.shape)
    cx.issue('min_cols', all_zero, zero)
    return cx.binary('mul', cx.binary('mul', valid, nonempty), cx.binary('lt', all_zero, 1.))


def _match(cx, current, previous, continuous):
    fields = cx.fields
    ids = fields['instance_id']
    pose = _math._join(cx, fields['xpos'], fields['xquat'])
    old = _math._join(cx, fields['previous_xpos'], fields['previous_xquat'])
    active = _usable(cx, ids, pose)
    usable = _usable(cx, fields['previous_id'], old)
    clean = cx.select(_expand(cx, active, 7, 3), pose, 0.)
    allowed = cx.binary('mul_rows', active, continuous)
    history = cx.binary('fill', active, 0.)
    source = cx.binary('copy', clean)
    for slot in range(previous):
        key = _expand(cx, fields['previous_id'].rows(slot, 1), current)
        equal = cx.temp(current, 1, nl.int32)
        cx.ops.append(('equal_id', equal.ref(), ids.ref(), key.ref()))
        cx.instructions['GpSimd'] += 1
        hit = cx.binary('copy', equal)
        cx.issue('mul_rows', hit, hit, usable.rows(slot, 1))
        cx.issue('mul', hit, hit, allowed)
        cx.issue('add', history, history, hit)
        mask = _expand(cx, hit, 7, 3)
        candidate = _expand(cx, old.rows(slot, 1), current)
        cx.issue('copy_if', source, candidate, mask)
        _math._release(cx, key, equal, hit, mask, candidate)
    return clean, source, active, history


def _dominant_negative(cx, quat):
    largest = cx.binary('copy', quat.cols(0))
    for col in range(1, 4):
        take = cx.binary('greater', cx.binary('abs', quat.cols(col)), cx.binary('abs', largest))
        cx.issue('copy_if', largest, quat.cols(col), take)
    return cx.binary('lt', largest, 0.)


def _arc(cx, start, end):
    dot = cx.temp(start.shape[0], 1)
    _math._products(cx, dot, ((start.cols(col), end.cols(col)) for col in range(4)))
    magnitude = cx.binary('abs', dot)
    tie_flip = cx.binary('abs', cx.binary('sub', _dominant_negative(cx, start), _dominant_negative(cx, end)))
    flip = cx.select(cx.binary('le', magnitude, 0.), tie_flip, cx.binary('lt', dot, 0.))
    aligned = cx.select(_expand(cx, flip, 4, 3), cx.binary('neg', end), end)
    return aligned, emit_acos(cx, magnitude)


def _clock(cx, cameras, samples):
    fields = cx.fields
    op = cx.binary
    indices = [camera for camera in range(cameras) for _ in range(samples)]
    opened, closed = (_conv.gather_static(cx, fields[name], indices) for name in ('shutter_open', 'shutter_close'))
    fraction = _conv.gather_static(cx, fields['fractions'], list(range(samples)) * cameras)
    time = op('add', opened, op('mul', fraction, op('sub', closed, opened)))
    cx.issue('copy_if', time, closed, op('ge', fraction, 1.))
    start, stop = fields['previous_time'], fields['time']
    continuous = op('mul', op('greater', stop, start), op('lt', op('copy', fields['reset']), 1.))
    inverse = emit_recip_or(cx, op('sub', stop, start), continuous, 0.)
    elapsed = op('sub', time, _expand(cx, start, len(indices)))
    weight = op('mul_rows', elapsed, inverse)
    weight = cx.select(op('le', elapsed, 0.), op('fill', weight, 0.), weight)
    weight = cx.select(op('greater', _expand(cx, stop, len(indices)), time), weight, 1.)
    return time, continuous, weight


def emit(cx, current, previous, cameras, samples):
    """Match once per commit, then interpolate flattened camera/sample/slot rows."""
    time, continuous, weight = _clock(cx, cameras, samples)
    clean, source, active, history = _match(cx, current, previous, continuous)
    start = _math._normalize_quat(cx, source.cols(3, 4))
    end = _math._normalize_quat(cx, clean.cols(3, 4))
    aligned, angle = _arc(cx, start, end)
    times = cameras * samples
    rows = times * current
    op = cx.binary

    def repeat(tile):
        return _conv.gather_static(cx, tile, list(range(current)) * times)

    def mix(left, right, before, after):
        return op('add', _math._scale(cx, left, repeat(before)), _math._scale(cx, right, repeat(after)))

    blend = _conv.gather_static(cx, weight, [index for index in range(times) for _ in range(current)])
    blend = cx.select(repeat(history), blend, 1.)
    rest = op('offset', op('neg', blend), 1.)
    pos = mix(rest, blend, source.cols(0, 3), clean.cols(0, 3))
    angles = repeat(angle)
    linear = op('le', angles, 0.)

    def coefficient(part):
        return cx.select(linear, part, op('sin', op('mul', part, angles)))

    quat = _math._normalize_quat(cx, mix(coefficient(rest), coefficient(blend), start, aligned))
    for mask, endpoint in ((op('le', blend, 0.), start), (op('ge', blend, 1.), end)):
        cx.issue('copy_if', quat, repeat(endpoint), _expand(cx, mask, 4, 3))
    valid = repeat(active)
    quat = cx.select(_expand(cx, valid, 4, 3), quat, 0.)
    rotation = _math.emit_quat_to_mat(cx, quat)
    world = cx.temp(rows, 16)
    for axis in range(3):
        cx.issue('copy', world.cols(4 * axis, 3), rotation.cols(3 * axis, 3))
        cx.issue('copy', world.cols(4 * axis + 3), pos.cols(axis))
    cx.issue('fill', world.cols(12, 3), world.cols(12, 3), 0.)
    cx.issue('copy', world.cols(15), valid)
    flags = []
    for mask in (valid, history):
        flag = cx.temp(*mask.shape, nl.int32)
        cx.issue('copy', flag, mask)
        flags.append(flag)
    return time, cx.fields['instance_id'], pos, quat, world, *flags


def _build(spec, group):
    cx = _conv.Context(group)
    current, previous, cameras = (max(1, count) for count in (spec.current, spec.previous, spec.cameras))
    sizes = ((1, 1), (current, 1), (current, 3), (current, 4), (1, 1), (previous, 1), (previous, 3),
             (previous, 4), (cameras, 1), (cameras, 1), (spec.samples, 1), (1, 1))
    types = tuple(np.int32 if name.endswith('_id') or name == 'reset' else np.float32 for name in BINDING.reads)
    for name, size, dtype in zip(BINDING.reads, sizes, types, strict=True):
        cx.fields[name] = cx.temp(*size, nl.int32 if dtype == np.int32 else nl.float32)
    outputs = emit(cx, current, previous, cameras, spec.samples)
    targets = tuple(tile.slot for tile in outputs)
    shapes, dtypes, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    cx.instructions['DMA'] = len(sizes) + len(targets)

    @nki.jit
    def kernel(time, instance_id, xpos, xquat, previous_time, previous_id, previous_xpos, previous_xquat,
               shutter_open, shutter_close, fractions, reset):
        inputs = (time, instance_id, xpos, xquat, previous_time, previous_id, previous_xpos, previous_xquat,
                  shutter_open, shutter_close, fractions, reset)
        slots = [nl.ndarray(shapes[num], dtypes[num], buffer=nl.sbuf) for num in range(len(shapes))]
        for num in range(len(inputs)):
            nisa.dma_copy(dst=slots[num], src=inputs[num])
        _execute(slots, ops)
        results = tuple(nl.ndarray(shapes[num], dtypes[num], buffer=nl.shared_hbm) for num in targets)
        for index, num in enumerate(targets):
            nisa.dma_copy(dst=results[index], src=slots[num])
        return results

    if cx.slot_bytes > _conv.CAPACITY:
        raise _conv.CapacityError(f'{cx.slot_bytes} bytes/partition exceeds {_conv.CAPACITY}')
    return ShutterKernel(BINDING.segment, BINDING.reads, BINDING.writes, group, cx.instructions, cx.slot_bytes,
                         kernel, shapes[:len(sizes)], types, spec=spec)


def build(m: ShutterSpec, G=1) -> ShutterKernel:
    return m.cache((__name__, G), lambda: _build(m, G))
