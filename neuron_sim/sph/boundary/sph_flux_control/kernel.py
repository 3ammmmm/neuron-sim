"""Batched SPH disk ownership and resident, multi-frame inlet control."""

from contextlib import contextmanager
from types import SimpleNamespace

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.runtime import conv as _conv
from neuron_sim.primitives.prim_recip import emit_div
from neuron_sim.types import Binding

BINDING = Binding('sph_flux_control', ('tracks', 'valid', 'disks', 'controls', 'dt', 'clock', 'last', 'history'),
                  ('events', 'ports', 'status'))
_SHIFTS = (0, 22, 44)
_STATE = ('deficit', 'integral', 'request')


@contextmanager
def _scratch(cx):
    live = set(range(len(cx.shapes))) - cx.free
    yield
    for slot in set(range(len(cx.shapes))) - live - cx.free:
        cx.release(_conv.Tile(slot, 0, cx.shapes[slot][2], 0, cx.shapes[slot][3]))


def _vector(cx, op, left, right):
    result = cx.temp(*left.shape)
    cx.ops.append((op, result.ref(), left.ref(), right.ref()))
    cx.instructions['Vector'] += 1
    return result


def _execute(slots, ops):
    for op, dest, left, right in ops:
        if op in ('eq', 'within', 'shift', 'project'):
            lhs = _conv._view(slots, left)
            rhs = _conv._view(slots, right)
            if rhs.shape[3] != lhs.shape[3]:
                rhs = rhs.broadcast(3, lhs.shape[3])
            func = nl.equal if op == 'eq' else nl.less_equal if op == 'within' else (
                nl.subtract if op == 'shift' else nl.multiply)
            nisa.tensor_tensor(dst=_conv._view(slots, dest), data1=lhs, data2=rhs, op=func, engine=nisa.vector_engine)
        else:
            _conv.execute_ops(slots, ((op, dest, left, right),))


def _advance(cx, clock, last, status):
    binary = cx.binary
    newer = binary('greater', clock.cols(0), last.cols(0))
    for index in (1, 2):
        current, old = clock.cols(index), last.cols(index)
        newer = cx.select(_vector(cx, 'eq', current, old), newer, binary('greater', current, old))
    keep = binary('lt', clock.cols(3), 1)
    update = binary('mul', newer, keep)
    cx.issue('copy', status.cols(3), update)
    for index in range(3):
        value = cx.temp(1, 1, nl.int32)
        cx.issue('copy', value, last.cols(index))
        cx.issue('copy_if', value, clock.cols(index), update)
        cx.issue('fill', status.cols(index), status.cols(index), -1)
        cx.issue('copy_if', status.cols(index), value, keep)
    return keep, update, binary('ge', last.cols(2), 0)


def _claim(cx, tracks, valid, disks, update, events):
    binary = cx.binary
    active = _vector(cx, 'project', valid, update)
    start = [cx.select(active, tracks.rows(index, 1), 0.) for index in range(3)]
    end = [cx.select(active, tracks.rows(index, 1), 0.) for index in range(3, 6)]
    mass = cx.select(active, tracks.rows(6, 1), 0.)
    delta = [binary('sub', end[axis], start[axis]) for axis in range(3)]
    first = binary('fill', mass, 2.)
    owner, direction = events.rows(0, 1), events.rows(1, 1)
    cx.issue('fill', owner, owner, -1)
    cx.issue('fill', direction, direction, 0)

    def sum3(terms):
        return binary('add', binary('add', terms[0], terms[1]), terms[2])

    for port in range(disks.shape[0]):
        with _scratch(cx):
            disk = disks.rows(port, 1)
            offsets = [[_vector(cx, 'shift', point[axis], disk.cols(axis)) for axis in range(3)]
                       for point in (start, end)]
            before, after = [sum3([_vector(cx, 'project', offset[axis], disk.cols(3 + axis)) for axis in range(3)])
                             for offset in offsets]
            sign = binary('sub', binary('le', before, 0.), binary('le', after, 0.))
            hit = binary('mul', active, binary('mul', sign))
            fraction = emit_div(cx, before, cx.select(hit, binary('sub', before, after), 1.))
            point = [binary('add', offsets[0][axis], binary('mul', fraction, delta[axis])) for axis in range(3)]
            inside = _vector(cx, 'within', sum3([binary('mul', value) for value in point]), binary('mul', disk.cols(6)))
            take = binary('mul', hit, binary('mul', inside, binary('greater', first, fraction)))
            cx.issue('copy_if', first, fraction, take)
            integer = cx.temp(*mass.shape, nl.int32)
            cx.issue('fill', integer, integer, port)
            cx.issue('copy_if', owner, integer, take)
            cx.issue('copy', integer, sign)
            cx.issue('copy_if', direction, integer, take)
    return binary('mul', mass, direction)


def _feedback(cx, values, dt, old, result, net, keep, update, initialized):
    binary = cx.binary
    target, applied, lower, upper, kp, ki = (values.cols(index) for index in range(6))
    deficit, integral, request = (old.cols(index) for index in range(3))
    desired = binary('mul', target, dt)
    error = binary('sub', desired, net)
    zero = binary('fill', error, 0.)
    positive, negative = binary('greater', error, zero), binary('greater', zero, error)

    def pushing(high, low):
        return binary('add', binary('mul', high, positive), binary('mul', low, negative))

    short = pushing(binary('greater', request, applied), binary('greater', applied, request))
    trial = cx.select(binary('mul', initialized, short), integral, binary('add', integral, error))
    command = binary('add', binary('add', desired, binary('mul', kp, error)), binary('mul', ki, trial))
    high, low = binary('greater', command, upper), binary('greater', lower, command)
    limited = cx.select(high, upper, cx.select(low, lower, command))
    new = (binary('add', deficit, error), cx.select(pushing(high, low), integral, trial), limited)
    for index, value in enumerate(new):
        cx.issue('copy', result.cols(index), cx.select(keep, cx.select(update, value, old.cols(index)), 0.))
    cx.issue('copy', result.cols(4), emit_div(cx, net, dt))


def emit(cx, model, constants):
    tracks, valid, disks, controls, dt, clock, last, history = (cx.fields[name] for name in BINDING.reads)
    events, ports, status = (cx.fields[name] for name in BINDING.writes)
    count = history.shape[0]
    for step in range(clock.shape[0]):
        with _scratch(cx):
            state = status.rows(step, 1)
            flags = _advance(cx, clock.rows(step, 1), last, state)
            claims = events.rows(2 * step, 2)
            signed = _claim(cx, tracks.rows(7 * step, 7), valid.rows(step, 1), disks.rows(step * count, count),
                            flags[1], claims)
            for port in range(count):
                with _scratch(cx):
                    index = step * count + port
                    result = ports.rows(index, 1)
                    match = _vector(cx, 'eq', claims.rows(0, 1), cx.binary('fill', signed, port))
                    net = result.cols(3)
                    cx.issue('sum_cols', net, cx.binary('mul', signed, match))
                    _feedback(cx, controls.rows(index, 1), dt.rows(step, 1), history.rows(port, 1), result, net, *flags)
            last, history = state.cols(0, 3), ports.rows(step * count, count).cols(0, 3)


def build(nparticle, nport, G=1, *, steps=1):
    """Specialize capacities only. Each step reads its predecessor directly from SBUF."""
    if any(type(size) is not int or size < 1 for size in (nparticle, nport, steps)):
        raise ValueError('expected positive physical capacities')
    cx = _conv.Context(G)
    rows = steps * nport
    layout = ((7 * steps, nparticle), (steps, nparticle), (rows, 7), (rows, 6), (steps, 1), (steps, 4),
              (1, 3), (nport, 3), (2 * steps, nparticle), (rows, 5), (steps, 4))
    integers = ('valid', 'clock', 'last', 'events', 'status')
    for name, shape in zip(BINDING.reads + BINDING.writes, layout, strict=True):
        cx.fields[name] = cx.temp(*shape, nl.int32 if name in integers else nl.float32)
    emit(cx, None, ())
    shapes, dtypes, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    outputs = tuple(cx.fields[name].slot for name in BINDING.writes)
    cx.instructions['DMA'] = len(layout)
    if cx.slot_bytes > _conv.CAPACITY:
        raise _conv.CapacityError('flux control exceeds SBUF capacity')

    @nki.jit
    def kernel(tracks, valid, disks, controls, dt, clock, last, history):
        slots = [nl.ndarray(shapes[idx], dtype=dtypes[idx], buffer=nl.sbuf) for idx in range(len(shapes))]
        for idx, source in enumerate((tracks, valid, disks, controls, dt, clock, last, history)):
            nisa.dma_copy(dst=slots[idx], src=source)
        _execute(slots, ops)
        results = []
        for idx in outputs:
            result = nl.ndarray(shapes[idx], dtype=dtypes[idx], buffer=nl.shared_hbm)
            nisa.dma_copy(dst=result, src=slots[idx])
            results.append(result)
        return tuple(results)

    inputs = tuple(np.int32 if name in integers else np.float32 for name in BINDING.reads)
    return _conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions, cx.slot_bytes,
                        kernel, shapes[:len(inputs)], inputs)


def _digits(frame):
    return np.stack([(frame >> shift) & 0x3fffff if shift < 44 else frame >> shift for shift in _SHIFTS], axis=-1)


def _pack(step, nenv, particles, count):
    start = np.asarray(step['start'])
    end, mass, center, normal, radius = (np.asarray(step[key], np.float32)
                                         for key in ('end', 'mass', 'center', 'normal', 'radius'))
    valid = np.asarray(step['valid'], bool)
    if (start.dtype != np.float32 or start.shape != (nenv, particles, 3) or end.shape != start.shape
            or mass.shape != (nenv, particles) or valid.shape != mass.shape):
        raise ValueError('expected matching float32 tracks and particle fields')
    if (center.shape != (count, 3) or normal.shape != center.shape or radius.shape != (count,)
            or not normal.any(axis=1).all() or (radius < 0).any()):
        raise ValueError('invalid disk geometry')
    disks = np.concatenate((center, normal, radius[:, None]), axis=1)
    controls = np.stack([np.broadcast_to(np.asarray(step[key], np.float32), (nenv, count))
                         for key in ('target', 'applied_mass', 'lower', 'upper', 'kp', 'ki')], axis=-1)
    dt = np.broadcast_to(np.asarray(step['dt'], np.float32), (nenv,))
    if (not all(np.isfinite(value).all() for value in (disks, controls, dt)) or (dt <= 0).any()
            or (controls[..., 2] > controls[..., 3]).any() or (controls[..., 4:] < 0).any()):
        raise ValueError('invalid disks or controls')
    frame = np.broadcast_to(step['frame'], (nenv,))
    if frame.dtype.kind != 'i' or (frame < 0).any():
        raise ValueError('expected nonnegative signed frame IDs')
    reset = np.broadcast_to(np.asarray(step.get('reset', False), bool), (nenv,))
    clock = np.concatenate((_digits(frame.astype(np.int64)), reset[:, None]), axis=1)
    tracks = np.concatenate((start, end, mass[..., None]), axis=2).transpose(0, 2, 1)
    if not particles:
        tracks = np.zeros((nenv, 7, 1), np.float32)
    if not count or not particles:
        valid = np.zeros((nenv, max(1, particles)), bool)
    if not count:
        disks = np.zeros((1, 7), np.float32)
        controls = np.zeros((nenv, 1, 6), np.float32)
    geometry = np.broadcast_to(disks, (nenv, *disks.shape))
    return tracks, valid[:, None], geometry, controls, dt[:, None, None], clock[:, None]


def run_steps(steps, history=None, *, G=1, launch=None):
    """Run a nonempty static sequence of flux-control input dictionaries, returning every step."""
    nenv, particles, _ = np.shape(steps[0]['start'])
    count = len(steps[0]['radius'])
    kernel = build(max(1, particles), max(1, count), G, steps=len(steps))
    packed = [_pack(step, nenv, particles, count) for step in steps]
    data = SimpleNamespace(nenv=nenv)
    for name, parts in zip(BINDING.reads[:6], zip(*packed, strict=True), strict=True):
        setattr(data, name, np.concatenate(parts, axis=1))
    last = np.full(nenv, -1, np.int64)
    data.history = np.zeros((nenv, max(1, count), 3), np.float32)
    if history is not None:
        last = history['frame']
        if (last.shape != (nenv,) or last.dtype != np.int64 or (last < -1).any()
                or any(history[key].shape != (nenv, count) or history[key].dtype != np.float32
                       or not np.isfinite(history[key]).all() for key in _STATE)):
            raise ValueError('incompatible flux history')
        data.history[:, :count] = np.stack([history[key] for key in _STATE], axis=-1)
    data.last = _digits(last)[:, None]
    batches = [kernel.simulate_batch(*args) if launch is None else launch(kernel, *args)
               for args in kernel.batches(data)]

    def unpack(field, shape, dtype):
        if not batches:
            return np.empty((len(steps), 0, *shape), dtype)
        parts = [batch[field].reshape(128 * G, len(steps), *shape) for batch in batches]
        return np.concatenate(parts)[:nenv].swapaxes(0, 1)

    results = []
    for events, ports, status in zip(unpack(0, (2, max(1, particles)), np.int32),
                                     unpack(1, (max(1, count), 5), np.float32),
                                     unpack(2, (4,), np.int32), strict=True):
        digits = status[:, :3].astype(np.int64)
        frame = (digits[:, 2] << 44) | ((digits[:, 1] & 0x3fffff) << 22) | (digits[:, 0] & 0x3fffff)
        state = {key: ports[:, :count, col] for col, key in enumerate(_STATE)}
        state['frame'] = frame
        results.append(dict(history=state, requested_mass=state['request'], updated=status[:, 3].astype(bool),
                            owner=events[:, 0, :particles].astype(np.int64),
                            direction=events[:, 1, :particles].astype(np.int8),
                            net_mass=ports[:, :count, 3], flux=ports[:, :count, 4]))
    return results


def run(start, end, mass, valid, center, normal, radius, target, dt, frame, applied_mass, lower, upper, kp, ki,
        history=None, reset=False, *, G=1):
    """Simulate a single float32 transport step with the reference's array interface."""
    step = dict(start=start, end=end, mass=mass, valid=valid, center=center, normal=normal, radius=radius,
                target=target, dt=dt, frame=frame, applied_mass=applied_mass, lower=lower, upper=upper,
                kp=kp, ki=ki, reset=reset)
    return run_steps([step], history, G=G)[0]
