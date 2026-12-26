"""Atomic mass edits and island wake-up on resident per-body tiles."""

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.runtime import conv as _conv
from neuron_sim.primitives.vector_math import kernel as _math
from neuron_sim.primitives.prim_recip import emit_div, emit_recip
from neuron_sim.types import Binding, Model, Option, make_data_class

BINDING = Binding('sleep_mass_change', (
    'body_island', 'dynamic', 'quiet_time', 'asleep', 'xpos', 'xquat', 'velocity', 'omega',
    'body_mass', 'body_ipos', 'body_inertia', 'selected', 'new_mass', 'new_ipos', 'new_inertia',
    'preserve_momentum', 'body_iquat'), (
    'body_mass', 'body_ipos', 'body_inertia', 'xpos', 'inertia', 'velocity', 'omega',
    'changed', 'bad', 'wake', 'quiet_time', 'asleep'))
_Data = make_data_class(dict.fromkeys(BINDING.reads + BINDING.writes))
_MASKS = ('dynamic', 'asleep', 'selected', 'preserve_momentum', 'changed', 'bad', 'wake')
_WIDTH = dict(xpos=3, xquat=4, velocity=3, omega=3, body_ipos=3, body_inertia=3, new_ipos=3,
              new_inertia=3, body_iquat=4)


def bind(body_island, dynamic, quiet_time, asleep, xpos, xquat, velocity, omega,
         body_mass, body_ipos, body_inertia, *, selected, new_mass, new_ipos, new_inertia,
         preserve_momentum, body_iquat=None):
    """Pack the array-only interface without deriving any physics on host."""
    fields = locals().copy()
    nenv, bodies = shape = body_island.shape
    if not bodies or body_island.dtype.kind != 'i':
        raise ValueError('expected signed island labels and nonempty body axis')
    if body_island.dtype.itemsize > 4 and not np.array_equal(body_island, body_island.astype(np.int32)):
        raise ValueError('island labels must fit int32')
    if body_iquat is None:
        fields['body_iquat'] = np.broadcast_to(np.array([1, 0, 0, 0], np.float32), (*shape, 4))
    for name in BINDING.reads[1:]:
        tail = (_WIDTH[name],) if name in _WIDTH else ()
        if fields[name].shape != shape + tail or fields[name].dtype != (bool if name in _MASKS else np.float32):
            raise ValueError(f'invalid shape or dtype for {name}')
    fields['inertia'] = np.empty((*shape, 3, 3), np.float32)
    for name in ('changed', 'bad', 'wake'):
        fields[name] = np.empty(shape, bool)
    return Model(Option(), dict(nbody=bodies), {}, {}, np.float32), _Data(nenv, np.float32, **fields)


def _all(cx, bits):
    result = cx.temp(bits.shape[0], 1)
    cx.issue('min_cols', result, bits)
    cx.release(bits)
    return result


def _finite(cx, value):
    magnitude = cx.binary('mask_bits', value, 0x7fffffff)
    bits = cx.binary('lt', magnitude, float('inf'))
    cx.release(magnitude)
    return _all(cx, bits)


def _choose(cx, mask, new, old):
    result = cx.binary('copy', old)
    for col in range(old.shape[1]):
        cx.issue('copy_if', result.cols(col), new.cols(col), mask)
    return result


def _validate(cx, fields):
    mass, center, moments = (fields[name] for name in ('new_mass', 'new_ipos', 'new_inertia'))
    valid = _finite(cx, mass)
    for value in (center, moments):
        finite = _finite(cx, value)
        cx.issue('mul', valid, valid, finite)
        cx.release(finite)
    zero = cx.binary('fill', mass, 0.)
    check = cx.binary('greater', mass, zero)
    cx.issue('mul', valid, valid, check)
    for axis in range(3):
        moment = moments.cols(axis)
        pair = cx.binary('add', moments.cols((axis + 1) % 3), moments.cols((axis + 2) % 3))
        cx.issue('greater', check, moment, zero)
        cx.issue('mul', valid, valid, check)
        cx.issue('greater', check, moment, pair)
        cx.issue('copy_if', valid, zero, check)
        cx.release(pair)
    _math._release(cx, zero, check)
    same = cx.binary('fill', mass, 1.)
    for prop in ('mass', 'ipos', 'inertia'):
        new, old = fields['new_' + prop], fields['body_' + prop]
        above, below = cx.binary('greater', new, old), cx.binary('greater', old, new)
        cx.issue('add', above, above, below)
        cx.issue('lt', above, above, 1.)
        equal = _all(cx, above)
        cx.issue('mul', same, same, equal)
        _math._release(cx, below, equal)
    return valid, same


def _world(cx, axes, transpose, moments):
    scaled = cx.temp(*axes.shape)
    for col in range(9):
        cx.issue('mul', scaled.cols(col), axes.cols(col), moments.cols(col % 3))
    result = _math.emit_mat_mat(cx, scaled, transpose)
    cx.release(scaled)
    return result


def _solve(cx, matrix, rhs, valid):
    """Batched LDLᵀ: eliminate the RHS with each column, then back-substitute."""
    lower = cx.binary('copy', matrix)
    zero = cx.binary('fill', rhs.cols(0), 0.)
    product = cx.temp(*zero.shape)
    for col in range(3):
        pivot = lower.cols(4 * col)
        positive = cx.binary('greater', pivot, zero)
        cx.issue('mul', valid, valid, positive)
        safe = cx.select(positive, pivot, 1.)
        scale = emit_recip(cx, safe, seed=lambda context, value: context.binary('recip_exact', value), steps=0)
        _math._release(cx, positive, safe)
        for row in reversed(range(col + 1, 3)):
            entry = lower.cols(3 * row + col)
            factor = cx.binary('mul', entry, scale)
            cx.issue('mul', product, factor, rhs.cols(col))
            cx.issue('sub', rhs.cols(row), rhs.cols(row), product)
            for inner in range(col + 1, row + 1):
                target = lower.cols(3 * row + inner)
                cx.issue('mul', product, factor, lower.cols(3 * inner + col))
                cx.issue('sub', target, target, product)
            cx.issue('copy', entry, factor)
            cx.release(factor)
        cx.issue('mul', rhs.cols(col), rhs.cols(col), scale)
        cx.release(scale)
    for col in reversed(range(3)):
        value = rhs.cols(col)
        for row in range(col + 1, 3):
            cx.issue('mul', product, rhs.cols(row), lower.cols(3 * row + col))
            cx.issue('sub', value, value, product)
    _math._release(cx, lower, zero, product)
    return rhs


def _wake(cx, labels, moving, changed):
    """Compare two exact chunks so adjacent labels above 2**24 stay distinct."""
    eligible = cx.binary('mul', moving, cx.binary('ge', labels, 0))
    halves = []
    for mask in (0xffff, 0x7fff0000):
        part = cx.temp(*labels.shape, nl.int32)
        cx.issue('mask_bits', part, labels, mask)
        halves.append(cx.binary('copy', part))
        cx.release(part)
    wake = cx.binary('copy', changed)
    sources = cx.binary('mul', eligible, changed)
    for index in range(labels.shape[0]):
        hit = cx.binary('mul_rows', eligible, sources.rows(index, 1))
        for half in halves:
            other = cx.binary('mul_rows', hit, half.rows(index, 1))
            cx.issue('sub', other, other, half)
            cx.issue('mask_bits', other, other, 0x7fffffff)
            cx.issue('lt', other, other, 1.)
            cx.issue('mul', hit, hit, other)
            cx.release(other)
        cx.issue('copy_if', wake, hit, hit)
        cx.release(hit)
    return wake


def emit(cx, model):
    fields = cx.fields
    mass, center, moments = (fields[name] for name in ('body_mass', 'body_ipos', 'body_inertia'))
    zero = cx.binary('fill', mass, 0.)
    moving = cx.binary('mul', fields['dynamic'], cx.binary('greater', mass, zero))
    request = cx.binary('mul', moving, fields['selected'])
    valid, same = _validate(cx, fields)
    attempt = cx.binary('mul', request, valid)
    cx.issue('copy_if', attempt, zero, same)
    bad = cx.binary('mul', request, cx.binary('lt', valid, 1.))
    proposed = {key: _choose(cx, attempt, fields['new_' + key], fields['body_' + key])
                for key in ('mass', 'ipos', 'inertia')}
    rotation = _math.emit_quat_to_mat(cx, fields['xquat'])
    principal = _math.emit_quat_to_mat(cx, fields['body_iquat'])
    axes = _math.emit_mat_mat(cx, rotation, principal)
    cx.release(principal)
    transpose = _math.emit_mat_t(cx, axes)
    old = _world(cx, axes, transpose, moments)
    world = _world(cx, axes, transpose, proposed['inertia'])
    _math._release(cx, axes, transpose)
    delta = cx.binary('sub', proposed['ipos'], center)
    shift = _math.emit_mat_vec(cx, rotation, delta)
    _math._release(cx, rotation, delta)
    position = cx.binary('add', fields['xpos'], shift)
    momentum = _math._scale(cx, mass, fields['velocity'])
    angular = _math.emit_mat_vec(cx, old, fields['omega'])
    orbital = _math.emit_cross(cx, shift, momentum)
    cx.issue('sub', angular, angular, orbital)
    _math._release(cx, orbital, shift)
    spin = _solve(cx, world, angular, valid)
    divisor = cx.select(attempt, proposed['mass'], 1.)
    denominator = _math._join(cx, divisor, divisor, divisor)
    linear = emit_div(cx, momentum, denominator)
    _math._release(cx, momentum, denominator, divisor)
    keep = fields['preserve_momentum']
    linear = _choose(cx, keep, linear, fields['velocity'])
    spin = _choose(cx, keep, spin, fields['omega'])
    for value in (position, world, linear, spin):
        cx.issue('mul', valid, valid, _finite(cx, value))
    changed = cx.binary('mul', attempt, valid)
    cx.issue('add', bad, bad, cx.binary('sub', attempt, changed))
    wake = _wake(cx, fields['body_island'], moving, changed)
    quiet = cx.select(wake, zero, fields['quiet_time'])
    asleep = cx.select(wake, zero, fields['asleep'])
    result = [_choose(cx, changed, new, original) for new, original in zip(
        (*proposed.values(), position, world, linear, spin),
        (mass, center, moments, fields['xpos'], old, fields['velocity'], fields['omega']), strict=True)]

    def bit(value):
        output = cx.temp(model.nbody, 1, nl.int32)
        cx.issue('copy', output, value)
        return output

    return (*result, bit(changed), bit(bad), bit(wake), quiet, bit(asleep))


def build(m, G=1):
    return m.cache((__name__, G), lambda: _build(m, G))


def _build(model, group):
    cx = _conv.Context(group)
    dtypes = tuple(np.int32 if name in _MASKS or name == 'body_island' else np.float32 for name in BINDING.reads)
    for name, dtype in zip(BINDING.reads, dtypes, strict=True):
        cx.fields[name] = cx.temp(model.nbody, _WIDTH.get(name, 1), nl.int32 if dtype == np.int32 else nl.float32)
    outputs = tuple(value.slot for value in emit(cx, model))
    shapes, types, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    cx.instructions['DMA'] = len(dtypes) + len(outputs)

    @nki.jit
    def kernel(body_island, dynamic, quiet_time, asleep, xpos, xquat, velocity, omega, body_mass, body_ipos,
               body_inertia, selected, new_mass, new_ipos, new_inertia, preserve_momentum, body_iquat):
        args = (body_island, dynamic, quiet_time, asleep, xpos, xquat, velocity, omega, body_mass, body_ipos,
                body_inertia, selected, new_mass, new_ipos, new_inertia, preserve_momentum, body_iquat)
        slots = [nl.ndarray(shape, types[index], buffer=nl.sbuf) for index, shape in enumerate(shapes)]
        for index, value in enumerate(args):
            nisa.dma_copy(dst=slots[index], src=value)
        _conv.execute_ops(slots, ops)
        results = []
        for slot in outputs:
            output = nl.ndarray(shapes[slot], types[slot], buffer=nl.shared_hbm)
            nisa.dma_copy(dst=output, src=slots[slot])
            results.append(output)
        return tuple(results)

    return _conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, group, cx.instructions, cx.peak,
                        kernel, shapes[:len(dtypes)], dtypes)
