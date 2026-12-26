"""Conservative two-cloud SPH history transfer and target-cloud stress feedback."""

from itertools import combinations
from math import pi
from types import SimpleNamespace

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.runtime import conv as _conv
from neuron_sim.primitives.vector_math import kernel as _math
from neuron_sim.sph.core.sph_gradient_correction import kernel as correction
from neuron_sim.primitives.prim_recip import emit_recip
from neuron_sim.sph.core.sph_visco_remap.static import BINDING


def _repeat(slots, body, active, flag):
    def step(remaining):
        correction.execute_ops(slots, body)
        nisa.tensor_partition_reduce(dst=flag[:1], data=active, op=nl.max)
        nisa.tensor_reduce(dst=flag[32:33, :1, :1, :1], data=flag[:1], axis=(1, 2, 3), op=nl.max,
                           engine=nisa.vector_engine)
        return (remaining - 1) * nisa.scalar_load(flag[32:33, :1, :1, :1])

    nl.while_loop(129, step)


def _execute(slots, ops):
    for op, dest, left, right in ops:
        if op == 'repeat':
            _repeat(slots, right, _conv._view(slots, left), _conv._view(slots, dest))
        elif op == 'same_id':
            dst = _conv._view(slots, dest)
            nisa.tensor_tensor(dst=dst, data1=_conv._view(slots, left), op=nl.equal,
                               data2=_conv._view(slots, right).broadcast(2, dst.shape[2]), engine=nisa.engine.gpsimd)
        elif op == 'decay':
            nisa.activation(dst=_conv._view(slots, dest), data=_conv._view(slots, left),
                            op=nl.exp, engine=nisa.engine.gpsimd)
        else:
            correction.execute_ops(slots, ((op, dest, left, right),))


def _constant(cx, rows, width, value, dtype=nl.float32):
    result = cx.temp(rows, width, dtype)
    cx.issue('fill', result, result, value)
    return result


def _identity(cx, rows):
    matrix = _constant(cx, rows, 9, 0.)
    for col in (0, 4, 8):
        cx.issue('fill', matrix.cols(col), matrix.cols(col), 1.)
    return matrix


def _sum_rows(cx, values, dst):
    cx.issue('copy', dst, values.rows(0, 1))
    for row in range(1, values.shape[0]):
        cx.issue('add', dst, dst, values.rows(row, 1))


def _recip(cx, value):
    return emit_recip(cx, value, seed=lambda context, arg: context.binary('recip_exact', arg), steps=0)


def _remap(cx):
    fields, op = cx.fields, cx.binary
    weights = fields['source_weight']
    sources, targets = weights.shape
    source = op('copy', fields['source_valid'])
    target = op('mul', fields['target_valid'], op('ge', fields['material'], 0))
    mass = cx.select(source, fields['source_mass'], 0.)
    velocity = correction._masked(cx, fields['source_vel'], source)
    clean = cx.temp(sources, targets)
    for index in range(targets):
        mask = op('mul_rows', source, target.rows(index, 1))
        cx.issue('fill', clean.cols(index), clean.cols(index), 0.)
        cx.issue('copy_if', clean.cols(index), weights.cols(index), mask)
        cx.release(mask)
    total = cx.temp(sources, 1)
    cx.issue('sum_cols', total, clean)
    allocated = op('greater', total, op('fill', total, 0.))
    missing = cx.select(allocated, op('fill', mass, 0.), mass)
    fields['unallocated_mass'] = cx.temp(1, 1)
    fields['unallocated_momentum'] = cx.temp(1, 3)
    _sum_rows(cx, missing, fields['unallocated_mass'])
    _sum_rows(cx, correction._scaled(cx, velocity, missing), fields['unallocated_momentum'])
    fractions = correction._scaled(cx, clean, correction._inverse(cx, total, allocated))
    shares = correction._scaled(cx, fractions, mass)
    received, momentum, amount = cx.temp(targets, 1), cx.temp(targets, 3), cx.temp(targets, 9)
    identity = _identity(cx, sources)
    same = cx.temp(sources, 1, nl.int32)
    for index in range(targets):
        share = shares.cols(index)
        cx.ops.append(('same_id', same.ref(), fields['source_history_material'].ref(),
                       fields['material'].rows(index, 1).ref()))
        cx.instructions['GpSimd'] += 1
        carry = op('mul', same, op('greater', share, op('fill', share, 0.)))
        history = op('copy', identity)
        correction._issue(cx, 'mask', history, fields['source_conformation'], carry)
        impulse = correction._scaled(cx, velocity, share)
        tensor = correction._scaled(cx, history, share)
        _sum_rows(cx, share, received.rows(index, 1))
        _sum_rows(cx, impulse, momentum.rows(index, 1))
        _sum_rows(cx, tensor, amount.rows(index, 1))
        _math._release(cx, carry, history, impulse, tensor)
    valid = cx.temp(targets, 1, nl.int32)
    cx.issue('greater', valid, received, op('fill', received, 0.))
    inverse = correction._inverse(cx, received, valid)
    initial = _identity(cx, targets)
    correction._issue(cx, 'mask', initial, correction._scaled(cx, amount, inverse), valid)
    ids = _constant(cx, targets, 1, -1, nl.int32)
    cx.issue('copy_if', ids, fields['material'], valid)
    fields.update(mass=received, momentum=momentum, valid=valid, history_material=ids,
                  remapped_vel=correction._scaled(cx, momentum, inverse), remapped_conformation=initial)
    return inverse


def _neighbors(cx, left, right):
    fields, op = cx.fields, cx.binary
    radius, mass, valid = fields['smoothing_length'], fields['mass'], fields['valid']
    pos = correction._masked(cx, fields['target_pos'], valid)
    radius2 = op('mul', radius)
    scale = op('scale', _recip(cx, op('mul', radius2, radius)), 315 / (64 * pi))
    delta = op('sub', _conv.gather_static(cx, pos, left), _conv.gather_static(cx, pos, right))
    distance2 = _math.emit_dot3(cx, delta, delta)
    inside = op('greater', op('mul_rows', op('fill', distance2, 1.), radius2), distance2)
    for indices in (left, right):
        cx.issue('mul', inside, inside, _conv.gather_static(cx, valid, indices))
    enabled = cx.temp(len(left), 1, nl.int32)
    cx.issue('copy', enabled, inside)
    pair = _constant(cx, len(left), 2, -1, nl.int32)
    indices = cx.temp(len(left), 2, nl.int32)
    for slot, ends in enumerate(zip(left, right, strict=True)):
        for end, index in enumerate(ends):
            cell = indices.rows(slot, 1).cols(end)
            cx.issue('fill', cell, cell, index)
    correction._issue(cx, 'mask', pair, indices, enabled)
    inverse2 = _recip(cx, radius2)
    ratio = op('mul_rows', distance2, inverse2)
    base = cx.select(inside, op('sub', op('fill', ratio, 1.), ratio), 0.)
    square = op('mul', base)
    weight = op('mul_rows', op('mul', square, base), scale)
    factor = op('mul_rows', square, op('scale', op('mul', scale, inverse2), -6.))
    grad = correction._masked(cx, correction._scaled(cx, delta, factor), enabled)
    density = op('mul_rows', mass, scale)
    for ends, others in ((left, right), (right, left)):
        terms = op('mul', weight, _conv.gather_static(cx, mass, others))
        _conv.scatter_add_static(cx, density, ends, terms)
    fields.update(pos=pos, pair=pair, pair_valid=enabled, grad_i=grad, density=density,
                  volume=op('mul', mass, correction._inverse(cx, density, valid)),
                  scalar=op('fill', mass, 0.), vector=fields['remapped_vel'])
    correction.emit(cx, None, ())
    fields['gradient'] = fields['vector_grad']


def _flow(cx, increment, identity):
    """Scale to infinity norm <= 1/2, then undo each row's own number of halvings."""
    op = cx.binary
    magnitude = op('abs', increment)
    norms = cx.temp(increment.shape[0], 3)
    for axis in range(3):
        cx.issue('sum_cols', norms.cols(axis), magnitude.cols(3 * axis, 3))
    maximum = correction._maximum(cx, norms)
    levels = op('fill', maximum, 0.)
    active = cx.temp(*maximum.shape, nl.int32)
    flag = cx.temp(*maximum.shape, nl.int32)

    def repeat(start):
        body = tuple(cx.ops[start:])
        cx.ops[start:] = [('repeat', flag.ref(), active.ref(), body)]
        cx.instructions['Vector'] += 2

    half = op('fill', maximum, .5)
    scaled = op('copy', increment)
    start = len(cx.ops)
    cx.issue('greater', active, maximum, half)
    cx.issue('add', levels, levels, active)
    correction._issue(cx, 'mask', scaled, op('scale', scaled, .5), active)
    cx.issue('scale', maximum, maximum, .5)
    repeat(start)
    result = identity
    for order in range(9, 0, -1):
        product = _math.emit_mat_mat(cx, scaled, result)
        cx.issue('scale', product, product, 1. / order)
        cx.issue('add', product, product, identity)
        if result is not identity:
            cx.release(result)
        result = product
    start = len(cx.ops)
    cx.issue('ge', active, levels, 1.)
    square = _math.emit_mat_mat(cx, result, result)
    correction._issue(cx, 'mask', result, square, active)
    cx.issue('offset', levels, levels, -1.)
    repeat(start)
    return result


def _advance(cx, left, right, inverse_mass):
    fields, op = cx.fields, cx.binary
    valid, mass, density = fields['valid'], fields['mass'], fields['density']
    identity = _identity(cx, mass.shape[0])
    elapsed = op('mul_rows', op('copy', valid), fields['dt'])
    flow = _flow(cx, correction._scaled(cx, fields['gradient'], elapsed), identity)
    carried = _math.emit_mat_mat(cx, flow, fields['remapped_conformation'])
    transported = _math.emit_mat_mat(cx, carried, _math.emit_mat_t(cx, flow))
    argument = op('neg', op('mul', elapsed, correction._inverse(cx, fields['relaxation_time'], valid)))
    decay = cx.temp(*mass.shape)
    cx.ops.append(('decay', decay.ref(), argument.ref(), None))
    cx.instructions['GpSimd'] += 1
    relaxed = op('add', correction._scaled(cx, transported, decay),
                 correction._scaled(cx, identity, op('sub', op('fill', decay, 1.), decay)))
    updated = op('scale', op('add', relaxed, _math.emit_mat_t(cx, relaxed)), .5)
    extra = op('sub', updated, identity)
    mean = op('scale', op('add', op('add', extra.cols(0), extra.cols(4)), extra.cols(8)), 1. / 3.)
    deviator = op('sub', extra, correction._scaled(cx, identity, mean))
    stress = correction._scaled(cx, deviator, cx.select(valid, fields['modulus'], 0.))
    specific = correction._scaled(cx, stress, correction._inverse(cx, op('mul', density), valid))
    combined = op('add', _conv.gather_static(cx, specific, left), _conv.gather_static(cx, specific, right))
    product = op('mul', _conv.gather_static(cx, mass, left), _conv.gather_static(cx, mass, right))
    first = correction._scaled(cx, _math.emit_mat_vec(cx, combined, fields['grad_i']), product)
    pair_force = correction._masked(cx, _math._join(cx, first, op('neg', first)), fields['pair_valid'])
    force = op('fill', fields['remapped_vel'], 0.)
    _conv.scatter_add_static(cx, force, left, pair_force.cols(0, 3))
    _conv.scatter_add_static(cx, force, right, pair_force.cols(3, 3))
    vel = _math.emit_scale_add(cx, fields['remapped_vel'], op('mul', elapsed, inverse_mass), force)
    fields.update(conformation=updated, stress=stress, pair_force=pair_force, force=force, vel=vel)


def emit(cx, model, constants):
    left, right = zip(*combinations(range(cx.fields['target_pos'].shape[0]), 2), strict=True)
    inverse_mass = _remap(cx)
    _neighbors(cx, left, right)
    _advance(cx, left, right, inverse_mass)


def build(m=None, G=1, *, sources=None, targets=None):
    if m is not None and hasattr(m, 'nsource') and hasattr(m, 'ntarget'):
        sources, targets = m.nsource, m.ntarget
    if sources is None and targets is None:
        def run(data, launch):
            inputs = {name: getattr(data, name) for name in BINDING.reads}
            return data.replace(**_run(inputs, G, launch))

        return _conv.LocalPlan(run)
    if sources is None or targets is None or sources < 1 or targets < 2:
        raise ValueError('physical capacities require at least one source and two targets')
    cx = _conv.Context(G)
    sizes = ((sources, targets), (sources, 1), (sources, 3), (sources, 1), (sources, 9), (sources, 1),
             (targets, 3), (targets, 1), (targets, 1), (1, 1), (targets, 1), (targets, 1), (1, 1))
    for name, size in zip(BINDING.reads, sizes, strict=True):
        integer = name in ('source_valid', 'source_history_material', 'target_valid', 'material')
        cx.fields[name] = cx.temp(*size, nl.int32 if integer else nl.float32)
    emit(cx, m, ())
    shapes, dtypes, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    outputs = tuple(cx.fields[name].slot for name in BINDING.writes)
    if cx.slot_bytes > _conv.CAPACITY:
        raise _conv.CapacityError(f'{cx.slot_bytes} bytes per partition exceeds {_conv.CAPACITY}')
    cx.instructions['DMA'] = len(sizes) + len(outputs)

    @nki.jit
    def kernel(source_weight, source_mass, source_vel, source_valid, source_conformation, source_history_material,
               target_pos, target_valid, material, smoothing_length, modulus, relaxation_time, dt):
        slots = [nl.ndarray(shapes[idx], dtype=dtypes[idx], buffer=nl.sbuf) for idx in range(len(shapes))]
        for idx, value in enumerate((source_weight, source_mass, source_vel, source_valid, source_conformation,
                                     source_history_material, target_pos, target_valid, material, smoothing_length,
                                     modulus, relaxation_time, dt)):
            nisa.dma_copy(dst=slots[idx], src=value)
        _execute(slots, ops)
        results = []
        for idx in outputs:
            result = nl.ndarray(shapes[idx], dtype=dtypes[idx], buffer=nl.shared_hbm)
            nisa.dma_copy(dst=result, src=slots[idx])
            results.append(result)
        return tuple(results)

    inputs = tuple(np.int32 if dtype == nl.int32 else np.float32 for dtype in dtypes[:len(sizes)])
    return _conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions, cx.slot_bytes,
                        kernel, shapes[:len(sizes)], inputs)


def _run(inputs, group, launch):
    count, sources, targets = np.shape(inputs['source_weight'])
    if np.asarray(inputs['target_pos']).dtype != np.float32:
        raise TypeError('expected float32 target_pos')
    leaf = build(G=group, sources=max(1, sources), targets=max(2, targets))
    data = SimpleNamespace(nenv=count)
    source, target = (count, sources), (count, targets)
    logical = ((*source, targets), source, (*source, 3), source, (*source, 3, 3), source,
               (*target, 3), target, target, (count,), target, target, (count,))
    for name, shape, expected in zip(leaf.reads, leaf.shapes, logical, strict=True):
        value = np.asarray(inputs[name])
        if name in ('dt', 'smoothing_length', 'modulus', 'relaxation_time') and not value.ndim:
            value = np.broadcast_to(value, expected)
        if value.shape != expected:
            raise ValueError(f'expected {name} shape {expected}')
        if name in ('material', 'source_history_material'):
            if value.dtype.kind != 'i' or not np.array_equal(value, value.astype(np.int32)):
                raise ValueError('expected signed material IDs representable as int32')
        if value.size != count * shape[2] * shape[3]:
            padded = np.zeros((count, *shape[2:]), value.dtype)
            if name == 'source_weight':
                padded[:, :sources, :targets] = value
            else:
                padded[:, :value.shape[1]] = value.reshape(count, value.shape[1], shape[3])
            value = padded
        setattr(data, name, value)
    pairs = targets * (targets - 1) // 2
    tails = ((targets,), (targets, 3), (), (3,), (targets, 3), (targets, 3, 3), (targets,), (targets,),
             (pairs, 2), (pairs,), (pairs, 3), (targets, 3, 3), (targets, 3, 3), (targets,), (targets, 3, 3),
             (pairs, 2, 3), (targets, 3), (targets, 3))
    types = dict(valid=bool, pair_valid=bool, pair=np.int32, history_material=data.material.dtype)
    result = {name: np.empty((count, *tail), types.get(name, np.float32))
              for name, tail in zip(leaf.writes, tails, strict=True)}
    width = 128 * group
    for batch, args in enumerate(leaf.batches(data)):
        for out, tile in zip(result.values(), launch(leaf, *args), strict=True):
            chunk = out[batch * width:(batch + 1) * width]
            chunk[:] = tile.reshape(width, -1)[:len(chunk), :chunk.size // len(chunk)].reshape(chunk.shape)
    return result


def sph_visco_remap(source_weight, source_mass, source_vel, source_valid, source_conformation,
                    source_history_material, target_pos, target_valid, material, smoothing_length,
                    modulus, relaxation_time, dt, *, G=1):
    inputs = locals().copy()
    return _run(inputs, G, _conv.Kernel.simulate_batch)
