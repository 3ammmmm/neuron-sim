"""Two resident SPH passes over per-environment fluid/sample slots."""

from math import pi
from types import SimpleNamespace

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.runtime import conv
from neuron_sim.primitives.vector_math.kernel import _join, _scale, emit_cross, emit_dot3
from neuron_sim.primitives.prim_recip import emit_recip
from neuron_sim.primitives.prim_rsqrt import emit_rsqrt
from neuron_sim.types import Binding

BINDING = Binding('sph_ghost_wall', (
    'pos', 'vel', 'mass', 'density', 'pressure', 'valid', 'boundary_pos', 'boundary_normal',
    'boundary_mass', 'boundary_valid', 'wall_id', 'wall_center', 'wall_vel', 'wall_omega',
    'pair', 'pair_valid', 'smoothing_length', 'viscosity', 'body_acceleration'), (
    'ghost_density', 'ghost_pressure', 'ghost_vel', 'pressure_force', 'viscosity_force',
    'reaction', 'torque', 'ghost_valid', 'interaction_valid'))


def _inverse(cx, value):
    return emit_recip(cx, value, seed=lambda ctx, arg: ctx.binary('recip_exact', arg), steps=0)


def _release_scratch(cx, borrowed, keep):
    for slot in set(range(len(cx.shapes))) - cx.free - borrowed - {tile.slot for tile in keep}:
        rows, width = cx.shapes[slot][2:]
        cx.release(conv.Tile(slot, 0, rows, 0, width))


def _masked(cx, mask, value, default=0.):
    result = cx.binary('fill', value, default)
    for col in range(value.shape[1]):
        cx.issue('copy_if', result.cols(col), value.cols(col), mask)
    return result


def _routes(cx, ids, count):
    indices = cx.binary('copy', ids)
    masks = []
    for index in range(count):
        lower = cx.binary('ge', indices, index)
        upper = cx.binary('lt', indices, index + 1)
        cx.issue('mul', lower, lower, upper)
        cx.release(upper)
        masks.append(lower)
    cx.release(indices)
    return masks


def _gather(cx, routes, field):
    result = cx.temp(routes[0].shape[0], field.shape[1])
    cx.issue('fill', result, result, 0.)
    ones = cx.binary('fill', result, 1.)
    for index, mask in enumerate(routes):
        row = cx.binary('mul_rows', ones, field.rows(index, 1))
        for col in range(field.shape[1]):
            cx.issue('copy_if', result.cols(col), row.cols(col), mask)
        cx.release(row)
    cx.release(ones)
    return result


def _reduce(cx, routes, values):
    """Preserve slot order, including repeated endpoints and shared owners."""
    result = cx.temp(len(routes), values.shape[1])
    cx.issue('fill', result, result, 0.)
    for index, mask in enumerate(routes):
        terms = _masked(cx, mask, values)
        target = result.rows(index, 1)
        for slot in range(values.shape[0]):
            cx.issue('add', target, target, terms.rows(slot, 1))
        cx.release(terms)
    return result


def _extrapolate(cx, samples, owners, weight, delta, rho, pressure, velocity, slip):
    fields = cx.fields
    op = cx.binary
    total = _reduce(cx, samples, weight)
    active = op('greater', total, op('fill', total, 0.))
    inverse = _inverse(cx, cx.select(active, total, 1.))
    fraction = op('mul', weight, _gather(cx, samples, inverse))
    partial = op('greater', _gather(cx, samples, total), weight)
    fraction = cx.select(partial, fraction, op('greater', weight, op('fill', weight, 0.)))
    arm = _masked(cx, active, op('sub', fields['boundary_pos'], _gather(cx, owners, fields['wall_center'])))
    rotation = emit_cross(cx, _gather(cx, owners, fields['wall_omega']), arm)
    point = _masked(cx, active, op('add', _gather(cx, owners, fields['wall_vel']), rotation))
    gravity = op('mul_rows', op('fill', delta, 1.), fields['body_acceleration'])
    corrected = op('sub', pressure, op('mul', rho, emit_dot3(cx, gravity, delta)))
    relative = op('sub', velocity, _gather(cx, samples, point))
    weighted = _scale(cx, fraction, _join(cx, rho, corrected, relative))
    means = _reduce(cx, samples, weighted)
    mean = means.cols(2, 3)
    if slip == 'slip':
        normal = _masked(cx, active, fields['boundary_normal'])
        norm2 = cx.select(active, emit_dot3(cx, normal, normal), 1.)
        projection = op('mul', emit_dot3(cx, mean, normal), _inverse(cx, norm2))
        reflected = op('sub', mean, _scale(cx, op('scale', projection, 2.), normal))
    else:
        reflected = op('neg', mean)
    ghost = op('copy', means.cols(0)), op('copy', means.cols(1)), op('add', point, reflected)
    return ghost, active, arm


def _forces(cx, fluids, samples, owners, ghost, active, arm, delta, squared, shape, rho, pressure, velocity):
    fields = cx.fields
    op = cx.binary
    ghost_rho, ghost_pressure, ghost_velocity = (_gather(cx, samples, field) for field in ghost)
    ghost_rho = cx.select(active, ghost_rho, 1.)
    mass = cx.select(active, _gather(cx, fluids, fields['mass']), 0.)
    boundary_mass = cx.select(active, _gather(cx, samples, fields['boundary_mass']), 0.)
    radius = fields['smoothing_length']
    radius2 = op('mul', radius)
    radius3 = op('mul', radius2, radius)
    peak = op('scale', _inverse(cx, radius3), 315 / (64 * pi))
    gradient = op('mul', op('scale', peak, -6.), _inverse(cx, radius2))
    grad = _scale(cx, op('mul_rows', op('mul', shape), gradient), delta)
    terms = op('add', op('mul', pressure, _inverse(cx, op('mul', rho))),
               op('mul', ghost_pressure, _inverse(cx, op('mul', ghost_rho))))
    push = _scale(cx, op('mul', op('neg', op('mul', mass, boundary_mass)), terms), grad)
    safe = cx.select(op('greater', squared, op('fill', squared, 0.)), squared, 1.)
    inverse_length = emit_rsqrt(cx, safe, seed=lambda ctx, arg: ctx.binary('rsqrt_exact', arg), steps=0)
    distance = op('mul', squared, inverse_length)
    gap = op('sub', op('mul_rows', op('fill', distance, 1.), radius), distance)
    laplacian = op('mul_rows', gap, op('scale', _inverse(cx, op('mul', radius3)), 45 / pi))
    volumes = op('mul', op('mul', mass, _inverse(cx, rho)), op('mul', boundary_mass, _inverse(cx, ghost_rho)))
    drag = op('mul', op('mul_rows', volumes, fields['viscosity']), laplacian)
    viscous = _scale(cx, drag, op('sub', ghost_velocity, velocity))
    sample_force = _reduce(cx, samples, op('neg', op('add', push, viscous)))
    return (_reduce(cx, fluids, push), _reduce(cx, fluids, viscous), _reduce(cx, owners, sample_force),
            _reduce(cx, owners, emit_cross(cx, arm, sample_force)))


def emit(cx, *, slip):
    """Borrow input fields, returning seven reference fields and two int32 masks."""
    if slip not in ('slip', 'no_slip'):
        raise ValueError('expected slip or no_slip')
    borrowed = set(range(len(cx.shapes))) - cx.free
    fields = cx.fields
    op = cx.binary
    fluids = _routes(cx, fields['pair'].cols(0), fields['pos'].shape[0])
    samples = _routes(cx, fields['pair'].cols(1), fields['boundary_pos'].shape[0])
    owners = _routes(cx, fields['wall_id'], fields['wall_center'].shape[0])
    valid = op('mul', _gather(cx, fluids, op('copy', fields['valid'])),
               _gather(cx, samples, op('copy', fields['boundary_valid'])))
    enabled = cx.select(fields['pair_valid'], valid, 0.)
    delta = _masked(cx, enabled, op('sub', _gather(cx, fluids, fields['pos']),
                                     _gather(cx, samples, fields['boundary_pos'])))
    squared = emit_dot3(cx, delta, delta)
    ratio = op('mul_rows', squared, _inverse(cx, op('mul', fields['smoothing_length'])))
    shape = op('sub', op('fill', ratio, 1.), ratio)
    zero = op('fill', shape, 0.)
    shape = cx.select(op('mul', enabled, op('greater', shape, zero)), shape, 0.)
    weight = op('mul', op('mul', shape), shape)
    active = op('greater', weight, zero)
    rho = cx.select(active, _gather(cx, fluids, fields['density']), 1.)
    pressure = cx.select(active, _gather(cx, fluids, fields['pressure']), 0.)
    velocity = _masked(cx, active, _gather(cx, fluids, fields['vel']))
    routes = *fluids, *samples, *owners
    edges = delta, squared, shape, rho, pressure, velocity
    _release_scratch(cx, borrowed, (*routes, *edges, active, weight))
    ghost, supported, arm = _extrapolate(cx, samples, owners, weight, delta, rho, pressure, velocity, slip)
    _release_scratch(cx, borrowed, (*routes, *edges, active, *ghost, supported, arm))
    forces = _forces(cx, fluids, samples, owners, ghost, active, arm, *edges)
    flags = []
    for mask in (supported, active):
        flag = cx.temp(*mask.shape, nl.int32)
        cx.issue('copy', flag, mask)
        flags.append(flag)
    outputs = *ghost, *forces, *flags
    _release_scratch(cx, borrowed, outputs)
    return outputs


def build(m=None, G=1, *, count=1, samples=1, walls=1, pairs=1, slip='no_slip'):
    sizes = count, samples, walls, pairs
    if any(type(size) is not int or size < 1 for size in sizes):
        raise ValueError('expected positive slot counts')
    if m is not None:
        return m.cache((__name__, G, *sizes, slip), lambda: build(
            G=G, count=count, samples=samples, walls=walls, pairs=pairs, slip=slip))
    cx = conv.Context(G)
    rows = (count,) * 6 + (samples,) * 5 + (walls,) * 3 + (pairs, pairs, 1, 1, 1)
    widths = (3, 3, 1, 1, 1, 1, 3, 3, 1, 1, 1, 3, 3, 3, 2, 1, 1, 1, 3)
    integers = {'valid', 'boundary_valid', 'wall_id', 'pair', 'pair_valid'}
    for name, size, width in zip(BINDING.reads, rows, widths, strict=True):
        cx.fields[name] = cx.temp(size, width, nl.int32 if name in integers else nl.float32)
    indices = tuple(tile.slot for tile in emit(cx, slip=slip))
    shapes, dtypes, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    if cx.slot_bytes > conv.CAPACITY:
        raise conv.CapacityError(f'{cx.slot_bytes} bytes/partition exceeds {conv.CAPACITY}')
    inputs = len(BINDING.reads)
    cx.instructions['DMA'] = inputs + len(indices)

    @nki.jit
    def kernel(pos, vel, mass, density, pressure, valid, boundary_pos, boundary_normal, boundary_mass,
               boundary_valid, wall_id, wall_center, wall_vel, wall_omega, pair, pair_valid, smoothing_length,
               viscosity, body_acceleration):
        slots = [nl.ndarray(shapes[idx], dtype=dtypes[idx], buffer=nl.sbuf) for idx in range(len(shapes))]
        for idx, source in enumerate((pos, vel, mass, density, pressure, valid, boundary_pos, boundary_normal,
                                      boundary_mass, boundary_valid, wall_id, wall_center, wall_vel, wall_omega,
                                      pair, pair_valid, smoothing_length, viscosity, body_acceleration)):
            nisa.dma_copy(dst=slots[idx], src=source)
        conv.execute_ops(slots, ops)
        outputs = []
        for idx in indices:
            result = nl.ndarray(shapes[idx], dtype=dtypes[idx], buffer=nl.shared_hbm)
            nisa.dma_copy(dst=result, src=slots[idx])
            outputs.append(result)
        return tuple(outputs)

    types = tuple(np.int32 if name in integers else np.float32 for name in BINDING.reads)
    return conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions, cx.slot_bytes,
                       kernel, shapes[:inputs], types)


def run(pos, vel, mass, density, pressure, valid, boundary_pos, boundary_normal, boundary_mass, boundary_valid,
        wall_id, wall_center, wall_vel, wall_omega, pair, pair_valid, smoothing_length, viscosity, body_acceleration,
        *, slip, G=1):
    """Simulate a float32 frame, appending sample and interaction validity to the reference outputs."""
    if np.asarray(pos).dtype != np.float32:
        raise TypeError('expected float32 pos')
    nenv = len(pos)
    data = SimpleNamespace(nenv=nenv, pos=pos, vel=vel, mass=mass, density=density, pressure=pressure,
                           valid=valid, boundary_pos=boundary_pos, boundary_normal=boundary_normal,
                           boundary_mass=boundary_mass, boundary_valid=boundary_valid, wall_id=wall_id,
                           wall_center=wall_center, wall_vel=wall_vel, wall_omega=wall_omega, pair=pair,
                           pair_valid=pair_valid, smoothing_length=np.broadcast_to(smoothing_length, (nenv,)),
                           viscosity=np.broadcast_to(viscosity, (nenv,)),
                           body_acceleration=np.broadcast_to(body_acceleration, (nenv, 3)))
    if not pair.shape[1]:
        data.pair = np.zeros((nenv, 1, 2), np.int32)
        data.pair_valid = np.zeros((nenv, 1), bool)
    leaf = build(G=G, count=pos.shape[1], samples=boundary_pos.shape[1], walls=wall_center.shape[1],
                 pairs=data.pair.shape[1], slip=slip)
    shapes = (boundary_mass.shape,) * 2 + (boundary_pos.shape, pos.shape, pos.shape, wall_center.shape,
                                          wall_center.shape, boundary_mass.shape, data.pair_valid.shape)
    results = tuple(np.empty(shape, bool if idx >= 7 else np.float32) for idx, shape in enumerate(shapes))
    width = 128 * G
    for batch, args in enumerate(leaf.batches(data)):
        for target, output in zip(results, leaf.simulate_batch(*args), strict=True):
            chunk = target[batch * width:(batch + 1) * width]
            chunk[:] = output.reshape(width, *target.shape[1:])[:len(chunk)]
    return *results[:-1], results[-1][:, :pair.shape[1]]
