"""Simultaneous material exchange and ordered warm-started XPBD in one NKI launch."""

from contextlib import contextmanager
from types import SimpleNamespace
from typing import NamedTuple

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.runtime import conv
from neuron_sim.pbd.core.pbd_distance.kernel import _normalize
from neuron_sim.primitives.prim_recip import emit_recip
from neuron_sim.types import Binding


class Model(NamedTuple):
    particles: int
    transfers: np.ndarray
    endpoints: np.ndarray
    iterations: int


class TransferHistory(NamedTuple):
    timestep: np.float32
    endpoints: np.ndarray
    rest_length: np.ndarray
    compliance: np.ndarray
    inv_mass: np.ndarray
    valid: np.ndarray
    multiplier: np.ndarray


class MassTransferStep(NamedTuple):
    transferred: np.ndarray
    transported_momentum: np.ndarray
    mass: np.ndarray
    inherited_velocity: np.ndarray
    transfer_impulse: np.ndarray
    projection_impulse: np.ndarray
    predicted_position: np.ndarray
    position: np.ndarray
    velocity: np.ndarray
    initial_multiplier: np.ndarray
    history: TransferHistory


BINDING = Binding('pbd_mass_transfer',
                  ('timestep', 'original_position', 'original_velocity', 'acceleration', 'stock', 'requested',
                   'rest_length', 'compliance', 'old_step', 'old_rest', 'old_compliance', 'old_inverse', 'old_lambda',
                   'fixed', 'valid', 'request_valid', 'constraint_valid', 'reset', 'old_valid', 'old_pairs'),
                  (*MassTransferStep._fields[:-1], 'inv_mass', 'solved', 'multiplier', 'enabled', 'active'))


@contextmanager
def _scratch(cx):
    """Recycle all intermediate slots of a stage, retaining its caller-owned destinations."""
    retained = set(range(len(cx.shapes))) - cx.free
    yield
    for slot in sorted(set(range(len(cx.shapes))) - cx.free - retained):
        rows, width = cx.shapes[slot][2:]
        cx.release(conv.Tile(slot, 0, rows, 0, width))


def _inverse(cx, value):
    return emit_recip(cx, value, seed=lambda ctx, tile: ctx.binary('recip_exact', tile), steps=0)


def _positive(cx, value):
    return cx.binary('greater', value, cx.binary('fill', value, 0.))


def _same(cx, left, right):
    return cx.binary('le', cx.binary('abs', cx.binary('sub', left, right)), 0.)


def _settle(cx, model, dynamic):
    fields = cx.fields
    op = cx.binary
    source, target = model.transfers.T
    valid = fields['valid']
    stock = cx.select(valid, fields['stock'], 0.)
    free = op('lt', fields['fixed'], 1.)
    moving = op('mul', free, _positive(cx, stock))
    enabled = op('mul', fields['request_valid'], conv.gather_static(cx, valid, source))
    cx.issue('mul', enabled, enabled, conv.gather_static(cx, valid, target))
    for index, (left, right) in enumerate(model.transfers):
        if left == right:
            row = enabled.rows(index, 1)
            cx.issue('fill', row, row, 0.)
    cx.issue('copy', fields['enabled'], enabled)
    demand = cx.select(enabled, fields['requested'], 0.)
    total = op('fill', stock, 0.)
    conv.scatter_add_static(cx, total, source, demand)
    over = op('greater', total, stock)
    fraction = op('mul', stock, _inverse(cx, cx.select(over, total, 1.)))
    scale = cx.select(over, fraction, 1.)
    paid = fields['transferred']
    cx.issue('mul', paid, demand, conv.gather_static(cx, scale, source))
    remaining = cx.select(op('greater', stock, total), op('sub', stock, total), 0.)
    incoming = op('fill', stock, 0.)
    conv.scatter_add_static(cx, incoming, target, paid)
    mass = fields['mass']
    cx.issue('add', mass, remaining, incoming)
    cx.issue('mul', dynamic, free, _positive(cx, mass))
    inverse = _inverse(cx, cx.select(dynamic, mass, 1.))
    cx.issue('copy', fields['inv_mass'], cx.select(dynamic, inverse, 0.))
    mix = op('mul', free, _positive(cx, incoming))
    retained = _positive(cx, remaining)
    for axis in range(3):
        with _scratch(cx):
            speed = cx.select(moving, fields['original_velocity'].cols(axis), 0.)
            carried = fields['transported_momentum'].cols(axis)
            cx.issue('mul', carried, paid, conv.gather_static(cx, speed, source))
            momentum = op('mul', remaining, speed)
            conv.scatter_add_static(cx, momentum, target, carried)
            inherited = cx.select(mix, op('mul', momentum, inverse), cx.select(retained, speed, 0.))
            cx.issue('copy', fields['inherited_velocity'].cols(axis), inherited)
            cx.issue('copy', fields['transfer_impulse'].cols(axis), cx.select(fields['fixed'], momentum, 0.))


def _bindings(cx, model, step2, alpha):
    fields = cx.fields
    op = cx.binary
    present = _positive(cx, fields['mass'])
    active = op('copy', fields['constraint_valid'])
    for nodes in model.endpoints.T:
        cx.issue('mul', active, active, conv.gather_static(cx, present, nodes))
    cx.issue('copy', fields['active'], active)
    if not model.iterations:
        cx.issue('fill', fields['initial_multiplier'], fields['initial_multiplier'], 0.)
        return
    keep = op('copy', fields['old_valid'])
    unchanged = _same(cx, fields['inv_mass'], fields['old_inverse'])
    cx.issue('mul', unchanged, unchanged, op('lt', fields['reset'], 1.))
    for axis, nodes in enumerate(model.endpoints.T):
        cx.issue('mul', keep, keep, conv.gather_static(cx, unchanged, nodes))
        for index, node in enumerate(nodes):
            with _scratch(cx):
                previous = fields['old_pairs'].rows(index, 1).cols(axis)
                match = op('mul', op('ge', previous, int(node)), op('lt', previous, int(node) + 1))
                row = keep.rows(index, 1)
                cx.issue('mul', row, row, match)
    for current, old in (('rest_length', 'old_rest'), ('compliance', 'old_compliance')):
        cx.issue('mul', keep, keep, _same(cx, fields[current], fields[old]))
    cx.issue('mul', keep, keep, active)
    ratio = op('mul', fields['timestep'], _inverse(cx, fields['old_step']))
    seed = op('mul_rows', fields['old_lambda'], op('mul', ratio, ratio))
    cx.issue('copy', fields['initial_multiplier'], cx.select(keep, seed, 0.))
    cx.issue('mul_rows', alpha, cx.select(active, fields['compliance'], 0.), _inverse(cx, step2))


def _project(cx, index, left, right, alpha, inv_step, warm):
    fields = cx.fields
    op = cx.binary
    positions = fields['position']
    delta = op('sub', positions.rows(left, 1), positions.rows(right, 1))
    length = _normalize(cx, delta)
    first, second = (fields['inv_mass'].rows(node, 1) for node in (left, right))
    weight = op('add', first, second)
    usable = op('mul', fields['active'].rows(index, 1), _positive(cx, weight))
    cx.issue('mul', usable, usable, _positive(cx, length))
    multiplier = fields['multiplier'].rows(index, 1)
    if warm:
        initial = fields['initial_multiplier'].rows(index, 1)
        change = cx.select(usable, initial, 0.)
        cx.issue('copy', initial, change)
        cx.issue('mul', usable, usable, _positive(cx, op('abs', change)))
    else:
        cx.issue('copy', fields['solved'].rows(index, 1), usable)
        error = op('sub', fields['rest_length'].rows(index, 1), length)
        residual = op('sub', error, op('mul', alpha, multiplier))
        divisor = cx.select(usable, op('add', weight, alpha), 1.)
        change = cx.select(usable, op('mul', residual, _inverse(cx, divisor)), 0.)
    cx.issue('add', multiplier, multiplier, change)
    ends = []
    for node, inverse, sign in ((left, first, 'add'), (right, second, 'sub')):
        moving = op('mul', usable, _positive(cx, inverse))
        supported = op('mul', usable, fields['fixed'].rows(node, 1))
        ends.append((node, inverse, sign, moving, supported))
    for axis in range(3):
        with _scratch(cx):
            correction = op('mul', delta.cols(axis), change)
            impulse = op('mul', correction, inv_step)
            for node, inverse, sign, moving, supported in ends:
                pos = positions.rows(node, 1).cols(axis)
                reaction = fields['projection_impulse'].rows(node, 1).cols(axis)
                cx.issue('copy_if', pos, op(sign, pos, op('mul', inverse, correction)), moving)
                cx.issue('copy_if', reaction, op(sign, reaction, impulse), supported)


def emit(cx, model, constants):
    fields = cx.fields
    step = fields['timestep']
    with _scratch(cx):
        dynamic = cx.temp(model.particles, 1)
        with _scratch(cx):
            _settle(cx, model, dynamic)
        for axis in range(3):
            with _scratch(cx):
                change = cx.binary('mul_rows', fields['acceleration'].cols(axis), step)
                speed = cx.binary('add', fields['inherited_velocity'].cols(axis), change)
                start = cx.select(fields['valid'], fields['original_position'].cols(axis), 0.)
                end = cx.binary('add', start, cx.binary('mul_rows', speed, step))
                cx.issue('copy', fields['predicted_position'].cols(axis), cx.select(dynamic, end, start))
        cx.issue('copy', fields['position'], fields['predicted_position'])
        for name in ('projection_impulse', 'solved', 'multiplier'):
            cx.issue('fill', fields[name], fields[name], 0.)
        inv_step = _inverse(cx, step)
        alpha = cx.temp(len(model.endpoints), 1)
        with _scratch(cx):
            _bindings(cx, model, cx.binary('mul', step, step), alpha)
        if model.iterations:
            for sweep in range(model.iterations + 1):
                for index, (left, right) in enumerate(model.endpoints):
                    with _scratch(cx):
                        _project(cx, index, int(left), int(right), alpha.rows(index, 1), inv_step, sweep == 0)
            final = cx.select(fields['solved'], fields['multiplier'], 0.)
            cx.issue('copy', fields['multiplier'], final)
        for axis in range(3):
            with _scratch(cx):
                delta = cx.binary('sub', fields['position'].cols(axis), fields['original_position'].cols(axis))
                speed = cx.binary('mul_rows', delta, inv_step)
                cx.issue('copy', fields['velocity'].cols(axis), cx.select(dynamic, speed, 0.))


def build(model, G=1):
    cx = conv.Context(G)
    node, request, edge = (model.particles, 1), (len(model.transfers), 1), (len(model.endpoints), 1)
    vector = (model.particles, 3)
    inputs = ((1, 1), vector, vector, vector, node, request, edge, edge, (1, 1), edge, edge, node, edge,
              node, node, request, edge, node, edge, (edge[0], 2))
    results = (request, (request[0], 3), node, vector, vector, vector, vector, vector, vector, edge, node,
               edge, edge, request, edge)
    integers = BINDING.reads[13:] + ('solved', 'enabled', 'active')
    for name, shape in zip(BINDING.reads + BINDING.writes, inputs + results, strict=True):
        cx.fields[name] = cx.temp(*shape, nl.int32 if name in integers else nl.float32)
    emit(cx, model, ())
    shapes, dtypes, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    outputs = tuple(cx.fields[name].slot for name in BINDING.writes)
    cx.instructions['DMA'] += len(inputs) + len(outputs)

    @nki.jit
    def transfer_kernel(timestep, position, velocity, acceleration, mass, requested, rest_length, compliance,
                        old_step, old_rest, old_compliance, old_inverse, old_lambda, fixed, valid, request_valid,
                        constraint_valid, reset, old_valid, old_pairs):
        slots = [nl.ndarray(shapes[index], dtype=dtypes[index], buffer=nl.sbuf) for index in range(len(shapes))]
        for index, field in enumerate((timestep, position, velocity, acceleration, mass, requested, rest_length,
                                       compliance, old_step, old_rest, old_compliance, old_inverse, old_lambda,
                                       fixed, valid, request_valid, constraint_valid, reset, old_valid, old_pairs)):
            nisa.dma_copy(dst=slots[index], src=field)
        conv.execute_ops(slots, ops)
        result = []
        for index in outputs:
            output = nl.ndarray(shapes[index], dtype=dtypes[index], buffer=nl.shared_hbm)
            nisa.dma_copy(dst=output, src=slots[index])
            result.append(output)
        return tuple(result)

    return conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions, cx.slot_bytes,
                       transfer_kernel, shapes[:len(inputs)], (np.float32,) * 13 + (np.int32,) * 7)


def _check_values(values):
    if not np.isfinite(values).all() or (values < 0).any():
        raise ValueError('expected finite nonnegative active values')


def prepare(timestep, position, velocity, acceleration, mass, fixed, valid, transfers, requested, request_valid,
            endpoints, rest_length, compliance, constraint_valid, iterations, *, history=None, reset=None):
    """Pack raw frame inputs; only shared topology and iteration count specialize the graph."""
    step = np.asarray(timestep, np.float32)
    if step.ndim or not np.isfinite(step) or step <= 0:
        raise ValueError('expected finite positive timestep')
    if isinstance(iterations, bool) or not isinstance(iterations, (int, np.integer)) or iterations < 0:
        raise ValueError('expected nonnegative integer iterations')
    if position.ndim != 3 or position.shape[2] != 3:
        raise ValueError('expected (E,P,3) positions')
    envs, particles = position.shape[:2]
    for pairs in (transfers, endpoints):
        if (pairs.shape != (len(pairs), 2) or pairs.dtype.kind not in 'iu'
                or (pairs < 0).any() or (pairs >= particles).any()):
            raise ValueError('expected in-range shared integer pairs')
    nodes, requests, edges = (envs, particles), (envs, len(transfers)), (envs, len(endpoints))
    for array, shape in ((position, position.shape), (velocity, position.shape), (acceleration, position.shape),
                         (mass, nodes), (requested, requests), (rest_length, edges), (compliance, edges)):
        if array.dtype != np.float32 or array.shape != shape:
            raise TypeError('expected matching float32 fields')
    if reset is None:
        reset = np.zeros(envs, bool)
    if reset.shape == (envs,):
        reset = np.broadcast_to(reset[:, None], nodes)
    for mask, shape in ((fixed, nodes), (valid, nodes), (reset, nodes), (request_valid, requests),
                        (constraint_valid, edges)):
        if mask.dtype != np.bool_ or mask.shape != shape:
            raise ValueError('expected matching boolean masks')
    _check_values(mass[valid])
    if history is None or not iterations:
        history = TransferHistory(step[()], endpoints, rest_length, compliance, np.zeros_like(mass),
                                  np.zeros(edges, bool), np.zeros(edges, np.float32))
    if (history.inv_mass.shape != nodes or history.inv_mass.dtype != np.float32 or history.valid.shape != edges
            or history.endpoints.shape != endpoints.shape or history.rest_length.shape != edges
            or history.compliance.shape != edges or history.multiplier.shape != edges):
        raise ValueError('incompatible transfer history')

    def padded(array):
        if array.shape[1]:
            return array
        return np.zeros((envs, 1, *array.shape[2:]), array.dtype)

    model = Model(max(particles, 1), transfers if len(transfers) else np.zeros((1, 2), np.int32),
                  endpoints if len(endpoints) else np.zeros((1, 2), np.int32), int(iterations))
    data = SimpleNamespace(nenv=envs, counts=(particles, len(transfers), len(endpoints)), endpoints=endpoints,
                           step=step[()], timestep=np.full(envs, step, np.float32), original_position=padded(position),
                           original_velocity=padded(velocity), acceleration=padded(acceleration), stock=padded(mass),
                           requested=padded(requested), rest_length=padded(rest_length), compliance=padded(compliance),
                           old_step=np.full(envs, history.timestep, np.float32), old_rest=padded(history.rest_length),
                           old_compliance=padded(history.compliance), old_inverse=padded(history.inv_mass),
                           old_lambda=padded(history.multiplier), fixed=padded(fixed), valid=padded(valid),
                           request_valid=padded(request_valid), constraint_valid=padded(constraint_valid),
                           reset=padded(reset), old_valid=padded(history.valid),
                           old_pairs=padded(np.broadcast_to(history.endpoints, (*edges, 2))))
    return model, data


def unpack(data, batches):
    particles, requests, edges = data.counts
    sizes = (requests, requests, *(particles,) * 7, edges, particles, edges, edges, requests, edges)
    arrays = []
    for size, parts in zip(sizes, zip(*batches, strict=True), strict=True):
        packed = np.concatenate(parts)
        array = packed.reshape(-1, *packed.shape[2:])[:data.nenv, :size]
        arrays.append(array[..., 0] if array.shape[2] == 1 else array)
    inverse, solved, multiplier, enabled, active = arrays[10:]
    _check_values(data.requested[:, :requests][enabled.astype(bool)])
    for field in (data.rest_length, data.compliance):
        _check_values(field[:, :edges][active.astype(bool)])
    snapshot = TransferHistory(data.step, data.endpoints.copy(), data.rest_length[:, :edges].copy(),
                               data.compliance[:, :edges].copy(), inverse, solved.astype(bool), multiplier)
    return MassTransferStep(*arrays[:10], snapshot)


def pbd_mass_transfer(timestep, position, velocity, acceleration, mass, fixed, valid, transfers, requested,
                      request_valid, endpoints, rest_length, compliance, constraint_valid, iterations, *,
                      history=None, reset=None) -> MassTransferStep:
    model, data = prepare(timestep, position, velocity, acceleration, mass, fixed, valid, transfers, requested,
                          request_valid, endpoints, rest_length, compliance, constraint_valid, iterations,
                          history=history, reset=reset)
    if not data.nenv:
        snapshot = TransferHistory(data.step, endpoints.copy(), rest_length.copy(), compliance.copy(), mass.copy(),
                                   constraint_valid.copy(), compliance.copy())
        return MassTransferStep(requested.copy(), np.empty((*requested.shape, 3), np.float32), mass.copy(),
                                *(position.copy() for _ in range(6)), compliance.copy(), snapshot)
    kernel = build(model)
    return unpack(data, [kernel.simulate_batch(*args) for args in kernel.batches(data)])
