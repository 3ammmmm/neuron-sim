"""Resident open-boundary exchange, compliant projection and free momentum recovery."""

from collections import namedtuple
from types import SimpleNamespace

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.runtime import conv
from neuron_sim.pbd.shape.pbd_momentum_restore import kernel as restore
from neuron_sim.primitives.vector_math.kernel import emit_cross
from neuron_sim.pbd.core.pbd_distance.kernel import _normalize
from neuron_sim.primitives.prim_recip import emit_recip, emit_recip_or
from neuron_sim.types import Binding

_EXCHANGE = ('mass', 'inv_mass', 'accepted', 'remainder', 'momentum', 'mixed_velocity', 'initial_multiplier',
             'predicted_position', 'port_reaction', 'constraint_reaction')
BINDING = Binding('pbd_mass_ports', ('position', 'velocity', 'mass', 'acceleration', 'node', 'request',
                                    'inflow_velocity', 'multiplier', 'history_valid', 'constraint_valid',
                                    'old_timestep', 'timestep', 'minimum_mass'),
                  ('position', 'multiplier', 'history_valid', 'timestep', *_EXCHANGE, *restore.BINDING.writes))
MassPortStep = namedtuple('MassPortStep', ('state', *_EXCHANGE, 'restore'))


def _zero(cx, rows, width=1):
    tile = cx.temp(rows, width)
    cx.issue('fill', tile, tile, 0.)
    return tile


def _exchange(cx, binding):
    fields = cx.fields
    stock, flow = fields['mass'], fields['request']
    nodes, ports = stock.shape[0], flow.shape[0]
    slots = cx.temp(nodes, 1)
    free = _zero(cx, nodes)
    for index in range(nodes):
        cx.issue('fill', slots.rows(index, 1), slots.rows(index, 1), float(index))
        if index < len(binding.inv_mass) and binding.inv_mass[index] != 0:
            cx.issue('fill', free.rows(index, 1), free.rows(index, 1), 1.)
    speed = _zero(cx, nodes, 3)
    port_zero = _zero(cx, ports)
    positive = cx.binary('greater', flow, port_zero)
    cx.release(port_zero)
    inflow = _zero(cx, ports, 3)
    for axis in range(3):
        cx.issue('copy_if', speed.cols(axis), fields['velocity'].cols(axis), free)
        cx.issue('copy_if', inflow.cols(axis), fields['inflow_velocity'].cols(axis), positive)
    incoming = restore._scale(cx, inflow, flow)
    negative = cx.binary('lt', flow, 0.)
    deposits = cx.select(positive, flow, 0.)
    withdrawals = cx.select(negative, flow, 0.)
    demand, added, impulse = _zero(cx, nodes), _zero(cx, nodes), _zero(cx, nodes, 3)
    ones = cx.binary('fill', stock, 1.)
    masks = []
    for port in range(ports):
        mask = cx.binary('mul_rows', ones, fields['node'].rows(port, 1))
        cx.issue('sub', mask, mask, slots)
        cx.issue('abs', mask, mask)
        cx.issue('le', mask, mask, 0.)
        masks.append(mask)
        for target, source, op in ((demand, withdrawals, 'sub'), (added, deposits, 'add')):
            amount = cx.binary('mul_rows', mask, source.rows(port, 1))
            cx.issue(op, target, target, amount)
            cx.release(amount)
        for axis in range(3):
            part = cx.binary('mul_rows', mask, incoming.rows(port, 1).cols(axis))
            cx.issue('add', impulse.cols(axis), impulse.cols(axis), part)
            cx.release(part)
    floor = cx.binary('mul_rows', ones, fields['minimum_mass'])
    available = cx.binary('sub', stock, floor)
    limited = cx.binary('greater', demand, available)
    fraction = emit_recip_or(cx, demand, limited, 0.)
    cx.issue('mul', fraction, fraction, available)
    ratio = cx.select(limited, fraction, ones)
    retained = cx.binary('sub', stock, demand)
    below = cx.binary('greater', floor, retained)
    cx.issue('copy_if', retained, floor, below)
    updated = cx.binary('add', retained, added)
    inverse = emit_recip_or(cx, updated, free, 0.)
    mixed = restore._scale(cx, speed, retained)
    cx.issue('add', mixed, mixed, impulse)
    reaction = cx.binary('neg', impulse)
    empty = cx.binary('le', added, 0.)
    zero = _zero(cx, nodes)
    fixed = cx.binary('le', free, 0.)
    for axis in range(3):
        cx.issue('mul', mixed.cols(axis), mixed.cols(axis), inverse)
        cx.issue('copy_if', mixed.cols(axis), speed.cols(axis), empty)
        cx.issue('copy_if', mixed.cols(axis), zero, fixed)
        cx.issue('copy_if', reaction.cols(axis), zero, free)
    accepted = cx.binary('copy', flow)
    for port, mask in enumerate(masks):
        scale = restore._dot(cx, mask, ratio)
        value = cx.binary('mul', scale, flow.rows(port, 1))
        cx.issue('copy_if', accepted.rows(port, 1), value, negative.rows(port, 1))
        for axis in range(3):
            carried = restore._dot(cx, mask, speed.cols(axis))
            cx.issue('copy_if', inflow.rows(port, 1).cols(axis), carried, negative.rows(port, 1))
            cx.release(carried)
        for tile in (mask, scale, value):
            cx.release(tile)
    fields.update(mass=updated, inv_mass=inverse, mixed_velocity=mixed, port_reaction=reaction, accepted=accepted,
                  remainder=cx.binary('sub', flow, accepted), momentum=restore._scale(cx, inflow, accepted))
    unchanged = cx.binary('sub', updated, stock)
    cx.issue('abs', unchanged, unchanged)
    cx.issue('le', unchanged, unchanged, 0.)
    for tile in (slots, speed, positive, inflow, incoming, negative, deposits, withdrawals, demand, added, impulse,
                 ones, floor, available, limited, fraction, ratio, retained, below, empty, zero, fixed):
        cx.release(tile)
    return free, unchanged


def _edge(cx, binding, edge, sweep, unchanged, warm_scale, inverse_dt, inverse_dt2):
    fields = cx.fields
    left, right = map(int, binding.endpoints[edge])
    position = fields['position']
    delta = cx.binary('sub', position.rows(left, 1), position.rows(right, 1))
    length = _normalize(cx, delta)
    weight = cx.binary('add', fields['inv_mass'].rows(left, 1), fields['inv_mass'].rows(right, 1))
    zero = _zero(cx, 1)
    usable = cx.binary('greater', weight, zero)
    separated = cx.binary('greater', length, zero)
    cx.issue('mul', usable, usable, separated)
    cx.issue('mul', usable, usable, fields['constraint_valid'].rows(edge, 1))
    multiplier = fields['multiplier'].rows(edge, 1)
    if sweep == 0:
        for mask in (fields['old_valid'].rows(edge, 1), unchanged.rows(left, 1), unchanged.rows(right, 1)):
            cx.issue('mul', usable, usable, mask)
        seed = cx.binary('mul', fields['old_multiplier'].rows(edge, 1), warm_scale)
        change = cx.select(usable, seed, 0.)
        cx.issue('copy', fields['initial_multiplier'].rows(edge, 1), change)
        cx.release(seed)
    else:
        cx.issue('copy', fields['history_valid'].rows(edge, 1), usable)
        alpha = cx.binary('scale', inverse_dt2, float(binding.compliance[edge]))
        cx.issue('add', weight, weight, alpha)
        cx.issue('mul', alpha, alpha, multiplier)
        cx.issue('offset', length, length, -float(binding.rest_length[edge]))
        cx.issue('add', length, length, alpha)
        change = emit_recip_or(cx, weight, usable, 0.)
        cx.issue('mul', change, change, length)
        cx.issue('neg', change, change)
        cx.release(alpha)
    cx.issue('add', multiplier, multiplier, change)
    correction = restore._scale(cx, delta, change)
    for index, op in ((left, 'add'), (right, 'sub')):
        if binding.inv_mass[index] == 0:
            target = fields['constraint_reaction'].rows(index, 1)
            factor = inverse_dt
            op = 'sub' if op == 'add' else 'add'
        else:
            target = position.rows(index, 1)
            factor = fields['inv_mass'].rows(index, 1)
        term = restore._scale(cx, correction, factor)
        cx.issue(op, target, target, term)
        cx.release(term)
    for tile in (delta, length, weight, zero, usable, separated, change, correction):
        cx.release(tile)


def emit(cx, model, constants):
    binding, iterations = model
    fields = cx.fields
    free, unchanged = _exchange(cx, binding)
    nodes = free.shape[0]
    original, step = fields['position'], fields['timestep']
    velocity = restore._scale(cx, fields['acceleration'], step)
    cx.issue('add', velocity, velocity, fields['mixed_velocity'])
    predicted = cx.binary('copy', original)
    zero = _zero(cx, nodes)
    locked = cx.binary('le', free, 0.)
    for axis in range(3):
        cx.issue('copy_if', velocity.cols(axis), zero, locked)
    displacement = restore._scale(cx, velocity, step)
    cx.issue('add', displacement, displacement, original)
    for axis in range(3):
        cx.issue('copy_if', predicted.cols(axis), displacement.cols(axis), free)
    cx.release(displacement)
    edges = max(1, len(binding.endpoints))
    position = cx.binary('copy', predicted)
    reaction = _zero(cx, nodes, 3)
    fields.update(position=position, predicted_position=predicted, constraint_reaction=reaction,
                  old_multiplier=fields['multiplier'], old_valid=fields['history_valid'],
                  multiplier=_zero(cx, edges), history_valid=_zero(cx, edges), initial_multiplier=_zero(cx, edges))
    inverse_dt = emit_recip(cx, step)
    scalar_zero = _zero(cx, 1)
    if iterations and len(binding.endpoints):
        square = cx.binary('mul', step, step)
        inverse_dt2 = emit_recip(cx, square)
        valid_dt = cx.binary('greater', fields['old_timestep'], scalar_zero)
        scale = emit_recip_or(cx, fields['old_timestep'], valid_dt, 0.)
        cx.issue('mul', scale, scale, step)
        cx.issue('mul', scale, scale, scale)
        for sweep in range(iterations + 1):
            for edge in range(edges):
                _edge(cx, binding, edge, sweep, unchanged, scale, inverse_dt, inverse_dt2)
        fields['multiplier'] = cx.select(fields['history_valid'], fields['multiplier'], 0.)
        for tile in (square, inverse_dt2, valid_dt, scale):
            cx.release(tile)
    solved = cx.temp(edges, 1, nl.int32)
    cx.issue('copy', solved, fields['history_valid'])
    cx.release(fields['history_valid'])
    fields['history_valid'] = solved
    mass = cx.select(free, fields['mass'], 0.)
    impulse = restore._scale(cx, velocity, mass)
    cx.issue('add', impulse, impulse, reaction)
    total = restore._reduce(cx, mass)
    present = cx.binary('greater', total, scalar_zero)
    reciprocal = emit_recip_or(cx, total, present, 0.)
    radius = cx.binary('copy', original)
    ones = cx.binary('fill', free, 1.)
    for axis in range(3):
        center = restore._dot(cx, position.cols(axis), mass)
        cx.issue('mul', center, center, reciprocal)
        offset = cx.binary('mul_rows', ones, center)
        cx.issue('sub', radius.cols(axis), radius.cols(axis), offset)
        cx.release(center)
        cx.release(offset)
    torque = emit_cross(cx, radius, impulse)
    for name, source in (('target_linear', impulse), ('target_angular', torque)):
        fields[name] = cx.temp(1, 3)
        for axis in range(3):
            component = restore._reduce(cx, source.cols(axis))
            cx.issue('copy', fields[name].cols(axis), component)
            cx.release(component)
    shift = cx.binary('sub', position, predicted)
    recovered = restore._scale(cx, shift, inverse_dt)
    cx.issue('add', recovered, recovered, velocity)
    fixed = cx.temp(nodes, 3)
    for axis in range(3):
        cx.issue('copy', fixed.cols(axis), locked)
    inventory = fields['mass']
    for tile in (free, unchanged, velocity, zero, locked, inverse_dt, scalar_zero, impulse, total, present,
                 reciprocal, radius, torque, shift):
        cx.release(tile)
    fields.update(mass=mass, fixed=fixed, valid=ones, velocity=recovered)
    restore.emit(cx, nodes, ())
    fields['mass'] = inventory


def build(binding, ports, iterations, G=1):
    cx = conv.Context(G)
    nodes, edges, ports = max(1, len(binding.node_id)), max(1, len(binding.endpoints)), max(1, ports)
    layout = ((nodes, 3), (nodes, 3), (nodes, 1), (nodes, 3), (ports, 1), (ports, 1), (ports, 3),
              (edges, 1), (edges, 1), (edges, 1), (1, 1), (1, 1), (1, 1))
    types = []
    for name, shape in zip(BINDING.reads, layout, strict=True):
        integer = name in ('node', 'history_valid', 'constraint_valid')
        types.append(np.int32 if integer else np.float32)
        cx.fields[name] = cx.temp(*shape, nl.int32 if integer else nl.float32)
    emit(cx, (binding, iterations), ())
    shapes, dtypes, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    outputs = tuple(cx.fields[name].slot for name in BINDING.writes)
    cx.instructions['DMA'] += len(types) + len(outputs)

    @nki.jit
    def mass_kernel(position, velocity, mass, acceleration, node, request, inflow_velocity, multiplier,
                    history_valid, constraint_valid, old_timestep, timestep, minimum_mass):
        slots = [nl.ndarray(shapes[index], dtype=dtypes[index], buffer=nl.sbuf) for index in range(len(shapes))]
        for index, field in enumerate((position, velocity, mass, acceleration, node, request, inflow_velocity,
                                       multiplier, history_valid, constraint_valid, old_timestep, timestep,
                                       minimum_mass)):
            nisa.dma_copy(dst=slots[index], src=field)
        restore.execute_ops(slots, ops)
        result = []
        for index in outputs:
            out = nl.ndarray(shapes[index], dtype=dtypes[index], buffer=nl.shared_hbm)
            nisa.dma_copy(dst=out, src=slots[index])
            result.append(out)
        return tuple(result)

    return conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions, cx.slot_bytes,
                       mass_kernel, shapes[:len(types)], tuple(types))


def _pad(value, fill=0):
    if value.shape[1]:
        return value
    return np.full((len(value), 1, *value.shape[2:]), fill, value.dtype)


def pbd_mass_ports(state, mass, timestep, acceleration, iterations, node, request, inflow_velocity,
                   *, minimum_mass, constraint_valid=None):
    """Advance a mass-port batch, retaining the caller's state and binding types."""
    if any(array.dtype != np.float32 for array in (state.position, mass, acceleration, request, inflow_velocity)):
        raise TypeError('expected float32 state and flows')
    step, floor = (np.asarray(value, np.float32) for value in (timestep, minimum_mass))
    if any(value.ndim or not np.isfinite(value) or value <= 0 for value in (step, floor)):
        raise ValueError('expected finite positive scalar timestep and minimum mass')
    nenv, nodes = state.position.shape[:2]
    edges = len(state.binding.endpoints)
    if mass.shape != (nenv, nodes) or not np.isfinite(mass).all() or (mass < floor).any():
        raise ValueError('invalid stock')
    if (node.ndim != 2 or node.shape[0] != nenv or node.dtype.kind not in 'iu' or (node < 0).any()
            or (node >= nodes).any() or request.shape != node.shape or inflow_velocity.shape != (*node.shape, 3)
            or not np.isfinite(request).all() or not np.isfinite(inflow_velocity[request > 0]).all()):
        raise ValueError('invalid port layout or flow')
    if not isinstance(iterations, (int, np.integer)) or isinstance(iterations, bool) or iterations < 0:
        raise ValueError('expected nonnegative integer iterations')
    if acceleration.shape != state.position.shape:
        raise ValueError('invalid acceleration shape')
    if constraint_valid is None:
        constraint_valid = np.ones_like(state.history_valid)
    if constraint_valid.shape != (nenv, edges) or constraint_valid.dtype != np.bool_:
        raise ValueError('expected boolean constraint mask')
    ports = node.shape[1]
    kernel = build(state.binding, ports, iterations)
    data = SimpleNamespace(nenv=nenv, position=_pad(state.position), velocity=_pad(state.velocity),
                           mass=_pad(mass, floor), acceleration=_pad(acceleration), node=_pad(node),
                           request=_pad(request), inflow_velocity=_pad(inflow_velocity),
                           multiplier=_pad(state.multiplier),
                           history_valid=_pad(state.history_valid), constraint_valid=_pad(constraint_valid),
                           old_timestep=state.timestep, timestep=np.broadcast_to(step, (nenv,)),
                           minimum_mass=np.broadcast_to(floor, (nenv,)))
    batches = [kernel.simulate_batch(*args) for args in kernel.batches(data)]
    vector = (max(nodes, 1), 3)
    particle, edge, port = ((max(size, 1),) for size in (nodes, edges, ports))
    shapes = (vector, edge, edge, (), particle, particle, port, port, (*port, 3), vector, edge, vector, vector,
              vector, (3,), (3,), (3,), (6, 6), (3, 3), (), vector, vector, (3,), (3,))
    values = {}
    for index, (name, shape) in enumerate(zip(kernel.writes, shapes, strict=True)):
        value = (np.concatenate([batch[index] for batch in batches]).reshape(-1, *shape)[:nenv] if batches
                 else np.empty((0, *shape), np.float32))
        if name in ('multiplier', 'initial_multiplier', 'history_valid'):
            value = value[:, :edges]
        elif name in ('accepted', 'remainder', 'momentum'):
            value = value[:, :ports]
        elif name in ('mass', 'inv_mass', 'position', 'velocity', 'correction', 'mixed_velocity',
                      'predicted_position', 'port_reaction', 'constraint_reaction'):
            value = value[:, :nodes]
        values[name] = value
    values['rank'] = values['rank'].astype(np.int64)
    result = state._replace(position=values['position'], velocity=values['velocity'], multiplier=values['multiplier'],
                            history_valid=values['history_valid'].astype(bool), timestep=values['timestep'])
    recovery = restore.MomentumRestore(*(values[name] for name in restore.BINDING.writes))
    return MassPortStep(result, *(values[name] for name in _EXCHANGE), recovery)
