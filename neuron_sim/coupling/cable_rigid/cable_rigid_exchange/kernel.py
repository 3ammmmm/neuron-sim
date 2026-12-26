"""Material-addressed cable loads and rigid reactions at frozen geometry."""

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.cable.core.cable_axial_force.kernel import _unit_and_length
from neuron_sim.cable.core.cable_remesh.kernel import _scratch
from neuron_sim.coupling.cable_rigid.cable_rigid_coupling import kernel as coupling
from neuron_sim.coupling.cable_rigid.cable_rigid_exchange.static import BINDING
from neuron_sim.coupling.cable_rigid.cable_rigid_exchange.static import Exchange as Exchange
from neuron_sim.coupling.cable_rigid.cable_rigid_exchange.static import pack as pack
from neuron_sim.coupling.cable_rigid.cable_rigid_exchange.static import unpack as unpack
from neuron_sim.coupling.cable_rigid.cable_rigid_exchange.static import _INT, _shapes
from neuron_sim.primitives.prim_recip import emit_recip_or
from neuron_sim.primitives.vector_math import kernel as _math
from neuron_sim.runtime import conv as _conv


def _match(cx, ids, key, enabled):
    mismatch = cx.temp(*ids.shape, nl.int32)
    cx.ops.append(('xor_rows', mismatch.ref(), ids.ref(), key.ref()))
    cx.instructions['Vector'] += 1
    return cx.select(mismatch, cx.binary('fill', enabled, 0.), enabled)


def _execute(slots, ops):
    for op, dest, left, right in ops:
        if op == 'xor_rows':
            source = _conv._view(slots, left)
            key = _conv._view(slots, right).broadcast(2, source.shape[2])
            nisa.tensor_tensor(dst=_conv._view(slots, dest), data1=source, data2=key,
                               op=nl.bitwise_xor, engine=nisa.vector_engine)
        else:
            _conv.execute_ops(slots, ((op, dest, left, right),))


def _locate(cx, cables, nodes):
    """Track strict neighbours and exact hits separately to give knots right precedence."""
    fields, op = cx.fields, cx.binary
    coord = fields['coordinate']
    one = op('fill', coord, 1.)
    enabled = op('ge', fields['connection_id'], 0)
    absolute = op('lt', fields['target_node'], 0)
    slot, left, right, exact = (op('fill', coord, -1.) for _ in range(4))
    low, high, material = (op('fill', coord, 0.) for _ in range(3))
    for cable in range(cables):
        with _scratch(cx):
            selected = _match(cx, fields['target_cable'], fields['cable_id'].rows(cable, 1), enabled)
            cx.issue('copy_if', slot, op('fill', coord, float(cable)), selected)
            reverse = op('mul_rows', one, fields['reverse'].rows(cable, 1))
            forward = op('sub', one, reverse)
            for node in range(nodes):
                with _scratch(cx):
                    index = cable * nodes + node
                    identity = fields['node_id'].rows(index, 1)
                    live = op('mul_rows', selected, op('ge', identity, 0))
                    value = op('mul_rows', one, fields['arc'].rows(index, 1))
                    number = op('fill', coord, float(node))
                    below = op('greater', coord, value)
                    above = op('greater', value, coord)
                    equal = op('sub', one, op('add', below, above))
                    direct = _match(cx, fields['target_node'], identity, live)
                    hit = cx.select(absolute, op('mul', live, equal), direct)
                    cx.issue('copy_if', exact, number, hit)
                    cx.issue('copy_if', material, value, hit)
                    eligible = op('mul', live, absolute)
                    for side, bound, test, replace in ((left, low, below, forward), (right, high, above, reverse)):
                        take = op('mul', eligible, test)
                        cx.issue('mul', take, take, cx.select(replace, one, op('lt', side, 0.)))
                        cx.issue('copy_if', side, number, take)
                        cx.issue('copy_if', bound, value, take)

    has_left, has_right, hit = (op('ge', index, 0.) for index in (left, right, exact))
    between = op('mul', has_left, has_right)
    active = cx.select(hit, one, between)
    cx.issue('copy_if', material, coord, between)
    terminal = op('mul', has_left, op('sub', one, has_right))
    cx.issue('copy_if', left, exact, op('mul', hit, op('sub', one, terminal)))
    cx.issue('copy_if', right, exact, op('mul', hit, op('sub', one, has_right)))
    inverse = emit_recip_or(cx, op('sub', high, low), between, 0.)
    fraction = cx.select(between, op('mul', op('sub', coord, low), inverse), 0.)
    fields.update(fraction=cx.select(hit, terminal, fraction), material=material)
    for name, value in (('active', active), ('cable_slot', slot), ('left', left), ('right', right)):
        fields[name] = cx.temp(*coord.shape, nl.int32)
        cx.issue('copy', fields[name], value if name == 'active' else cx.select(active, value, -1.))
    return active, slot, left, right


def _masks(cx, index, count, active):
    masks = []
    for number in range(count):
        mask = cx.binary('ge', index, number)
        upper = cx.binary('le', index, number)
        cx.issue('mul', mask, mask, upper)
        cx.issue('mul', mask, mask, active)
        cx.release(upper)
        masks.append(mask)
    return masks


def _loads(cx, active, bodies):
    fields, op = cx.fields, cx.binary
    masks = _masks(cx, fields['body_id'], bodies, active)
    grid = fields['position'], fields['velocity']
    for name in ('position', 'velocity'):
        fields[name] = op('fill', fields['anchor'], 0.)
    local = op('fill', fields['anchor'], 0.)
    for axis in range(3):
        cx.issue('copy_if', local.cols(axis), fields['anchor'].cols(axis), active)
    arm = coupling._bind(cx, tuple(range(active.shape[0])), masks, local)
    fields.update(anchor_position=fields['position'], anchor_velocity=fields['velocity'])
    fields['position'], fields['velocity'] = grid
    tangent = op('sub', fields['anchor_position'], fields['point'])
    length, defined = _unit_and_length(cx, tangent)
    speed = op('sub', fields['anchor_velocity'], fields['point_velocity'])
    rate = _math.emit_dot3(cx, speed, tangent)
    extension = op('sub', length, fields['rest_length'])
    trial = op('add', op('mul', extension, fields['stiffness']), op('mul', rate, fields['damping']))
    zero = op('fill', active, 0.)
    taut = op('mul', op('mul', active, defined), op('mul', op('greater', extension, zero), op('greater', trial, zero)))
    fields['tension'] = cx.select(taut, trial, 0.)
    fields['point_force'] = _math._scale(cx, fields['tension'], tangent)
    reaction = op('neg', fields['point_force'])
    for name, load in (('body_force', reaction), ('body_torque', _math.emit_cross(cx, arm, reaction))):
        fields[name] = op('fill', fields['xpos'], 0.)
        coupling._reduce(cx, load, masks, fields[name])


def emit(cx, cables, nodes, bodies):
    fields, op = cx.fields, cx.binary
    resident = set(range(len(cx.shapes))) - cx.free
    active, slot, left, right = _locate(cx, cables, nodes)
    base = op('scale', slot, float(nodes))
    fraction = fields['fraction']
    sides = [(_masks(cx, op('add', base, index), cables * nodes, active), weight)
             for index, weight in ((left, op('sub', op('fill', fraction, 1.), fraction)), (right, fraction))]
    for source, name in (('position', 'point'), ('velocity', 'point_velocity')):
        terms = [_math._scale(cx, weight, coupling._gather_body(cx, fields[source], masks)) for masks, weight in sides]
        fields[name] = op('add', *terms)
    fields['node_force'] = op('fill', fields['position'], 0.)
    _loads(cx, active, bodies)
    for masks, weight in sides:
        coupling._reduce(cx, _math._scale(cx, weight, fields['point_force']), masks, fields['node_force'])
    for source, name in (('node_force', 'node_impulse'), ('body_force', 'body_impulse'),
                         ('body_torque', 'angular_impulse'), ('point_force', 'history_impulse')):
        step = op('mul_rows', op('fill', fields[source].cols(0), 1.), fields['dt'])
        impulse = _math._scale(cx, step, fields[source])
        if name == 'history_impulse':
            masks = [_match(cx, fields['connection_id'], fields['history_id'].rows(old, 1), active)
                     for old in range(active.shape[0])]
            impulse = op('add', impulse, coupling._gather_body(cx, fields[name], masks))
        fields[name] = impulse
    fields['history_id'] = cx.temp(*active.shape, nl.int32)
    cx.issue('fill', fields['history_id'], fields['history_id'], -1)
    cx.issue('copy_if', fields['history_id'], fields['connection_id'], active)
    fields['committed'] = fields['frame']
    resident.update(tile.slot for tile in fields.values())
    for slot in set(range(len(cx.shapes))) - resident - cx.free:
        rows, width = cx.shapes[slot][2:]
        cx.release(_conv.Tile(slot, 0, rows, 0, width))


def build(ncable, nnode, nlink, nbody, G=1):
    if min(ncable, nnode, nlink, nbody) < 1:
        raise ValueError('expected positive slot capacities')
    cx = _conv.Context(G)
    types = []
    for name, shape in zip(BINDING.reads, _shapes(ncable, nnode, nlink, nbody), strict=True):
        integer = name in _INT or name == 'reverse'
        types.append(np.int32 if integer else np.float32)
        rows = ncable * nnode if name in ('node_id', 'arc', 'position', 'velocity') else shape[0] if shape else 1
        width = shape[-1] if name in ('position', 'velocity', 'anchor', 'xpos', 'xquat', 'body_velocity',
                                     'omega', 'history_impulse') else 1
        cx.fields[name] = cx.temp(rows, width, nl.int32 if integer else nl.float32)
    emit(cx, ncable, nnode, nbody)
    shapes, dtypes, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    outputs = tuple(cx.fields[name].slot for name in BINDING.writes)
    cx.instructions['DMA'] += len(types) + len(outputs)

    @nki.jit
    def kernel(cable_id, reverse, node_id, arc, position, velocity, connection_id, target_cable, target_node,
               coordinate, body_id, anchor, rest_length, stiffness, damping, xpos, xquat, body_velocity, omega,
               dt, frame, arc_frame, committed, history_id, history_impulse):
        inputs = (cable_id, reverse, node_id, arc, position, velocity, connection_id, target_cable, target_node,
                  coordinate, body_id, anchor, rest_length, stiffness, damping, xpos, xquat, body_velocity, omega,
                  dt, frame, arc_frame, committed, history_id, history_impulse)
        slots = [nl.ndarray(shape, dtypes[index], buffer=nl.sbuf) for index, shape in enumerate(shapes)]
        for index, source in enumerate(inputs):
            nisa.dma_copy(dst=slots[index], src=source)
        _execute(slots, ops)
        results = []
        for index in outputs:
            result = nl.ndarray(shapes[index], dtypes[index], buffer=nl.shared_hbm)
            nisa.dma_copy(dst=result, src=slots[index])
            results.append(result)
        return tuple(results)

    return _conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions, cx.slot_bytes,
                        kernel, shapes[:len(types)], tuple(types))


def run(*args, **kwargs):
    data = pack(*args, **kwargs)
    kernel = build(*data.arc.shape[1:], data.connection_id.shape[1], data.xpos.shape[1])
    return unpack(kernel.simulate(data))
