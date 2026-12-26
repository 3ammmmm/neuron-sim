"""One resident SPH / axial cable / rigid anchor step, with static incidence."""

from collections import Counter, namedtuple

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.runtime import conv as _conv
from neuron_sim.primitives.vector_math import kernel as _math
from neuron_sim.primitives.prim_recip import emit_recip, emit_recip_or
from neuron_sim.primitives.prim_rsqrt import emit_normalize3, emit_rsqrt
from neuron_sim.types import Binding, make_data_class

_READS = ('pos', 'vel', 'mass', 'density', 'valid', 'position', 'velocity', 'inv_mass',
          'rest_length', 'stiffness', 'damping', 'smoothing_length', 'axial_drag', 'transverse_drag',
          'body_id', 'anchor', 'xpos', 'xquat', 'body_velocity', 'omega', 'body_mass', 'inertia',
          'dt', 'fraction', 'edge_valid', 'node_valid', 'fixed', 'body_fixed')
_LOADS = ('sample_pos', 'sample_vel', 'tangent', 'fluid_vel', 'segment_force', 'particle_force',
          'drag_force', 'tension', 'node_force', 'reaction', 'body_force', 'body_torque')
_STATE = ('pos', 'vel', 'position', 'velocity')
_BODY = ('world_inertia', 'inv_inertia', 'body_inv_mass', 'body_velocity', 'omega', 'xpos', 'xquat')
BINDING = Binding('sph_cable_body', _READS, _LOADS + _STATE + _BODY)
CableBodyStep = namedtuple('CableBodyStep', _LOADS + _STATE + ('body',))
FreeMotionResult = namedtuple('FreeMotionResult', 'inertia inv_inertia inv_mass velocity omega xpos xquat')
_Data = make_data_class(dict.fromkeys(_READS + BINDING.writes))


def _layout(nparticle, nnode, nedge, nbody):
    shapes = {}
    for count, vectors, scalars in (
        (nparticle, 'pos vel particle_force', 'mass density valid'),
        (nnode, 'position velocity anchor drag_force node_force reaction', 'inv_mass body_id node_valid fixed'),
        (nedge, 'sample_pos sample_vel tangent fluid_vel segment_force',
         'rest_length stiffness damping axial_drag transverse_drag fraction edge_valid tension'),
        (nbody, 'xpos body_velocity omega body_force body_torque', 'body_mass body_fixed body_inv_mass'),
    ):
        shapes.update(dict.fromkeys(vectors.split(), (count, 3)))
        shapes.update(dict.fromkeys(scalars.split(), (count, 1)))
    shapes.update(xquat=(nbody, 4), dt=(1, 1), smoothing_length=(1, 1))
    shapes.update(dict.fromkeys(('inertia', 'world_inertia', 'inv_inertia'), (nbody, 9)))
    return shapes


def _where(cx, mask, value, other=0.):
    result = cx.binary('copy', other) if isinstance(other, _conv.Tile) else cx.binary('fill', value, other)
    for col in range(value.shape[1]):
        cx.issue('copy_if', result.cols(col), value.cols(col), mask)
    return result


def _positive(cx, value):
    return cx.binary('greater', value, cx.binary('fill', value, 0.))


def _live(cx):
    return set(range(len(cx.shapes))) - cx.free


def _release_scratch(cx, keep):
    for slot in _live(cx) - keep:
        rows, width = cx.shapes[slot][2:]
        cx.release(_conv.Tile(slot, 0, rows, 0, width))


def _bind(cx, state, position, velocity, node, body, mask):
    center, quat, linear, spin = (field.rows(body, 1) for field in state)
    arm = _math.emit_rotate(cx, cx.fields['anchor'].rows(node, 1), quat)
    point = cx.binary('add', center, arm)
    speed = cx.binary('add', linear, _math.emit_cross(cx, spin, arm))
    for target, source in ((position, point), (velocity, speed)):
        for col in range(3):
            cx.issue('copy_if', target.rows(node, 1).cols(col), source.cols(col), mask)
    return arm


def _motion(cx, out):
    fields, op = cx.fields, cx.binary
    mass, quat, spin = fields['body_mass'], fields['xquat'], fields['omega']
    dynamic = op('mul', _positive(cx, mass), op('lt', fields['body_fixed'], 1.))
    inverse_mass = emit_recip_or(cx, mass, dynamic, 0.)
    rotation = _math.emit_quat_to_mat(cx, quat)
    world = _math.emit_mat_mat(cx, _math.emit_mat_mat(cx, rotation, fields['inertia']),
                               _math.emit_mat_t(cx, rotation))
    rows = [world.cols(3 * index, 3) for index in range(3)]
    cofactors = [_math.emit_cross(cx, rows[(index + 1) % 3], rows[(index + 2) % 3]) for index in range(3)]
    det = _math.emit_dot3(cx, rows[0], cofactors[0])
    adjugate = _math.emit_mat_t(cx, _math._join(cx, *cofactors))
    inverse = _where(cx, dynamic, _math._scale(cx, emit_recip_or(cx, det, dynamic, 0.), adjugate))
    momentum = _math.emit_mat_vec(cx, world, spin)
    net = op('sub', out['body_torque'], _math.emit_cross(cx, spin, momentum))
    alpha = _math.emit_mat_vec(cx, inverse, net)
    dt = op('mul_rows', dynamic, fields['dt'])
    linear = _math.emit_scale_add(cx, fields['body_velocity'], dt, _math._scale(cx, inverse_mass, out['body_force']))
    omega = _math.emit_scale_add(cx, spin, dt, alpha)
    center = _math.emit_scale_add(cx, fields['xpos'], dt, linear)
    axis, speed = emit_normalize3(cx, omega)
    delta = _math.emit_axis_angle_to_quat(cx, axis, op('mul', speed, dt))
    orientation = _math._normalize_quat(cx, _math.emit_quat_mul(cx, delta, quat))
    out.update(world_inertia=world, inv_inertia=inverse, body_inv_mass=inverse_mass)
    state = center, orientation, linear, omega
    for name, value in zip(('xpos', 'xquat', 'body_velocity', 'omega'), state, strict=True):
        out[name] = _where(cx, dynamic, value, fields[name])


def _advance(cx, position, velocity, force, inverse, active):
    dt = cx.binary('mul_rows', active, cx.fields['dt'])
    speed = _math.emit_scale_add(cx, velocity, dt, _math._scale(cx, inverse, force))
    point = _math.emit_scale_add(cx, position, dt, speed)
    return _where(cx, active, point, position), _where(cx, active, speed, velocity)


def _exchange(cx, out, edge, start, end, position, velocity, volume, radius_inv):
    fields, op = cx.fields, cx.binary

    def param(name):
        return fields[name].rows(edge, 1)

    def save(name, value):
        cx.issue('copy', out[name].rows(edge, 1), value)

    def interpolate(values):
        origin = _where(cx, enabled, values.rows(start, 1))
        change = op('sub', _where(cx, enabled, values.rows(end, 1)), origin)
        return _math.emit_scale_add(cx, origin, fraction, change), change

    fraction = param('fraction')
    enabled = param('edge_valid')
    for node in (start, end):
        enabled = op('mul', enabled, fields['node_valid'].rows(node, 1))
    sample, delta = interpolate(position)
    speed, change = interpolate(velocity)
    square = _math.emit_dot3(cx, delta, delta)
    active = _positive(cx, square)
    reciprocal = emit_rsqrt(cx, cx.select(active, square, 1.))
    length = op('mul', square, reciprocal)
    tangent = _math._scale(cx, reciprocal, delta)
    save('sample_pos', sample)
    save('sample_vel', speed)
    save('tangent', tangent)

    ones = op('fill', fields['pos'], 1.)
    offset = op('sub', fields['pos'], op('mul_rows', ones, sample))
    scaled = op('mul_rows', offset, _math._join(cx, radius_inv, radius_inv, radius_inv))
    kernel = op('offset', op('neg', _math.emit_dot3(cx, scaled, scaled)), 1.)
    kernel = cx.select(_positive(cx, kernel), kernel, 0.)
    weights = op('mul', volume, op('mul', kernel, op('mul', kernel, kernel)))
    total = op('copy', weights.rows(0, 1))
    for particle in range(1, weights.shape[0]):
        cx.issue('add', total, total, weights.rows(particle, 1))
    wet = op('mul', active, _positive(cx, total))
    weights = op('mul_rows', weights, emit_recip_or(cx, total, wet, 0.))
    slip = op('sub', fields['vel'], op('mul_rows', ones, speed))
    weighted = _math._scale(cx, weights, _where(cx, _positive(cx, weights), slip))
    relative = op('copy', weighted.rows(0, 1))
    for particle in range(1, weights.shape[0]):
        cx.issue('add', relative, relative, weighted.rows(particle, 1))
    save('fluid_vel', _where(cx, wet, op('add', speed, relative)))
    parallel = _math._scale(cx, _math.emit_dot3(cx, relative, tangent), tangent)
    axial = _math._scale(cx, op('mul', length, param('axial_drag')), parallel)
    transverse = _math._scale(cx, op('mul', length, param('transverse_drag')), op('sub', relative, parallel))
    load = op('add', axial, transverse)
    save('segment_force', load)
    back = _math._scale(cx, weights, op('mul_rows', ones, load))
    cx.issue('sub', out['particle_force'], out['particle_force'], back)

    rate = _math.emit_dot3(cx, change, tangent)
    elastic = op('mul', param('stiffness'), op('sub', length, param('rest_length')))
    tension = cx.select(active, op('add', elastic, op('mul', param('damping'), rate)), 0.)
    save('tension', tension)
    pull = _math._scale(cx, tension, tangent)
    for node, share, sign in ((start, op('offset', op('neg', fraction), 1.), 'add'), (end, fraction, 'sub')):
        drag = out['drag_force'].rows(node, 1)
        spring = out['node_force'].rows(node, 1)
        cx.issue('add', drag, drag, _math._scale(cx, share, load))
        cx.issue(sign, spring, spring, pull)


def emit(cx, edges):
    fields, op = cx.fields, cx.binary
    borrowed = _live(cx)
    count = fields['xpos'].shape[0]
    shapes = _layout(fields['pos'].shape[0], fields['position'].shape[0], len(edges), count)
    out = {name: cx.temp(*shapes[name]) for name in _LOADS if name != 'reaction'}
    for name in ('particle_force', 'drag_force', 'node_force', 'body_force', 'body_torque'):
        cx.issue('fill', out[name], out[name], 0.)
    position, velocity = (op('copy', fields[name]) for name in ('position', 'velocity'))
    body_fields = ('xpos', 'xquat', 'body_velocity', 'omega')
    bindings = []
    degree = Counter(node for pair in edges for node in pair)
    for node in sorted(degree):
        if degree[node] != 1:
            continue
        for body in range(count):
            owner = fields['body_id'].rows(node, 1)
            match = op('lt', op('abs', op('offset', owner, -float(body))), .5)
            mask = op('mul', match, fields['node_valid'].rows(node, 1))
            arm = _bind(cx, [fields[key] for key in body_fields], position, velocity, node, body, mask)
            bindings.append((node, body, mask, arm))

    active = fields['valid']
    for name in ('mass', 'density', 'pos', 'vel'):
        value = fields[name]
        finite = op('lt', op('abs', value), float('inf'))
        for col in range(value.shape[1]):
            active = op('mul', active, finite.cols(col))
        if name in ('mass', 'density'):
            active = op('mul', active, _positive(cx, value))
    volume = op('mul', cx.select(active, fields['mass'], 0.), emit_recip_or(cx, fields['density'], active, 0.))
    radius_inv = emit_recip(cx, fields['smoothing_length'])
    resident = _live(cx)
    for edge, (start, end) in enumerate(edges):
        _exchange(cx, out, edge, start, end, position, velocity, volume, radius_inv)
        _release_scratch(cx, resident)
    out['pos'], out['vel'] = _advance(cx, fields['pos'], fields['vel'], out['particle_force'],
                                      emit_recip_or(cx, fields['mass'], active, 0.), active)
    force = out['node_force']
    cx.issue('add', force, force, out['drag_force'])
    free = op('mul', op('lt', fields['fixed'], 1.), op('lt', fields['body_id'], 0.))
    free = op('mul', free, _positive(cx, fields['inv_mass']))
    constrained = op('mul', fields['node_valid'], op('lt', free, 1.))
    out['reaction'] = _where(cx, constrained, op('neg', force))
    out['position'], out['velocity'] = _advance(cx, position, velocity, force, fields['inv_mass'],
                                                op('mul', free, fields['node_valid']))
    for node, body, mask, arm in bindings:
        load = _where(cx, mask, force.rows(node, 1))
        torque = _where(cx, mask, _math.emit_cross(cx, arm, load))
        for name, term in (('body_force', load), ('body_torque', torque)):
            target = out[name].rows(body, 1)
            cx.issue('add', target, target, term)
    _motion(cx, out)
    for node, body, mask, _ in bindings:
        _bind(cx, [out[key] for key in body_fields], out['position'], out['velocity'], node, body, mask)
    _release_scratch(cx, borrowed | {tile.slot for tile in out.values()})
    fields.update(out)


def build(nparticle, nnode, edges, nbody, G=1):
    """Specialize only counts and directed incidence; ownership is a runtime field."""
    edges = np.asarray(edges)
    if min(nparticle, nnode, nbody, len(edges)) < 1 or edges.shape != (len(edges), 2):
        raise ValueError('expected positive counts and (S,2) edges')
    if edges.dtype.kind not in 'iu' or any(not 0 <= node < nnode for node in edges.flat):
        raise ValueError('invalid edge index')
    layout = _layout(nparticle, nnode, len(edges), nbody)
    cx = _conv.Context(G)
    for name in _READS:
        cx.fields[name] = cx.temp(*layout[name])
    emit(cx, edges.tolist())
    shapes, ops = tuple(cx.shapes), tuple(cx.ops)
    outputs = tuple(cx.fields[name].slot for name in BINDING.writes)
    cx.instructions['DMA'] = len(_READS) + len(outputs)

    @nki.jit
    def kernel(pos, vel, mass, density, valid, position, velocity, inv_mass, rest_length, stiffness, damping,
               smoothing_length, axial_drag, transverse_drag, body_id, anchor, xpos, xquat, body_velocity,
               omega, body_mass, inertia, dt, fraction, edge_valid, node_valid, fixed, body_fixed):
        inputs = (pos, vel, mass, density, valid, position, velocity, inv_mass, rest_length, stiffness, damping,
                  smoothing_length, axial_drag, transverse_drag, body_id, anchor, xpos, xquat, body_velocity,
                  omega, body_mass, inertia, dt, fraction, edge_valid, node_valid, fixed, body_fixed)
        slots = [nl.ndarray(shape, nl.float32, buffer=nl.sbuf) for shape in shapes]
        for index, source in enumerate(inputs):
            nisa.dma_copy(dst=slots[index], src=source)
        _conv.execute_ops(slots, ops)
        results = []
        for index in outputs:
            result = nl.ndarray(shapes[index], nl.float32, buffer=nl.shared_hbm)
            nisa.dma_copy(dst=result, src=slots[index])
            results.append(result)
        return tuple(results)

    return _conv.Kernel(BINDING.segment, _READS, BINDING.writes, G, cx.instructions, cx.slot_bytes,
                        kernel, shapes[:len(_READS)])


def pack(pos, vel, mass, density, valid, position, velocity, inv_mass, edges, rest_length, stiffness,
         damping, smoothing_length, axial_drag, transverse_drag, body_id, anchor, xpos, xquat,
         body_velocity, omega, body_mass, inertia, dt, *, fraction=0.5, edge_valid=True,
         node_valid=True, fixed=False, body_fixed=False):
    values = locals()
    nenv, nparticle = pos.shape[:2]
    nnode, nbody = position.shape[1], xpos.shape[1]
    layout = _layout(nparticle, nnode, len(edges), nbody)
    arrays = {}
    for name, (count, width) in layout.items():
        tail = {1: (), 3: (3,), 4: (4,), 9: (3, 3)}[width]
        shape = (nenv,) if name in ('dt', 'smoothing_length') else (nenv, count, *tail)
        if name not in _READS:
            arrays[name] = np.empty(shape, np.float32)
            continue
        value = np.asarray(values[name])
        if name in ('valid', 'node_valid', 'edge_valid', 'fixed', 'body_fixed') and value.dtype != np.bool_:
            raise ValueError('expected boolean masks')
        if name in (*_STATE, 'xpos', 'xquat', 'body_velocity', 'omega') and (
                value.dtype != np.float32 or value.shape != shape):
            raise ValueError(f'expected float32 {name} with shape {shape}')
        arrays[name] = np.broadcast_to(value, shape).astype(np.float32, copy=False)
    owner = arrays['body_id']
    if np.asarray(body_id).dtype.kind not in 'iu' or any(not -1 <= index < nbody for index in owner.flat):
        raise ValueError('invalid body id')
    degree = Counter(np.asarray(edges).flat)
    if any(degree[node] != 1 and index >= 0 and arrays['node_valid'][env, node]
           for env, row in enumerate(owner) for node, index in enumerate(row)):
        raise ValueError('only cable ends can be bound')
    return _Data(nenv, np.float32, **arrays)


def unpack(data):
    body = FreeMotionResult(*(getattr(data, name) for name in _BODY))
    return CableBodyStep(*(getattr(data, name) for name in _LOADS + _STATE), body)


def run(*args, **kwargs):
    data = pack(*args, **kwargs)
    edges = args[8] if len(args) > 8 else kwargs['edges']
    program = build(data.pos.shape[1], data.position.shape[1], edges, data.xpos.shape[1])
    return unpack(program.simulate(data))
