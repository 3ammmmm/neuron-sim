"""Two-way cable-end coupling with runtime ownership and a single device commit."""

from typing import NamedTuple

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.cable.core.cable_full_step import kernel as cable_full_step
from neuron_sim.constraint.maximal.maximal_free_motion import kernel as maximal_free_motion
from neuron_sim.primitives.vector_math import kernel as _math
from neuron_sim.runtime import conv as _conv
from neuron_sim.types import Binding, make_data_class


class FreeMotionResult(NamedTuple):
    inertia: np.ndarray
    inv_inertia: np.ndarray
    inv_mass: np.ndarray
    velocity: np.ndarray
    omega: np.ndarray
    xpos: np.ndarray
    xquat: np.ndarray


class CableRigidStep(NamedTuple):
    cable: cable_full_step.CableFullStep
    body_force: np.ndarray
    body_torque: np.ndarray
    body: FreeMotionResult


_BODY = ('xpos', 'xquat', 'body_velocity', 'omega', 'mass', 'body_inertia', 'force', 'torque', 'gravity', 'body_fixed')
_MOTION = ('inertia', 'inv_inertia', 'body_inv_mass', 'body_velocity', 'omega', 'xpos', 'xquat')
_CABLE = cable_full_step.BINDING
BINDING = Binding('cable_rigid_coupling', _CABLE.reads + ('body_id', 'anchor') + _BODY,
                  _CABLE.writes + ('body_force', 'body_torque') + _MOTION)
_Data = make_data_class(tuple(dict.fromkeys(BINDING.reads + BINDING.writes)))


def _ends(edges):
    if edges.ndim != 2 or edges.shape[1] != 2 or edges.dtype.kind not in 'iu':
        raise ValueError('expected integer edges of shape (nedge, 2)')
    starts, ends = map(set, edges.T)
    if len(starts) != len(edges) or len(ends) != len(edges):
        raise ValueError('expected at most one incoming and one outgoing edge per node')
    return tuple(sorted(map(int, starts ^ ends)))


def _owners(cx, ends, nbody):
    fields = cx.fields
    owners = fields['body_id']
    bound = cx.binary('ge', owners, 0)
    cx.issue('mul', bound, bound, fields['node_valid'])
    cx.issue('copy_if', fields['fixed'], fields['node_valid'], bound)
    masks = []
    for body in range(nbody):
        lower = cx.binary('ge', owners, body)
        upper = cx.binary('le', owners, body)
        cx.issue('mul', lower, lower, upper)
        cx.issue('mul', lower, lower, bound)
        masks.append(_conv.gather_static(cx, lower, ends))
        _math._release(cx, lower, upper)
    cx.release(bound)
    return masks


def _gather_body(cx, source, masks):
    result = cx.temp(masks[0].shape[0], source.shape[1])
    cx.issue('fill', result, result, 0.)
    ones = cx.binary('fill', result, 1.)
    expanded = cx.temp(*result.shape)
    for body, mask in enumerate(masks):
        cx.issue('mul_rows', expanded, ones, source.rows(body, 1))
        for axis in range(source.shape[1]):
            cx.issue('copy_if', result.cols(axis), expanded.cols(axis), mask)
    _math._release(cx, ones, expanded)
    return result


def _bind(cx, ends, masks, local):
    fields = cx.fields
    quat = _gather_body(cx, fields['xquat'], masks)
    arm = _math.emit_rotate(cx, local, quat)
    spin = _gather_body(cx, fields['omega'], masks)
    tangential = _math.emit_cross(cx, spin, arm)
    _math._release(cx, quat, spin)
    for name, source, offset in (('position', 'xpos', arm), ('velocity', 'body_velocity', tangential)):
        candidate = _gather_body(cx, fields[source], masks)
        cx.issue('add', candidate, candidate, offset)
        points = _conv.gather_static(cx, fields[name], ends)
        for mask in masks:
            for axis in range(3):
                cx.issue('copy_if', points.cols(axis), candidate.cols(axis), mask)
        _conv.scatter_static(cx, fields[name], ends, points)
        _math._release(cx, candidate, points)
    cx.release(tangential)
    return arm


def _reduce(cx, loads, masks, target):
    for body, mask in enumerate(masks):
        selected = cx.binary('fill', loads, 0.)
        for axis in range(3):
            cx.issue('copy_if', selected.cols(axis), loads.cols(axis), mask)
        total = target.rows(body, 1)
        for index in range(loads.shape[0]):
            cx.issue('add', total, total, selected.rows(index, 1))
        cx.release(selected)


def emit(cx, edges, ends, nnode, nbody):
    fields = cx.fields
    if ends:
        masks = _owners(cx, ends, nbody)
        local = _conv.gather_static(cx, fields['anchor'], ends)
        arm = _bind(cx, ends, masks, local)
    cable_full_step.emit(cx, edges, nnode)
    fields['body_force'] = cx.binary('fill', fields['force'], 0.)
    fields['body_torque'] = cx.binary('fill', fields['torque'], 0.)
    if ends:
        loads = _conv.gather_static(cx, fields['node_force'], ends)
        moments = _math.emit_cross(cx, arm, loads)
        _reduce(cx, loads, masks, fields['body_force'])
        _reduce(cx, moments, masks, fields['body_torque'])
        _math._release(cx, arm, loads, moments)

    motion = {name: fields[name] for name in _BODY}
    for name in ('force', 'torque'):
        motion[name] = cx.binary('add', fields[name], fields['body_' + name])
    motion.update(velocity=fields['body_velocity'], fixed=fields['body_fixed'], dt=fields['dt'].rows(0, 1),
                  kinematic=cx.binary('fill', fields['mass'], 0.), inv_mass=cx.temp(nbody, 1),
                  inv_inertia=cx.temp(nbody, 9))
    cx.fields = motion
    maximal_free_motion.emit(cx, nbody, ())
    cx.fields = fields
    for name, key in zip(_MOTION, maximal_free_motion.BINDING.writes, strict=True):
        fields[name] = motion[key]
    if ends:
        final_arm = _bind(cx, ends, masks, local)
        _math._release(cx, final_arm, local, *masks)


def build(edges, nnode, nbody, G=1):
    ends = _ends(edges)
    if min(nnode, nbody) < 1 or any(not 0 <= index < nnode for index in edges.flat):
        raise ValueError('expected positive counts and in-range cable indices')
    pairs = tuple((int(start), int(end)) for start, end in edges)
    reads = BINDING.reads if pairs else cable_full_step._NODES + ('body_id', 'anchor') + _BODY
    writes = BINDING.writes if pairs else BINDING.writes[1:]
    cx = _conv.Context(G)
    types = []
    for name in reads:
        rows = nbody if name in _BODY else nnode
        if name in cable_full_step._EDGES:
            rows = len(pairs)
        if name == 'gravity':
            rows = 1
        width = 3 if name in ('position', 'velocity', 'rest_position', 'external_force', 'anchor', 'xpos',
                              'body_velocity', 'omega', 'force', 'torque', 'gravity') else 1
        width = {'xquat': 4, 'body_inertia': 9}.get(name, width)
        integer = name in ('node_valid', 'fixed', 'hinge_enabled', 'edge_enabled', 'body_id', 'body_fixed')
        types.append(np.int32 if integer else np.float32)
        cx.fields[name] = cx.temp(rows, width, nl.int32 if integer else nl.float32)
    emit(cx, pairs, ends, nnode, nbody)
    shapes, dtypes, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    outputs = tuple(cx.fields[name].slot for name in writes)
    cx.instructions['DMA'] += len(reads) + len(writes)

    def launch(args):
        slots = [nl.ndarray(shape, dtypes[index], buffer=nl.sbuf) for index, shape in enumerate(shapes)]
        for index, source in enumerate(args):
            nisa.dma_copy(dst=slots[index], src=source)
        _conv.execute_ops(slots, ops)
        results = []
        for index in outputs:
            result = nl.ndarray(shapes[index], nl.float32, buffer=nl.shared_hbm)
            nisa.dma_copy(dst=result, src=slots[index])
            results.append(result)
        return tuple(results)

    @nki.jit
    def coupled(position, velocity, inv_mass, external_force, dt, node_valid, fixed, rest_length, stiffness,
                damping, edge_enabled, rest_position, bending_stiffness, hinge_enabled, body_id, anchor,
                xpos, xquat, body_velocity, omega, mass, body_inertia, force, torque, gravity, body_fixed):
        return launch((position, velocity, inv_mass, external_force, dt, node_valid, fixed, rest_length, stiffness,
                       damping, edge_enabled, rest_position, bending_stiffness, hinge_enabled, body_id, anchor,
                       xpos, xquat, body_velocity, omega, mass, body_inertia, force, torque, gravity, body_fixed))

    @nki.jit
    def isolated(position, velocity, inv_mass, external_force, dt, node_valid, fixed, body_id, anchor,
                 xpos, xquat, body_velocity, omega, mass, body_inertia, force, torque, gravity, body_fixed):
        return launch((position, velocity, inv_mass, external_force, dt, node_valid, fixed, body_id, anchor,
                       xpos, xquat, body_velocity, omega, mass, body_inertia, force, torque, gravity, body_fixed))

    return _conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions, cx.slot_bytes,
                        coupled if pairs else isolated, shapes[:len(reads)], tuple(types), reads, writes)


def pack(position, velocity, inv_mass, edges, rest_length, stiffness, damping, rest_position,
         bending_stiffness, external_force, body_id, anchor, xpos, xquat, body_velocity, omega,
         mass, inertia, force, torque, gravity, dt, edge_valid=True, node_valid=True, fixed=False,
         hinge_valid=True, body_fixed=False):
    ends = _ends(edges)
    count, bodies, width = xpos.shape
    batch = (count, bodies)
    if count != position.shape[0] or width != 3 or xquat.shape != batch + (4,) or any(
            field.shape != xpos.shape for field in (body_velocity, omega, force, torque)):
        raise ValueError('expected matching environments and body vectors with wxyz quaternions')
    if any(field.dtype != np.float32 for field in (xpos, xquat, body_velocity, omega, mass, inertia, force, torque)):
        raise ValueError('expected float32 body arrays')
    mass = np.broadcast_to(mass, batch)
    inertia = np.broadcast_to(inertia, batch + (3, 3))
    support = np.broadcast_to(body_fixed, batch)
    if support.dtype != np.bool_:
        raise ValueError('expected boolean body masks')
    step = np.broadcast_to(np.asarray(dt, np.float32), (count,))
    if any(not value > 0 for value in step) or any(not value >= 0 for value in mass.flat):
        raise ValueError('expected nonnegative mass and positive dt')
    cable = cable_full_step.pack(position, velocity, inv_mass, edges, rest_length, stiffness, damping,
                                 rest_position, bending_stiffness, external_force, step[:, None],
                                 edge_valid, node_valid, fixed, hinge_valid)
    owner = np.broadcast_to(body_id, position.shape[:2])
    if owner.dtype.kind not in 'iu' or any(not -1 <= value < bodies for value in owner.flat):
        raise ValueError('expected body indices or -1')
    if any(node not in ends and cable.node_valid[env, node] and value >= 0
           for env, row in enumerate(owner) for node, value in enumerate(row)):
        raise ValueError('only chain ends can be bound')
    local = np.broadcast_to(np.asarray(anchor, np.float32), position.shape)
    gravity = np.broadcast_to(np.asarray(gravity, np.float32), (count, 3))
    return _Data(count, position.dtype, **{name: getattr(cable, name) for name in _CABLE.reads + _CABLE.writes},
                 body_id=owner, anchor=local, xpos=xpos, xquat=xquat, body_velocity=body_velocity, omega=omega,
                 mass=mass, body_inertia=inertia, force=force, torque=torque, gravity=gravity, body_fixed=support,
                 body_force=np.empty_like(xpos), body_torque=np.empty_like(xpos), inertia=np.empty_like(inertia),
                 inv_inertia=np.empty_like(inertia), body_inv_mass=np.empty_like(mass))


def unpack(data):
    cable = cable_full_step.CableFullStep(*(getattr(data, name) for name in _CABLE.writes))
    motion = FreeMotionResult(*(getattr(data, name) for name in _MOTION))
    return CableRigidStep(cable, data.body_force, data.body_torque, motion)


def run(*args, **kwargs) -> CableRigidStep:
    data = pack(*args, **kwargs)
    edges = args[3] if len(args) > 3 else kwargs['edges']
    return unpack(build(edges, data.position.shape[1], data.xpos.shape[1]).simulate(data))
