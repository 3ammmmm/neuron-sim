"""Runtime-masked backward Euler step for a serial torsional drivetrain."""

from typing import NamedTuple

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.runtime import conv as _conv
from neuron_sim.primitives.prim_recip import emit_recip
from neuron_sim.types import Binding, make_data_class


class TorsionChainResult(NamedTuple):
    qvel: np.ndarray
    twist: np.ndarray
    load_angle: np.ndarray
    load_velocity: np.ndarray
    load_torque: np.ndarray
    segment_torque: np.ndarray
    support_torque: np.ndarray
    dissipation: np.ndarray


BINDING = Binding('drive_torsion_chain',
                  ('qvel', 'twist', 'load_angle', 'end_torque', 'timestep', 'inertia', 'stiffness', 'damping',
                   'fixed', 'connected'), TorsionChainResult._fields)
_ChainData = make_data_class((*BINDING.reads, *BINDING.writes[3:]))


def _balance(cx, ends, torque):
    segments = torque.shape[0]
    net = cx.temp(segments + 1, 1)
    cx.issue('fill', net, net, 0.)
    cx.issue('copy', net.rows(0, 1), ends.rows(0, 1))
    cx.issue('copy', net.rows(segments, 1), ends.rows(1, 1))
    left, right = net.rows(0, segments), net.rows(1, segments)
    cx.issue('sub', left, left, torque)
    cx.issue('add', right, right, torque)
    return net


def _solve(cx, diagonal, coupling, rhs):
    """Eliminate into diagonal and rhs, then overwrite rhs with the increments."""
    nodes = diagonal.shape[0]
    inverses = []
    work = cx.temp(1, 1)
    for node in range(nodes):
        pivot = diagonal.rows(node, 1)
        if node:
            edge = coupling.rows(node - 1, 1)
            weight = cx.binary('mul', edge, inverses[-1])
            cx.issue('mul', work, weight, edge)
            cx.issue('sub', pivot, pivot, work)
            cx.issue('mul', work, weight, rhs.rows(node - 1, 1))
            cx.issue('add', rhs.rows(node, 1), rhs.rows(node, 1), work)
            cx.release(weight)
        inverses.append(emit_recip(cx, pivot))
    for node in reversed(range(nodes)):
        value = rhs.rows(node, 1)
        if node < nodes - 1:
            cx.issue('mul', work, coupling.rows(node, 1), rhs.rows(node + 1, 1))
            cx.issue('add', value, value, work)
        cx.issue('mul', value, value, inverses[node])
        cx.release(inverses[node])
    cx.release(work)


def emit(cx):
    """Consume resident inputs without modifying them and bind eight fresh outputs."""
    velocity, twist, load, ends, dt, inertia, stiffness, damping, fixed, connected = (
        cx.fields[name] for name in BINDING.reads)
    segments = twist.shape[0]
    spring = cx.select(connected, stiffness, 0.)
    damper = cx.select(connected, damping, 0.)
    feedback = cx.binary('mul_rows', spring, dt)
    cx.issue('add', feedback, feedback, damper)
    relative = cx.binary('sub', velocity.rows(0, segments), velocity.rows(1, segments))
    predicted = cx.binary('mul', spring, twist)
    cx.issue('mul', relative, relative, feedback)
    cx.issue('add', predicted, predicted, relative)
    rhs = _balance(cx, ends, predicted)
    cx.release(predicted)
    cx.issue('mul_rows', rhs, rhs, dt)
    zero = cx.binary('fill', rhs, 0.)
    cx.issue('copy_if', rhs, zero, fixed)
    coupling = cx.binary('mul_rows', feedback, dt)
    cx.release(feedback)
    diagonal = cx.binary('copy', inertia)
    for start in (0, 1):
        side = diagonal.rows(start, segments)
        cx.issue('add', side, side, coupling)
    for start in (0, 1):
        cx.issue('copy_if', coupling, zero.rows(0, segments), fixed.rows(start, segments))
    cx.release(zero)
    _solve(cx, diagonal, coupling, rhs)
    cx.release(diagonal)
    cx.release(coupling)
    cx.issue('add', rhs, rhs, velocity)
    cx.issue('sub', relative, rhs.rows(0, segments), rhs.rows(1, segments))
    angle = cx.binary('mul_rows', relative, dt)
    cx.issue('add', angle, angle, twist)
    torque = cx.binary('mul', spring, angle)
    cx.release(spring)
    viscous = cx.binary('mul', damper, relative)
    cx.issue('add', torque, torque, viscous)
    cx.release(viscous)
    cx.issue('mul', relative, relative, relative)
    cx.issue('mul_rows', damper, damper, dt)
    cx.issue('mul', damper, damper, relative)
    cx.release(relative)
    net = _balance(cx, ends, torque)
    cx.issue('neg', net, net)
    support = cx.select(fixed, net, 0.)
    cx.release(net)
    speed = cx.binary('copy', rhs.rows(segments, 1))
    position = cx.binary('mul', dt, speed)
    cx.issue('add', position, position, load)
    cx.fields.update(qvel=rhs, twist=angle, load_angle=position, load_velocity=speed,
                     load_torque=cx.binary('copy', torque.rows(segments - 1, 1)),
                     segment_torque=torque, support_torque=support, dissipation=damper)


def build(nodes, G=1):
    if type(nodes) is not int or nodes < 2:
        raise ValueError('expected at least two nodes')
    cx = _conv.Context(G)
    segments = nodes - 1
    sizes = (nodes, segments, 1, 2, 1, nodes, segments, segments, nodes, segments)
    for name, rows in zip(BINDING.reads, sizes, strict=True):
        dtype = nl.int32 if name in ('fixed', 'connected') else nl.float32
        cx.fields[name] = cx.temp(rows, 1, dtype)
    emit(cx)
    shapes, dtypes, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    outputs = tuple(cx.fields[name].slot for name in BINDING.writes)
    cx.instructions['DMA'] += len(sizes) + len(outputs)

    @nki.jit
    def kernel(qvel, twist, load_angle, end_torque, timestep, inertia, stiffness, damping, fixed, connected):
        slots = [nl.ndarray(shape, dtypes[index], buffer=nl.sbuf) for index, shape in enumerate(shapes)]
        inputs = (qvel, twist, load_angle, end_torque, timestep, inertia, stiffness, damping, fixed, connected)
        for index, source in enumerate(inputs):
            nisa.dma_copy(dst=slots[index], src=source)
        _conv.execute_ops(slots, ops)
        results = []
        for index in outputs:
            result = nl.ndarray(shapes[index], dtypes[index], buffer=nl.shared_hbm)
            nisa.dma_copy(dst=result, src=slots[index])
            results.append(result)
        return tuple(results)

    return _conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions, cx.slot_bytes,
                        kernel, shapes[:len(sizes)], (np.float32,) * 8 + (np.int32,) * 2)


def pack(qvel, twist, load_angle, end_torque, timestep, inertia, stiffness, damping, *, fixed=False, connected=True):
    """Validate the standalone chain interface and broadcast shared inputs for DMA."""
    if qvel.ndim != 2 or qvel.shape[1] < 2:
        raise ValueError('expected qvel with at least two nodes')
    nenv, nodes = qvel.shape
    for field, shape in ((qvel, qvel.shape), (twist, (nenv, nodes - 1)), (load_angle, (nenv,)),
                         (end_torque, (nenv, 2)), (inertia, (nodes,)), (stiffness, (nodes - 1,)),
                         (damping, (nodes - 1,))):
        if field.shape != shape or field.dtype != np.float32 or not np.isfinite(field).all():
            raise ValueError(f'expected finite float32 array of shape {shape}')
    dt = np.asarray(timestep, np.float32)
    if dt.ndim or not np.isfinite(dt) or dt < 0:
        raise ValueError('expected finite nonnegative scalar timestep')
    if not ((inertia > 0).all() and (stiffness >= 0).all() and (damping >= 0).all()):
        raise ValueError('invalid inertia, stiffness or damping')
    fixed = np.broadcast_to(fixed, qvel.shape)
    connected = np.broadcast_to(connected, twist.shape)
    if fixed.dtype != np.bool_ or connected.dtype != np.bool_ or not (qvel[fixed] == 0).all():
        raise ValueError('expected boolean masks and stationary fixed nodes')
    return _ChainData(nenv, np.float32, qvel, twist, load_angle, end_torque, np.broadcast_to(dt, (nenv,)),
                      np.broadcast_to(inertia, qvel.shape), np.broadcast_to(stiffness, twist.shape),
                      np.broadcast_to(damping, twist.shape), fixed, connected, np.empty_like(load_angle),
                      np.empty_like(load_angle), np.empty_like(twist), np.empty_like(qvel), np.empty_like(twist))


def step(qvel, twist, load_angle, end_torque, timestep, inertia, stiffness, damping, *, fixed=False, connected=True):
    data = pack(qvel, twist, load_angle, end_torque, timestep, inertia, stiffness, damping,
                fixed=fixed, connected=connected)
    result = build(qvel.shape[1]).simulate(data)
    return TorsionChainResult(*(getattr(result, name) for name in BINDING.writes))
