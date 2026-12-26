"""One resident cloth/rigid step, specialized on face and body indices."""

from collections import namedtuple
from types import SimpleNamespace

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.cloth.core.cloth_node_step import kernel as cloth_node_step
from neuron_sim.cloth.loads.cloth_attachment import kernel as cloth_attachment
from neuron_sim.constraint.maximal.maximal_free_motion import kernel as maximal_free_motion
from neuron_sim.primitives.vector_math import kernel as _math
from neuron_sim.runtime import conv as _conv
from neuron_sim.types import Binding

BINDING = Binding('cloth_rigid_coupling', (
    'position', 'velocity', 'mass', 'xpos', 'xquat', 'body_velocity', 'omega', 'body_mass', 'body_inertia',
    'weights', 'local_offset', 'stiffness', 'damping', 'dt', 'external_force', 'body_force', 'body_torque',
    'active', 'fixed', 'body_fixed',
), ('target_position', 'target_velocity', *cloth_attachment.BINDING.writes, *cloth_node_step.BINDING.writes,
    'inertia', 'inv_inertia', 'inv_mass', 'body_velocity', 'omega', 'xpos', 'xquat'))
FreeMotionResult = namedtuple('FreeMotionResult', maximal_free_motion.BINDING.writes)
ClothRigidCoupling = namedtuple('ClothRigidCoupling', 'target_position target_velocity attachment cloth rigid')


def _targets(cx, bindings, fields):
    bodies = tuple(row[3] for row in bindings)
    rotation = _math.emit_quat_to_mat(cx, fields['xquat'])
    frames = _conv.gather_static(cx, rotation, bodies)
    cx.release(rotation)
    arm = _math.emit_mat_vec(cx, frames, fields['local_offset'])
    cx.release(frames)
    angular = _conv.gather_static(cx, fields['omega'], bodies)
    spin = _math.emit_cross(cx, angular, arm)
    cx.release(angular)

    def shifted(name, delta):
        values = _conv.gather_static(cx, fields[name], bodies)
        cx.issue('add', values, values, delta)
        result = cx.binary('fill', values, 0.)
        for axis in range(3):
            cx.issue('copy_if', result.cols(axis), values.cols(axis), fields['active'])
        cx.release(values)
        return result

    target = shifted('xpos', arm)
    speed = shifted('body_velocity', spin)
    cx.release(spin)
    return target, speed, arm


def emit(cx, bindings):
    """Read the snapshot before updating rigid state tiles in place."""
    fields = cx.fields
    target, speed, arm = _targets(cx, bindings, fields)
    loads = cloth_attachment.emit(
        cx, bindings, fields['position'], fields['velocity'], fields['weights'], fields['xpos'],
        fields['body_velocity'], fields['stiffness'], fields['damping'], arm, fields['omega'], fields['active'],
    )
    cx.release(arm)
    nodes = fields['mass'].shape[0]
    step = cx.binary('fill', fields['mass'], 1.)
    cx.issue('mul_rows', step, step, fields['dt'])
    cx.fields = dict(position=fields['position'], velocity=fields['velocity'], mass=fields['mass'],
                     fixed=cx.binary('copy', fields['fixed']), target_position=fields['position'], dt=step,
                     damping=cx.binary('fill', step, 0.), target_velocity=cx.binary('fill', fields['velocity'], 0.),
                     external_force=cx.binary('add', loads.node_force, fields['external_force']))
    cloth = cloth_node_step.emit(cx, (nodes, np.empty((0, 3), int), np.empty((0, 4), int)))
    for name in ('fixed', 'dt', 'damping', 'target_velocity', 'external_force'):
        cx.release(cx.fields[name])

    bodies = fields['body_mass'].shape[0]
    gravity = cx.temp(1, 3)
    cx.issue('fill', gravity, gravity, 0.)
    cx.fields = dict(xpos=fields['xpos'], xquat=fields['xquat'], velocity=fields['body_velocity'],
                     omega=fields['omega'], mass=fields['body_mass'], body_inertia=fields['body_inertia'],
                     dt=fields['dt'], gravity=gravity, fixed=fields['body_fixed'],
                     kinematic=cx.binary('fill', fields['body_mass'], 0.),
                     force=cx.binary('add', loads.anchor_force, fields['body_force']),
                     torque=cx.binary('add', loads.anchor_torque, fields['body_torque']),
                     inv_inertia=cx.temp(bodies, 9), inv_mass=cx.temp(bodies, 1))
    maximal_free_motion.emit(cx, bodies, ())
    rigid = tuple(cx.fields[name] for name in maximal_free_motion.BINDING.writes)
    for name in ('gravity', 'kinematic', 'force', 'torque'):
        cx.release(cx.fields[name])
    cx.fields = fields
    return target, speed, *loads, *cloth, *rigid


def build(m, G=1):
    """Specialize on (node count, body count, nonempty binding topology)."""
    nodes, bodies, bindings = m
    rows = len(bindings)
    cx = _conv.Context(G)
    sizes = ((nodes, 3), (nodes, 3), (nodes, 1), (bodies, 3), (bodies, 4), (bodies, 3), (bodies, 3),
             (bodies, 1), (bodies, 9), (rows, 3), (rows, 3), (rows, 1), (rows, 1), (1, 1),
             (nodes, 3), (bodies, 3), (bodies, 3), (rows, 1), (nodes, 1), (bodies, 1))
    for name, size in zip(BINDING.reads, sizes, strict=True):
        cx.fields[name] = cx.temp(*size, nl.int32 if name in ('active', 'fixed', 'body_fixed') else nl.float32)
    outputs = tuple(tile.slot for tile in emit(cx, bindings))
    shapes, dtypes, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    cx.instructions['DMA'] = len(sizes) + len(outputs)

    @nki.jit
    def kernel(position, velocity, mass, xpos, xquat, body_velocity, omega, body_mass, body_inertia,
               weights, local_offset, stiffness, damping, dt, external_force, body_force, body_torque,
               active, fixed, body_fixed):
        args = (position, velocity, mass, xpos, xquat, body_velocity, omega, body_mass, body_inertia,
                weights, local_offset, stiffness, damping, dt, external_force, body_force, body_torque,
                active, fixed, body_fixed)
        slots = [nl.ndarray(shapes[index], dtype=dtypes[index], buffer=nl.sbuf) for index in range(len(shapes))]
        for index in range(len(args)):
            nisa.dma_copy(dst=slots[index], src=args[index])
        _conv.execute_ops(slots, ops)
        result = []
        for index in outputs:
            out = nl.ndarray(shapes[index], dtype=nl.float32, buffer=nl.shared_hbm)
            nisa.dma_copy(dst=out, src=slots[index])
            result.append(out)
        return tuple(result)

    return _conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions, cx.slot_bytes,
                        kernel, shapes[:len(sizes)], (np.float32,) * 17 + (np.int32,) * 3)


def cloth_rigid_coupling(
    position, velocity, mass, xpos, xquat, body_velocity, omega, body_mass, inertia,
    bindings, weights, local_offset, stiffness, damping, dt, *, active=True,
    fixed=False, body_fixed=False, external_force=0., body_force=0., body_torque=0., G=1, launch=None,
):
    """Pack the inputs and dispatch one fused program per physical batch."""
    nenv, nodes, width = position.shape
    bodies = xpos.shape[1]
    if width != 3 or velocity.shape != position.shape or xpos.shape != (nenv, bodies, 3) or (
        xquat.shape != (nenv, bodies, 4) or body_velocity.shape != xpos.shape or omega.shape != xpos.shape
    ):
        raise ValueError('expected matching node and rigid states')
    if any(value.dtype != np.float32 for value in (position, velocity, xpos, xquat, body_velocity, omega)):
        raise TypeError('expected float32 states')
    bindings = np.asarray(bindings)
    if bindings.ndim != 2 or bindings.shape[1] != 4 or bindings.dtype.kind not in 'iu':
        raise ValueError('expected integer (binding, 4) indices')
    rows = len(bindings)
    active = np.broadcast_to(active, (nenv, rows))
    fixed = np.broadcast_to(fixed, (nenv, nodes))
    body_fixed = np.broadcast_to(body_fixed, (nenv, bodies))
    if any(mask.dtype != np.bool_ for mask in (active, fixed, body_fixed)):
        raise TypeError('expected boolean masks')
    topology = bindings.tolist()
    for index, row in enumerate(topology):
        if not all(0 <= node < nodes for node in row[:3]) or not 0 <= row[3] < bodies:
            if active[:, index].any():
                raise IndexError('active binding index out of range')
            topology[index] = [0] * 4
        elif len(set(row[:3])) != 3 and active[:, index].any():
            raise ValueError('expected three distinct face vertices')
    if not rows:
        topology = [[0] * 4]
        active = np.zeros((nenv, 1), bool)
        weights = local_offset = stiffness = damping = 0.

    def expand(value, *shape):
        return np.broadcast_to(np.asarray(value, np.float32), (nenv, *shape))

    count = len(topology)
    data = SimpleNamespace(
        nenv=nenv, position=position, velocity=velocity, mass=expand(mass, nodes), xpos=xpos, xquat=xquat,
        body_velocity=body_velocity, omega=omega, body_mass=expand(body_mass, bodies),
        body_inertia=expand(inertia, bodies, 3, 3), weights=expand(weights, count, 3),
        local_offset=expand(local_offset, count, 3), stiffness=expand(stiffness, count), damping=expand(damping, count),
        dt=expand(dt), external_force=expand(external_force, nodes, 3), body_force=expand(body_force, bodies, 3),
        body_torque=expand(body_torque, bodies, 3), active=active, fixed=fixed, body_fixed=body_fixed,
    )
    program = build((nodes, bodies, topology), G)
    tails = ([(rows, 3)] * 5 + [(nodes, 3)] + [(bodies, 3)] * 2 + [(nodes, 3)] * 4
             + [(bodies, 3, 3)] * 2 + [(bodies,)] + [(bodies, 3)] * 3 + [(bodies, 4)])
    result = [np.empty((nenv, *tail), np.float32) for tail in tails]
    for batch, args in enumerate(program.batches(data)):
        outputs = program.simulate_batch(*args) if launch is None else launch(program, *args)
        start = batch * 128 * G
        for dest, output in zip(result, outputs, strict=True):
            chunk = dest[start:start + 128 * G]
            if chunk.size:
                chunk[:] = output.reshape(128 * G, *dest.shape[1:])[:len(chunk)]
    return ClothRigidCoupling(*result[:2], cloth_attachment.ClothAttachment(*result[2:8]),
                              cloth_node_step.ClothNodeStep(*result[8:12]), FreeMotionResult(*result[12:]))
