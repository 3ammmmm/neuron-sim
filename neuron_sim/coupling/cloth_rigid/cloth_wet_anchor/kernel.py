"""Wet membrane and moving anchors in one resident NKI program."""

from collections import namedtuple
from types import SimpleNamespace

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.cloth.core.cloth_node_step import kernel as cloth_node_step
from neuron_sim.cloth.loads.cloth_attachment import kernel as cloth_attachment
from neuron_sim.cloth.thermal.cloth_hygrostrain import kernel as cloth_hygrostrain
from neuron_sim.cloth.thermal.cloth_thermal_relaxation.kernel import _repeat
from neuron_sim.constraint.maximal.maximal_free_motion import kernel as maximal_free_motion
from neuron_sim.coupling.cloth_rigid.cloth_rigid_coupling import kernel as cloth_rigid_coupling
from neuron_sim.coupling.cloth_rigid.cloth_wet_anchor.static import BINDING
from neuron_sim.primitives.vector_math import kernel as _math
from neuron_sim.runtime import conv as _conv

ClothWetAnchor = namedtuple('ClothWetAnchor', 'wet predicted target_position target_velocity attachment cloth rigid')
_MASKS = ('enabled', 'active', 'fixed', 'body_fixed')
_INTEGER = ('faces', 'bindings', *_MASKS)


def _routes(cx, indices, count, active=None):
    """One predicate per destination, shared by gather and its transpose."""
    masks = []
    for index in range(count):
        match = cx.binary('ge', indices, index)
        upper = cx.binary('le', indices, index)
        cx.issue('mul', match, match, upper)
        cx.release(upper)
        if active is not None:
            cx.issue('mul', match, match, active)
        masks.append(match)
    return masks


def _gather(cx, routes, source):
    rows, width = routes[0].shape[0], source.shape[1]
    result = cx.temp(rows, width)
    cx.issue('fill', result, result, 0.)
    for index, mask in enumerate(routes):
        predicate = _repeat(cx, mask, width)
        for row in range(rows):
            cx.issue('copy_if', result.rows(row, 1), source.rows(index, 1), predicate.rows(row, 1))
        cx.release(predicate)
    return result


def _scatter(cx, routes, values):
    result = cx.temp(len(routes), 3)
    cx.issue('fill', result, result, 0.)
    for index, mask in enumerate(routes):
        target = result.rows(index, 1)
        terms = _math._scale(cx, mask, values)
        for row in range(values.shape[0]):
            cx.issue('add', target, target, terms.rows(row, 1))
        cx.release(terms)
    return result


def _corners(cx, topology, count, active=None):
    rows = topology.shape[0]
    indices = cx.temp(3 * rows, 1)
    flags = cx.temp(3 * rows, 1) if active is not None else None
    for row in range(rows):
        for corner in range(3):
            offset = 3 * row + corner
            cx.issue('copy', indices.rows(offset, 1), topology.rows(row, 1).cols(corner))
            if flags is not None:
                cx.issue('copy', flags.rows(offset, 1), active.rows(row, 1))
    routes = _routes(cx, indices, count, flags)
    cx.release(indices)
    if flags is not None:
        cx.release(flags)
    return routes


def _membrane(cx, per_corner):
    fields = cx.fields
    faces = fields['faces'].shape[0]
    routes = _corners(cx, fields['faces'], fields['position'].shape[0])
    position = _gather(cx, routes, fields['position'])
    dry = fields['reference']
    if not per_corner:
        uv = _gather(cx, routes, dry)
        dry = cx.temp(faces, 6)
        for row in range(faces):
            for corner in range(3):
                cx.issue('copy', dry.rows(row, 1).cols(2 * corner, 2), uv.rows(3 * row + corner, 1))
        cx.release(uv)
    corners = np.arange(3 * faces).reshape(faces, 3)
    support = cx.temp(3 * faces, 1)
    cx.issue('fill', support, support, 0.)
    wet = cloth_hygrostrain.emit(cx, corners, dry, position, *(fields[key] for key in BINDING.reads[2:8]),
                                support, fields['enabled'])
    _math._release(cx, position, support, wet[7])
    if not per_corner:
        cx.release(dry)
    internal = _scatter(cx, routes, wet[6])
    _math._release(cx, wet[6], *routes)
    reaction = cloth_hygrostrain._masked(cx, fields['fixed'], internal)
    cx.issue('neg', reaction, reaction)
    return *wet[:6], internal, reaction, wet[8]


def _advance(cx, baseline, load):
    fields = cx.fields
    nodes = fields['mass'].shape[0]
    step = cx.binary('fill', fields['mass'], 1.)
    cx.issue('mul_rows', step, step, fields['dt'])
    cx.fields = dict(fields, target_position=fields['position'], target_velocity=cx.binary('fill', load, 0.),
                     dt=step, damping=cx.binary('fill', step, 0.), external_force=cx.binary('add', baseline, load))
    result = cloth_node_step.emit(cx, (nodes, np.empty((0, 3), int), np.empty((0, 4), int)))
    for name in ('target_velocity', 'dt', 'damping', 'external_force'):
        cx.release(cx.fields[name])
    cx.fields = fields
    return result


def _attachments(cx, predicted):
    fields = cx.fields
    bindings, active = fields['bindings'], fields['active']
    rows = bindings.shape[0]
    nodes = _corners(cx, bindings, fields['mass'].shape[0], active)
    bodies = _routes(cx, bindings.cols(3), fields['body_mass'].shape[0], active)
    position, velocity = (_gather(cx, nodes, source) for source in (predicted[3], predicted[2]))
    state = {key: _gather(cx, bodies, fields[key]) for key in ('xpos', 'xquat', 'body_velocity', 'omega')}
    local = tuple((3 * row, 3 * row + 1, 3 * row + 2, row) for row in range(rows))
    target, speed, arm = cloth_rigid_coupling._targets(cx, local, dict(fields, **state))
    loads = cloth_attachment.emit(cx, local, position, velocity, fields['weights'], state['xpos'],
                                  state['body_velocity'], fields['stiffness'], fields['damping'], arm,
                                  state['omega'], active)
    _math._release(cx, position, velocity, arm, *state.values())
    force = _scatter(cx, nodes, loads.node_force)
    reaction = _scatter(cx, bodies, loads.anchor_force)
    torque = _scatter(cx, bodies, loads.anchor_torque)
    _math._release(cx, *nodes, *bodies, *loads[3:])
    return target, speed, *loads[:3], force, reaction, torque


def emit(cx, per_corner=False):
    """Consume the input snapshot; rigid state is committed in place last."""
    fields = cx.fields
    wet = _membrane(cx, per_corner)
    predicted = _advance(cx, wet[6], fields['external_force'])
    attachment = _attachments(cx, predicted)
    cloth = _advance(cx, predicted[0], attachment[5])
    bodies = fields['body_mass'].shape[0]
    gravity = cx.temp(1, 3)
    cx.issue('fill', gravity, gravity, 0.)
    cx.fields = dict(xpos=fields['xpos'], xquat=fields['xquat'], velocity=fields['body_velocity'],
                     omega=fields['omega'], mass=fields['body_mass'], body_inertia=fields['inertia'],
                     dt=fields['dt'], gravity=gravity, fixed=fields['body_fixed'],
                     kinematic=cx.binary('fill', fields['body_mass'], 0.),
                     force=cx.binary('add', attachment[6], fields['body_force']),
                     torque=cx.binary('add', attachment[7], fields['body_torque']),
                     inv_inertia=cx.temp(bodies, 9), inv_mass=cx.temp(bodies, 1))
    maximal_free_motion.emit(cx, bodies, ())
    rigid = tuple(cx.fields[key] for key in maximal_free_motion.BINDING.writes)
    for name in ('gravity', 'kinematic', 'force', 'torque'):
        cx.release(cx.fields[name])
    cx.fields = fields
    return *wet, *predicted, *attachment, *cloth, *rigid


def build(m, G=1):
    """Specialize only (nodes, faces, anchors, bodies, per-corner UV)."""
    nodes, faces, anchors, bodies, per_corner = m
    sizes = ((faces, 6) if per_corner else (nodes, 2), (faces, 3), *((faces, 1),) * 6,
             (nodes, 3), (nodes, 3), (nodes, 1), (bodies, 3), (bodies, 4), (bodies, 3), (bodies, 3),
             (bodies, 1), (bodies, 9), (anchors, 4), (anchors, 3), (anchors, 3), (anchors, 1), (anchors, 1),
             (1, 1), (faces, 1), (anchors, 1), (nodes, 1), (bodies, 1), (nodes, 3), (bodies, 3), (bodies, 3))
    cx = _conv.Context(G)
    for key, size in zip(BINDING.reads, sizes, strict=True):
        cx.fields[key] = cx.temp(*size, nl.int32 if key in _INTEGER else nl.float32)
    for key in _INTEGER:
        cx.fields[key] = cx.binary('copy', cx.fields[key])
    outputs = tuple(tile.slot for tile in emit(cx, per_corner))
    shapes, dtypes, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    cx.instructions['DMA'] = len(sizes) + len(outputs)

    @nki.jit
    def kernel(reference, faces, moisture, alpha_warp, alpha_weft, warp, weft, shear, position, velocity, mass,
               xpos, xquat, body_velocity, omega, body_mass, inertia, bindings, weights, local_offset, stiffness,
               damping, dt, enabled, active, fixed, body_fixed, external_force, body_force, body_torque):
        args = (reference, faces, moisture, alpha_warp, alpha_weft, warp, weft, shear, position, velocity, mass,
                xpos, xquat, body_velocity, omega, body_mass, inertia, bindings, weights, local_offset, stiffness,
                damping, dt, enabled, active, fixed, body_fixed, external_force, body_force, body_torque)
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

    types = tuple(np.int32 if key in _INTEGER else np.float32 for key in BINDING.reads)
    return _conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions, cx.slot_bytes,
                        kernel, shapes[:len(sizes)], types)


def cloth_wet_anchor(
    reference, faces, moisture, alpha_warp, alpha_weft, warp, weft, shear,
    position, velocity, mass, xpos, xquat, body_velocity, omega, body_mass, inertia,
    bindings, weights, local_offset, stiffness, damping, dt, enabled=True, active=True,
    fixed=False, body_fixed=False, external_force=0., body_force=0., body_torque=0.,
    *, G=1, program=None, launch=None,
):
    """Broadcast the input ports and launch once per physical batch."""
    values = locals().copy()
    nenv, nodes, width = position.shape
    bodies = xpos.shape[1]
    faces, bindings = np.asarray(faces), np.asarray(bindings)
    for indices, columns in ((faces, 3), (bindings, 4)):
        if indices.ndim != 2 or indices.shape[1] != columns or indices.dtype.kind not in 'iu':
            raise ValueError('expected integer topology')
    count, rows = len(faces), len(bindings)
    if width != 3 or moisture.shape != (nenv, count) or reference.shape not in ((nodes, 2), (count, 3, 2)):
        raise ValueError('inconsistent cloth inputs')
    for field in (reference, moisture, position, velocity, xpos, xquat, body_velocity, omega, body_mass, inertia):
        if field.dtype != np.float32:
            raise TypeError('expected float32 states')
    for name in _MASKS:
        if np.asarray(values[name]).dtype != np.bool_:
            raise TypeError('expected boolean masks')
    if (faces < 0).any() or (faces >= nodes).any():
        raise IndexError('invalid face')
    used = bindings[np.broadcast_to(active, (nenv, rows)).any(axis=0)]
    if (used < 0).any() or (used[:, :3] >= nodes).any() or (used[:, 3] >= bodies).any():
        raise IndexError('active binding index out of range')
    if not rows:
        values.update(bindings=0, weights=0., local_offset=0., stiffness=0., damping=0., active=False)
    if not count:
        values.update(dict.fromkeys(BINDING.reads[1:8], 0))
        values.update(reference=0., enabled=False)
    per_corner = reference.ndim == 3
    model = nodes, max(count, 1), max(rows, 1), bodies, per_corner
    if program is None:
        program = build(model, G)
    data = SimpleNamespace(nenv=nenv)
    for key, shape in zip(BINDING.reads, program.shapes, strict=True):
        size, columns = shape[-2:]
        tail = (size,) if columns == 1 else (size, columns)
        if key == 'dt':
            tail = ()
        elif key == 'inertia':
            tail = (bodies, 3, 3)
        elif key == 'reference' and per_corner:
            tail = (size, 3, 2)
        setattr(data, key, np.broadcast_to(values[key], (nenv, *tail)))
    tails = ([(count, 2)] + [(count, 2, 2)] * 3 + [(count,), (count, 3, 3)] + [(nodes, 3)] * 2 + [(count,)]
             + [(nodes, 3)] * 4 + [(rows, 3)] * 5 + [(nodes, 3)] + [(bodies, 3)] * 2 + [(nodes, 3)] * 4
             + [(bodies, 3, 3)] * 2 + [(bodies,)] + [(bodies, 3)] * 3 + [(bodies, 4)])
    result = [np.empty((nenv, *tail), bool if key == 'valid' else np.float32)
              for key, tail in zip(BINDING.writes, tails, strict=True)]
    batch = 128 * program.G
    for index, args in enumerate(program.batches(data)):
        outputs = program.simulate_batch(*args) if launch is None else launch(program, *args)
        for dest, output in zip(result, outputs, strict=True):
            chunk = dest[index * batch:(index + 1) * batch]
            if chunk.size:
                chunk[:] = output.reshape(batch, *dest.shape[1:])[:len(chunk)]
    return ClothWetAnchor(cloth_hygrostrain.ClothHygrostrain(*result[:9]), cloth_node_step.ClothNodeStep(*result[9:13]),
                          *result[13:15], cloth_attachment.ClothAttachment(*result[15:21]),
                          cloth_node_step.ClothNodeStep(*result[21:25]),
                          cloth_rigid_coupling.FreeMotionResult(*result[25:]))


def run(*inputs, **kwargs):
    result = cloth_wet_anchor(*inputs, **kwargs)
    return (*result.wet, *result.predicted, result.target_position, result.target_velocity,
            *result.attachment, *result.cloth, *result.rigid)
