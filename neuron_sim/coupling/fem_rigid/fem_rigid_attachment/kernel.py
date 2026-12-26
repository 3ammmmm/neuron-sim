"""Fused material binding, compliant attachment and two-sided state commit."""

from dataclasses import dataclass
from types import SimpleNamespace
from typing import NamedTuple

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.runtime import conv as _conv
from neuron_sim.primitives.vector_math import kernel as _math
from neuron_sim.fem.core.fem_nodal_step import kernel as fem_nodal_step
from neuron_sim.constraint.maximal.maximal_free_motion import kernel as maximal_free_motion
from neuron_sim.fem.core.fem_embedded_surface.kernel import FemEmbeddedSurface, _coordinates, _zeros
from neuron_sim.types import Binding


class FreeMotionResult(NamedTuple):
    inertia: np.ndarray
    inv_inertia: np.ndarray
    inv_mass: np.ndarray
    velocity: np.ndarray
    omega: np.ndarray
    xpos: np.ndarray
    xquat: np.ndarray


class FemRigidAttachment(NamedTuple):
    embedded: FemEmbeddedSurface
    anchor_position: np.ndarray
    anchor_velocity: np.ndarray
    point_force: np.ndarray
    body_force: np.ndarray
    body_torque: np.ndarray
    nodal: fem_nodal_step.FemNodalStep
    rigid: FreeMotionResult
    node_reaction: np.ndarray
    body_reaction: np.ndarray
    torque_reaction: np.ndarray


BINDING = Binding('fem_rigid_attachment', (
    'geometry', 'elements', 'local_anchor', 'stiffness', 'damping', 'active', 'position', 'velocity',
    'element_force', 'valid', 'external_force', 'inv_mass', 'fixed', 'xpos', 'xquat', 'body_velocity',
    'omega', 'mass', 'inertia', 'force', 'torque', 'body_fixed', 'dt',
), (
    *('embedded.' + name for name in FemEmbeddedSurface._fields), *FemRigidAttachment._fields[1:6],
    *('nodal.' + name for name in fem_nodal_step.FemNodalStep._fields),
    *('rigid.' + name for name in FreeMotionResult._fields), *FemRigidAttachment._fields[8:],
))


def _masked(cx, mask, vector):
    result = _zeros(cx, *vector.shape)
    for axis in range(vector.shape[1]):
        cx.issue('copy_if', result.cols(axis), vector.cols(axis), mask)
    return result


def _bind(cx, fields, samples, nodes):
    inside, local = _coordinates(cx, fields.geometry)
    count = fields.active.shape[0]
    owner = cx.temp(count, 1, nl.int32)
    cx.issue('fill', owner, owner, -1)
    bound = _zeros(cx, count, 1)
    chosen = cx.temp(len(samples), 1)
    for row, sample in enumerate(samples):
        taken = bound.rows(sample, 1)
        hit = chosen.rows(row, 1)
        cx.issue('greater', hit, inside.rows(row, 1), taken)
        cx.issue('add', taken, taken, hit)
        cx.issue('copy_if', owner.rows(sample, 1), fields.elements.rows(row, 1), hit)
    factors = _masked(cx, chosen, local)
    _math._release(cx, inside, local)
    weights = _zeros(cx, count, 4)
    _conv.scatter_add_static(cx, weights, samples, factors)
    valid = cx.temp(count, 1, nl.int32)
    cx.issue('copy', valid, bound)
    cx.release(bound)
    states = []
    for state in (fields.position, fields.velocity):
        interpolated = _zeros(cx, len(samples), 3)
        for corner in range(4):
            values = _conv.gather_static(cx, state, nodes[:, corner])
            term = _math._scale(cx, factors.cols(corner), values)
            cx.issue('add', interpolated, interpolated, term)
            _math._release(cx, values, term)
        result = _zeros(cx, count, 3)
        selected = _masked(cx, chosen, interpolated)
        _conv.scatter_add_static(cx, result, samples, selected)
        _math._release(cx, interpolated, selected)
        states.append(result)
    return (owner, valid, weights, *states), chosen, factors


def _links(cx, fields, embedded, bodies):
    quat, center, linear, spin = (_conv.gather_static(cx, state, bodies) for state in
                                  (fields.xquat, fields.xpos, fields.body_velocity, fields.omega))
    arm = _math.emit_rotate(cx, fields.local_anchor, quat)
    angular = _math.emit_cross(cx, spin, arm)
    anchor = cx.binary('add', center, arm)
    speed = cx.binary('add', linear, angular)
    _math._release(cx, quat, center, linear, spin, angular)
    gap = cx.binary('sub', anchor, embedded[3])
    slip = cx.binary('sub', speed, embedded[4])
    spring = _math._scale(cx, fields.stiffness, gap)
    load = _math.emit_scale_add(cx, spring, fields.damping, slip)
    _math._release(cx, spring, gap, slip)
    enabled = _zeros(cx, len(bodies), 1, nl.int32)
    cx.issue('copy_if', enabled, fields.active, embedded[1])
    point = _masked(cx, enabled, load)
    cx.release(load)
    opposite = cx.binary('neg', point)
    moment = _math.emit_cross(cx, arm, opposite)
    force = _zeros(cx, *fields.force.shape)
    torque = _zeros(cx, *fields.torque.shape)
    _conv.scatter_add_static(cx, force, bodies, opposite)
    selected = _masked(cx, enabled, moment)
    _conv.scatter_add_static(cx, torque, bodies, selected)
    _math._release(cx, arm, enabled, opposite, moment, selected)
    return anchor, speed, point, force, torque


def emit(cx, fields, tets, samples, nodes, bodies):
    embedded, chosen, factors = _bind(cx, fields, samples, nodes)
    links = _links(cx, fields, embedded, bodies)
    gathered = _conv.gather_static(cx, links[2], samples)
    loads = _masked(cx, chosen, gathered)
    _math._release(cx, gathered, chosen)
    external = _zeros(cx, *fields.position.shape)
    terms = [_math._scale(cx, factors.cols(corner), loads) for corner in range(4)]
    for row, indices in enumerate(nodes.tolist()):
        for node, term in zip(indices, terms, strict=True):
            target = external.rows(node, 1)
            cx.issue('add', target, target, term.rows(row, 1))
    _math._release(cx, factors, loads, *terms)
    step = cx.binary('fill', fields.inv_mass, 1.)
    cx.issue('mul_rows', step, step, fields.dt)
    applied = cx.binary('add', fields.external_force, external)
    nodal = fem_nodal_step.emit(cx, tets, fields.element_force, fields.valid, applied, fields.inv_mass,
                                fields.fixed, fields.position, fields.velocity, step)
    _math._release(cx, step, applied)
    count = fields.mass.shape[0]
    force = cx.binary('add', fields.force, links[3])
    torque = cx.binary('add', fields.torque, links[4])
    previous = cx.fields
    cx.fields = dict(xpos=fields.xpos, xquat=fields.xquat, velocity=fields.body_velocity, omega=fields.omega,
                     mass=fields.mass, body_inertia=fields.inertia, force=force, torque=torque, dt=fields.dt,
                     gravity=_zeros(cx, 1, 3), fixed=fields.body_fixed, kinematic=_zeros(cx, count, 1, nl.int32),
                     inv_mass=cx.temp(count, 1), inv_inertia=cx.temp(count, 9))
    maximal_free_motion.emit(cx, count, ())
    rigid = tuple(cx.fields[name] for name in FreeMotionResult._fields)
    _math._release(cx, cx.fields['gravity'], cx.fields['kinematic'])
    cx.fields = previous
    supported = cx.binary('le', rigid[2], 0.)
    reactions = []
    for mask, total in ((fields.fixed, nodal[1]), (supported, force), (supported, torque)):
        opposite = cx.binary('neg', total)
        reactions.append(_masked(cx, mask, opposite))
        cx.release(opposite)
    _math._release(cx, force, torque, supported)
    return *embedded, external, *links, *nodal, *rigid, *reactions


@dataclass(kw_only=True)
class AttachmentKernel(_conv.Kernel):
    samples: np.ndarray
    elements: np.ndarray
    nodes: np.ndarray
    links: int
    layout: tuple
    nnode: int
    nbody: int

    def run(self, reference, points, local_anchor, stiffness, damping, position, velocity, element_force, valid,
            external_force, inv_mass, fixed, xpos, xquat, body_velocity, omega, mass, inertia, force, torque,
            body_fixed, dt, active=True, *, launch=None):
        values = locals().copy()
        nenv = len(position)
        if reference.shape != (self.nnode, 3) or points.shape != (self.links, 3) or local_anchor.shape != points.shape:
            raise ValueError('expected matching node and attachment geometry')
        if reference.dtype != np.float32 or points.dtype != np.float32:
            raise TypeError('expected float32 geometry')
        if self.elements.size:
            geometry = np.concatenate((reference[self.nodes].reshape(-1, 12), points[self.samples]), axis=1)
        else:
            geometry = np.zeros((1, 15), np.float32)
        values.update(geometry=geometry, elements=self.elements if self.elements.size else np.zeros(1, np.int32))
        data = SimpleNamespace(nenv=max(1, nenv))
        for name, (rows, width), dtype in zip(self.reads, self.layout, self.dtypes, strict=True):
            tail = {1: (), 9: (3, 3), 12: (4, 3)}.get(width, (width,))
            count = data.nenv if name in ('geometry', 'elements') else nenv
            target = (count,) if name == 'dt' else (count, rows, *tail)
            if name in ('position', 'velocity', 'element_force', 'external_force', 'xpos', 'xquat',
                        'body_velocity', 'omega', 'force', 'torque') and values[name].shape != target:
                raise ValueError(f'expected {name} shape {target}')
            value = np.broadcast_to(values[name], target)
            if name in ('active', 'valid', 'fixed', 'body_fixed') and value.dtype != np.bool_:
                raise TypeError('expected boolean masks')
            if name in ('stiffness', 'damping', 'inv_mass', 'dt'):
                value = value.astype(np.float32, copy=False)
            if dtype == np.float32 and value.dtype != np.float32:
                raise TypeError(f'expected float32 {name}')
            if name in ('stiffness', 'damping') and not (np.isfinite(value) & (value >= 0)).all():
                raise ValueError('expected finite nonnegative stiffness and damping')
            if (name == 'dt' and not (value > 0).all()) or (name == 'mass' and not (value >= 0).all()):
                raise ValueError('expected positive dt and nonnegative mass')
            setattr(data, name, value if value.size else np.zeros((data.nenv, max(1, rows), width), dtype))
        dispatch = self.simulate_batch if launch is None else launch
        batches = [dispatch(*args) for args in self.batches(data)]
        outputs = {}
        for name, parts in zip(self.writes, zip(*batches, strict=True), strict=True):
            value = np.concatenate(parts).reshape(-1, *parts[0].shape[2:])
            if name in ('embedded.owner', 'embedded.valid', 'embedded.weights'):
                value = value[0, :self.links]
                if name != 'embedded.weights':
                    value = value[:, 0].astype(int if name == 'embedded.owner' else bool)
            elif name in ('embedded.position', 'embedded.velocity', 'anchor_position', 'anchor_velocity',
                          'point_force'):
                value = value[:nenv, :self.links]
            elif name.startswith('nodal.') or name in ('embedded.external_force', 'node_reaction'):
                value = value[:nenv, :self.nnode]
            else:
                value = value[:nenv, :self.nbody]
                if name in ('rigid.inertia', 'rigid.inv_inertia'):
                    value = value.reshape(nenv, self.nbody, 3, 3)
                elif name == 'rigid.inv_mass':
                    value = value[..., 0]
            outputs[name] = value
        for prefix, result in (('embedded', FemEmbeddedSurface), ('nodal', fem_nodal_step.FemNodalStep),
                               ('rigid', FreeMotionResult)):
            outputs[prefix] = result(*(outputs.pop(f'{prefix}.{field}') for field in result._fields))
        return FemRigidAttachment(**outputs)


def build(tets, candidates, body_id, nnode, nbody, G=1):
    if tets.ndim != 2 or tets.shape[1] != 4 or tets.dtype.kind not in 'iu':
        raise ValueError('expected integer tets (tet, 4)')
    if (tets < 0).any() or (tets >= nnode).any():
        raise IndexError('node index out of range')
    if body_id.ndim != 1 or body_id.dtype.kind not in 'iu':
        raise ValueError('expected integer body_id (point,)')
    if (body_id < 0).any() or (body_id >= nbody).any():
        raise IndexError('body index out of range')
    if candidates.ndim == 1:
        candidates = candidates[:, None]
    if candidates.ndim != 2 or len(candidates) != len(body_id) or candidates.dtype.kind not in 'iu':
        raise ValueError('expected integer candidates per attachment')
    pairs = [(sample, elem) for sample, row in enumerate(candidates.tolist())
             for elem in sorted(set(row)) if 0 <= elem < len(tets)]
    samples, elements = np.asarray(pairs, np.int32).reshape(-1, 2).T
    nodes = tets[elements]
    links, cells, rows = len(body_id), len(tets), max(1, len(pairs))
    layout = ((rows, 15), (rows, 1), (links, 3), (links, 1), (links, 1), (links, 1), (nnode, 3), (nnode, 3),
              (cells, 12), (cells, 1), (nnode, 3), (nnode, 1), (nnode, 1), (nbody, 3), (nbody, 4), (nbody, 3),
              (nbody, 3), (nbody, 1), (nbody, 9), (nbody, 3), (nbody, 3), (nbody, 1), (1, 1))
    cx = _conv.Context(G)
    fields = SimpleNamespace()
    for name, (size, width) in zip(BINDING.reads, layout, strict=True):
        integer = name in ('elements', 'active', 'valid', 'fixed', 'body_fixed')
        setattr(fields, name, cx.temp(max(1, size), width, nl.int32 if integer else nl.float32))
    outputs = tuple(tile.slot for tile in emit(cx, fields, tets, samples.tolist() or [0],
                                              nodes if pairs else np.zeros((1, 4), int), body_id.tolist() or [0]))
    if cx.slot_bytes > _conv.CAPACITY:
        raise _conv.CapacityError(f'{cx.slot_bytes} bytes/partition exceeds {_conv.CAPACITY}')
    shapes, dtypes, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    cx.instructions['DMA'] = len(layout) + len(outputs)

    @nki.jit
    def kernel(geometry, elements, local_anchor, stiffness, damping, active, position, velocity, element_force,
               valid, external_force, inv_mass, fixed, xpos, xquat, body_velocity, omega, mass, inertia, force,
               torque, body_fixed, dt):
        inputs = (geometry, elements, local_anchor, stiffness, damping, active, position, velocity, element_force,
                  valid, external_force, inv_mass, fixed, xpos, xquat, body_velocity, omega, mass, inertia, force,
                  torque, body_fixed, dt)
        slots = [nl.ndarray(shapes[index], dtype=dtypes[index], buffer=nl.sbuf) for index in range(len(shapes))]
        for index, source in enumerate(inputs):
            nisa.dma_copy(dst=slots[index], src=source)
        _conv.execute_ops(slots, ops)
        results = []
        for index in outputs:
            result = nl.ndarray(shapes[index], dtype=dtypes[index], buffer=nl.shared_hbm)
            nisa.dma_copy(dst=result, src=slots[index])
            results.append(result)
        return tuple(results)

    types = tuple(np.int32 if dtype == nl.int32 else np.float32 for dtype in dtypes[:len(layout)])
    return AttachmentKernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions, cx.slot_bytes,
                            kernel, shapes[:len(layout)], types, samples=samples, elements=elements, nodes=nodes,
                            links=links, layout=layout, nnode=nnode, nbody=nbody)


def fem_rigid_attachment(reference, tets, points, candidates, body_id, local_anchor, stiffness, damping,
                         position, velocity, element_force, valid, external_force, inv_mass, fixed, xpos, xquat,
                         body_velocity, omega, mass, inertia, force, torque, body_fixed, dt, active=True, *, G=1):
    leaf = build(tets, candidates, body_id, len(reference), xpos.shape[1], G)
    return leaf.run(reference, points, local_anchor, stiffness, damping, position, velocity, element_force, valid,
                    external_force, inv_mass, fixed, xpos, xquat, body_velocity, omega, mass, inertia, force,
                    torque, body_fixed, dt, active)
