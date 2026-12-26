"""Polytropic FEM cavities with static shell connectivity and dynamic geometry."""

from dataclasses import dataclass
from math import prod
from types import SimpleNamespace
from typing import NamedTuple

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.runtime import conv as _conv
from neuron_sim.cloth.loads.cloth_pressure import kernel as cloth_pressure
from neuron_sim.primitives.vector_math.kernel import _release
from neuron_sim.primitives.prim_recip import emit_div
from neuron_sim.types import Binding


class FemCavityPressure(NamedTuple):
    volume: np.ndarray
    valid: np.ndarray
    pressure: np.ndarray
    pressure_diff: np.ndarray
    face_force: np.ndarray
    node_force: np.ndarray
    support_load: np.ndarray


BINDING = Binding('fem_cavity_pressure', ('position', 'reference_volume', 'reference_pressure',
                  'external_pressure', 'gamma', 'fixed', 'active'), FemCavityPressure._fields)


def bind(faces, cavity, nnode):
    faces, cavity = np.asarray(faces), np.asarray(cavity)
    if faces.ndim != 2 or faces.shape[1] != 3 or faces.dtype.kind not in 'iu':
        raise ValueError('expected integer faces (face, 3)')
    if cavity.shape != (len(faces),) or cavity.dtype.kind not in 'iu':
        raise ValueError('expected one integer cavity ID per face')
    labels = np.unique(cavity)
    if not np.array_equal(labels, np.arange(len(labels))):
        raise ValueError('expected contiguous cavity IDs starting at zero')
    anchors = []
    for label in labels:
        shell = cloth_pressure.bind(faces[cavity == label], nnode)
        if len(shell.anchors) != 1:
            raise ValueError('expected one connected shell per cavity')
        anchors.append(shell.anchors[0])
    return cloth_pressure.Topology(nnode, tuple(map(tuple, faces.tolist())), tuple(cavity.tolist()), tuple(anchors))


def _require_finite(cx, mask, value):
    exponent = cx.binary('mask_bits', value, 0x7f800000)
    cx.issue('le', exponent, exponent, 2.**127)
    cx.issue('mul', mask, mask, exponent)
    cx.release(exponent)


def _masked_vectors(cx, vectors, mask):
    result = cx.binary('fill', vectors, 0.)
    for axis in range(3):
        cx.issue('copy_if', result.cols(axis), vectors.cols(axis), mask)
    return result


def emit(cx, mesh, position, reference_volume, reference_pressure, external_pressure, gamma, fixed, active):
    """Emit resident outputs; activity gates the gas law but not signed volume."""
    if not mesh.faces:
        bits = cx.temp(*active.shape, nl.int32)
        cx.issue('copy', bits, active)
        return (cx.binary('fill', reference_volume, 0.), bits, cx.binary('fill', reference_pressure, 0.),
                cx.binary('fill', external_pressure, 0.), cx.binary('fill', position.rows(0, 1), 0.),
                cx.binary('fill', position, 0.), cx.binary('fill', position, 0.))
    enabled = cx.temp(len(mesh.faces), 1)
    cx.issue('fill', enabled, enabled, 1.)
    intact, normal, terms = cloth_pressure._geometry(cx, mesh, position, enabled)
    cx.release(enabled)
    complete = cx.binary('fill', reference_volume, 1.)
    for index, group in enumerate(mesh.chamber):
        flag = complete.rows(group, 1)
        cx.issue('mul', flag, flag, intact.rows(index, 1))
    cx.release(intact)
    total = cx.binary('fill', reference_volume, 0.)
    _conv.scatter_add_static(cx, total, mesh.chamber, terms)
    cx.release(terms)
    _require_finite(cx, complete, total)
    cx.issue('scale', total, total, 1 / 6)
    volume = cx.select(complete, total, 0.)
    _release(cx, complete, total)

    zero = cx.binary('fill', volume, 0.)
    valid = cx.binary('greater', volume, zero)
    cx.release(zero)
    activity = cx.binary('copy', active)
    cx.issue('mul', valid, valid, activity)
    cx.release(activity)
    safe = cx.select(valid, volume, reference_volume)
    ratio = emit_div(cx, reference_volume, safe, seed=cloth_pressure._reciprocal, steps=0)
    cx.release(safe)
    gas = cx.temp(*volume.shape)
    cx.ops.append(('power', gas.ref(), ratio.ref(), gamma.ref()))
    cx.instructions['GpSimd'] += 1
    cx.release(ratio)
    cx.issue('mul', gas, gas, reference_pressure)
    delta = cx.binary('sub', gas, external_pressure)
    _require_finite(cx, valid, gas)
    _require_finite(cx, valid, delta)
    pressure = cx.select(valid, gas, 0.)
    difference = cx.select(valid, delta, 0.)
    _release(cx, gas, delta)
    bits = cx.temp(*valid.shape, nl.int32)
    cx.issue('copy', bits, valid)
    face_mask = _conv.gather_static(cx, valid, mesh.chamber)
    face_force = _masked_vectors(cx, normal, face_mask)
    _release(cx, valid, normal, face_mask)
    load = _conv.gather_static(cx, difference, mesh.chamber)
    cx.issue('scale', face_force, face_force, .5)
    for axis in range(3):
        column = face_force.cols(axis)
        cx.issue('mul', column, column, load)
    cx.release(load)
    share = cx.binary('scale', face_force, 1 / 3)
    nodes = cx.binary('fill', position, 0.)
    for index, vertices in enumerate(mesh.faces):
        for vertex in vertices:
            target = nodes.rows(vertex, 1)
            cx.issue('add', target, target, share.rows(index, 1))
    cx.release(share)
    return volume, bits, pressure, difference, face_force, nodes, _masked_vectors(cx, nodes, fixed)


def execute_ops(slots, ops):
    for instruction in ops:
        kind, dest, left, right = instruction
        if kind == 'power':
            nisa.tensor_tensor(dst=_conv._view(slots, dest), data1=_conv._view(slots, left),
                               data2=_conv._view(slots, right), op=nl.power, engine=nisa.engine.gpsimd)
        else:
            _conv.execute_ops(slots, (instruction,))


@dataclass(kw_only=True)
class CavityKernel(_conv.Kernel):
    mesh: cloth_pressure.Topology

    def inputs(self, position, reference_volume, reference_pressure, external_pressure, gamma,
               fixed=False, active=True):
        if position.ndim != 3 or position.shape[1:] != (self.mesh.nvertex, 3):
            raise ValueError('expected position (env, node, 3)')
        if position.dtype != np.float32:
            raise TypeError('expected float32 positions')
        count = len(position)
        shape = (count, len(self.mesh.anchors))
        fixed, active = np.broadcast_to(fixed, position.shape[:2]), np.broadcast_to(active, shape)
        if fixed.dtype != np.bool_ or active.dtype != np.bool_:
            raise TypeError('expected boolean fixed and active masks')
        params = [np.broadcast_to(np.asarray(value, np.float32), shape)
                  for value in (reference_volume, reference_pressure, external_pressure, gamma)]
        if not all(np.isfinite(value).all() for value in params) or not (params[0] > 0).all():
            raise ValueError('expected finite gas parameters and positive reference volume')
        if not self.mesh.anchors:
            params = [np.zeros((count, 1), np.float32)] * 4
            active = np.zeros((count, 1), bool)
        if not self.mesh.nvertex:
            position, fixed = np.zeros((count, 1, 3), np.float32), np.zeros((count, 1), bool)
        return SimpleNamespace(nenv=count, position=position, fixed=fixed, active=active,
                               **dict(zip(self.reads[1:5], params, strict=True)))

    def run(self, position, reference_volume, reference_pressure, external_pressure, gamma, fixed=False, active=True):
        data = self.inputs(position, reference_volume, reference_pressure, external_pressure, gamma, fixed, active)
        tails = [(len(self.mesh.anchors),)] * 4 + [(len(self.mesh.faces), 3)] + [(self.mesh.nvertex, 3)] * 2
        outputs = FemCavityPressure(*(np.empty((data.nenv, *tail), bool if name == 'valid' else np.float32)
                                      for name, tail in zip(self.writes, tails, strict=True)))
        width = 128 * self.G
        for batch, ports in enumerate(self.batches(data)):
            for target, result in zip(outputs, self.simulate_batch(*ports), strict=True):
                chunk = target[batch * width:(batch + 1) * width]
                chunk[:] = result.reshape(width, -1)[:len(chunk), :prod(target.shape[1:])].reshape(chunk.shape)
        return outputs


def build(faces, cavity, nnode, G=1):
    mesh = bind(faces, cavity, nnode)
    cx = _conv.Context(G)
    nodes, groups = max(1, nnode), max(1, len(mesh.anchors))
    inputs = (cx.temp(nodes, 3), *(cx.temp(groups, 1) for _ in range(4)),
              cx.temp(nodes, 1, nl.int32), cx.temp(groups, 1, nl.int32))
    indices = tuple(tile.slot for tile in emit(cx, mesh, *inputs))
    shapes, dtypes, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    if cx.slot_bytes > _conv.CAPACITY:
        raise _conv.CapacityError(f'{cx.slot_bytes} bytes/partition exceeds {_conv.CAPACITY}')
    cx.instructions['DMA'] = len(inputs) + len(indices)

    @nki.jit
    def kernel(position, reference_volume, reference_pressure, external_pressure, gamma, fixed, active):
        slots = [nl.ndarray(shapes[idx], dtype=dtypes[idx], buffer=nl.sbuf) for idx in range(len(shapes))]
        ports = (position, reference_volume, reference_pressure, external_pressure, gamma, fixed, active)
        for idx in range(len(ports)):
            nisa.dma_copy(dst=slots[idx], src=ports[idx])
        execute_ops(slots, ops)
        outputs = []
        for idx in indices:
            result = nl.ndarray(shapes[idx], dtype=dtypes[idx], buffer=nl.shared_hbm)
            nisa.dma_copy(dst=result, src=slots[idx])
            outputs.append(result)
        return tuple(outputs)

    return CavityKernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions, cx.slot_bytes,
                        kernel, shapes[:7], (np.float32,) * 5 + (np.int32,) * 2, mesh=mesh)


def run(position, faces, cavity, reference_volume, reference_pressure, external_pressure, gamma,
        fixed=False, active=True, *, G=1):
    if position.ndim != 3:
        raise ValueError('expected position (env, node, 3)')
    return build(faces, cavity, position.shape[1], G).run(
        position, reference_volume, reference_pressure, external_pressure, gamma, fixed, active)


fem_cavity_pressure = run
