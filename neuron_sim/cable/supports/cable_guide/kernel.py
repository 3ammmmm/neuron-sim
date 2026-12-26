"""Frictionless point guides with static connectivity and per-frame cable controls."""

from typing import NamedTuple

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.runtime import conv as _conv
from neuron_sim.primitives.vector_math.kernel import emit_dot3
from neuron_sim.cable.core.cable_axial_damping.kernel import _difference
from neuron_sim.cable.core.cable_axial_force.kernel import _unit_and_length
from neuron_sim.types import Binding, make_data_class


class GuideModel(NamedTuple):
    edges: np.ndarray
    nnode: int
    support_id: np.ndarray
    nsupport: int


class CableGuide(NamedTuple):
    side_length: np.ndarray
    side_rate: np.ndarray
    tangent: np.ndarray
    length: np.ndarray
    length_rate: np.ndarray
    extension: np.ndarray
    tension: np.ndarray
    node_force: np.ndarray
    guide_force: np.ndarray
    support_reaction: np.ndarray


_STATES = ('position', 'velocity', 'guide_position', 'guide_velocity')
_CONTROLS = ('target_length', 'stiffness', 'damping', 'target_rate')
BINDING = Binding('cable_guide', _STATES + _CONTROLS + ('valid',), CableGuide._fields)
_GuideData = make_data_class(BINDING.reads + BINDING.writes)


def _relative(cx, name, nodes, guides, mask):
    start = _conv.gather_static(cx, cx.fields[name], nodes)
    end = _conv.gather_static(cx, cx.fields['guide_' + name], guides)
    delta = _difference(cx, start, end, mask)
    cx.release(start)
    cx.release(end)
    return delta


def _reduce(cx, rows, indices, values):
    total = cx.temp(rows, values.shape[1])
    cx.issue('fill', total, total, 0.)
    _conv.scatter_add_static(cx, total, indices, values)
    return total


def emit(cx, nodes, supports, nsupport):
    fields = cx.fields
    count = len(supports)
    guides = tuple(index // 2 for index in range(2 * count))
    mask = _conv.gather_static(cx, fields['valid'], guides)
    tangent = _relative(cx, 'position', nodes, guides, mask)
    cx.release(mask)
    side_length, defined = _unit_and_length(cx, tangent)
    relative = _relative(cx, 'velocity', nodes, guides, defined)
    cx.release(defined)
    side_rate = emit_dot3(cx, tangent, relative)
    cx.release(relative)
    length = _reduce(cx, count, guides, side_length)
    rate = _reduce(cx, count, guides, side_rate)
    fields.update(side_length=side_length, side_rate=side_rate, tangent=tangent, length=length, length_rate=rate)

    target, stiffness, damping, payout = (cx.select(fields['valid'], fields[name], 0.) for name in _CONTROLS)
    extension = cx.binary('sub', length, target)
    cx.release(target)
    cx.issue('sub', payout, rate, payout)
    cx.issue('mul', damping, damping, payout)
    cx.release(payout)
    cx.issue('mul', stiffness, stiffness, extension)
    cx.issue('add', stiffness, stiffness, damping)
    cx.release(damping)
    tension = cx.binary('fill', length, 0.)
    active = cx.binary('greater', length, tension)
    for value in (extension, stiffness):
        nonnegative = cx.binary('ge', value, 0.)
        cx.issue('mul', active, active, nonnegative)
        cx.release(nonnegative)
    cx.issue('copy_if', tension, stiffness, active)
    cx.release(stiffness)
    cx.release(active)
    fields.update(extension=extension, tension=tension)

    magnitude = _conv.gather_static(cx, tension, guides)
    force = cx.temp(*tangent.shape)
    for axis in range(3):
        cx.issue('mul', force.cols(axis), tangent.cols(axis), magnitude)
    cx.release(magnitude)
    fields['node_force'] = _reduce(cx, fields['position'].shape[0], nodes, force)
    guide_force = _reduce(cx, count, guides, force)
    cx.release(force)
    cx.issue('neg', guide_force, guide_force)
    fields['guide_force'] = guide_force
    fields['support_reaction'] = _reduce(cx, nsupport, supports, guide_force)


def build(m, G=1):
    """Specialize a nonempty GuideModel, keeping all frame values in HBM inputs."""
    edges, support_id = np.asarray(m.edges), np.asarray(m.support_id)
    if edges.ndim != 2 or edges.shape[1] != 2 or edges.dtype.kind not in 'iu' or not len(edges):
        raise ValueError('expected nonempty integer (nguide, 2) edges')
    if support_id.shape != (len(edges),) or support_id.dtype.kind not in 'iu':
        raise ValueError('expected integer (nguide,) support IDs')
    nodes = tuple(map(int, edges.flat))
    supports = tuple(map(int, support_id))
    for size, indices in ((m.nnode, nodes), (m.nsupport, supports)):
        if (not isinstance(size, (int, np.integer)) or isinstance(size, bool)
                or min(indices) < 0 or max(indices) >= size):
            raise ValueError('invalid node or support range')
    cx = _conv.Context(G)
    for name in BINDING.reads:
        rows = int(m.nnode) if name in ('position', 'velocity') else len(edges)
        cx.fields[name] = cx.temp(rows, 3 if name in _STATES else 1, nl.int32 if name == 'valid' else nl.float32)
    emit(cx, nodes, supports, int(m.nsupport))
    shapes, dtypes, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    outputs = tuple(cx.fields[name].slot for name in BINDING.writes)
    cx.instructions['DMA'] += len(BINDING.reads) + len(outputs)

    @nki.jit
    def kernel(position, velocity, guide_position, guide_velocity, target_length, stiffness, damping,
               target_rate, valid):
        slots = [nl.ndarray(shape, dtypes[index], buffer=nl.sbuf) for index, shape in enumerate(shapes)]
        inputs = (position, velocity, guide_position, guide_velocity, target_length, stiffness, damping, target_rate,
                  valid)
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
                        kernel, shapes[:len(BINDING.reads)], (np.float32,) * 8 + (np.int32,))


def frame(model, position, velocity, guide_position, guide_velocity, target_length, stiffness,
          damping=0, target_rate=0, valid=True):
    """Pack a frame for a reusable kernel. Disabled guides contribute zero to every output."""
    shape = (len(position), len(model.edges))
    states = (position, velocity, guide_position, guide_velocity)
    for state, rows in zip(states, (model.nnode, model.nnode, shape[1], shape[1]), strict=True):
        if state.shape != (shape[0], rows, 3) or state.dtype != np.float32:
            raise ValueError('expected matching float32 node and guide states')
    valid = np.broadcast_to(valid, shape)
    if valid.dtype != np.bool_:
        raise ValueError('expected boolean validity mask')
    controls = tuple(np.broadcast_to(np.asarray(value, np.float32), shape)
                     for value in (target_length, stiffness, damping, target_rate))
    for index, control in enumerate(controls):
        if any(not np.isfinite(value) or (index < 3 and value < 0) for value in control[valid]):
            raise ValueError('expected finite controls and nonnegative target length, stiffness and damping')
    scalars = (np.empty(shape, np.float32) for _ in range(4))
    return _GuideData(shape[0], position.dtype, *states, *controls, valid,
                      np.empty((*shape, 2), np.float32), np.empty((*shape, 2), np.float32),
                      np.empty((*shape, 2, 3), np.float32), *scalars,
                      np.empty_like(position), np.empty_like(guide_position),
                      np.empty((shape[0], model.nsupport, 3), np.float32))


def run(position, velocity, edges, guide_position, guide_velocity, support_id, nsupport,
        target_length, stiffness, damping=0, target_rate=0, valid=True):
    model = GuideModel(edges, position.shape[1], support_id, nsupport)
    kernel = build(model)
    data = frame(model, position, velocity, guide_position, guide_velocity, target_length, stiffness,
                 damping, target_rate, valid)
    result = kernel.simulate(data)
    return CableGuide(*(getattr(result, name) for name in BINDING.writes))
