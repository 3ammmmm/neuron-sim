"""Resident thermal bending and nodal couples for directed chains."""

from typing import NamedTuple

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.runtime import conv as _conv
from neuron_sim.primitives.vector_math.kernel import _release, _scale, emit_cross, emit_dot3, emit_scale_add
from neuron_sim.cable.core.cable_bending_geometry.kernel import _normalize, _rescale
from neuron_sim.primitives.prim_recip import emit_recip, emit_recip_or
from neuron_sim.types import Binding, make_data_class


class CableThermalBend(NamedTuple):
    thermal_strain: np.ndarray
    gradient: np.ndarray
    thermal_curvature: np.ndarray
    reference_curvature: np.ndarray
    reference_change: np.ndarray
    curvature: np.ndarray
    moment: np.ndarray
    energy: np.ndarray
    node_force: np.ndarray
    frame_moment: np.ndarray
    node_moment: np.ndarray
    reaction_moment: np.ndarray
    hinge_valid: np.ndarray


_INPUTS = dict(position=3, frame=6, stiffness=2, reference_length=1, expansion=1,
               temperature_gradient=3, temperature_change=1, rest_curvature=2, previous_reference=2, fixed=1)
BINDING = Binding('cable_thermal_bend', tuple(_INPUTS), CableThermalBend._fields)
_CableData = make_data_class(BINDING.reads + BINDING.writes)


def _zeros(cx, rows, width):
    tile = cx.temp(rows, width)
    cx.issue('fill', tile, tile, 0.)
    return tile


def _independent(cx, first, second):
    cross = emit_cross(cx, first, second)
    squared = emit_dot3(cx, cross, cross)
    invalid = cx.binary('le', squared, (4. * float(np.finfo(np.float32).eps)) ** 2)
    result = cx.binary('fill', invalid, 1.)
    cx.issue('sub', result, result, invalid)
    _release(cx, cross, squared, invalid)
    return result


def _material(cx, axes):
    fields = cx.fields
    alpha = fields['expansion']
    fields['thermal_strain'] = cx.binary('mul', alpha, fields['temperature_change'])
    gradient = cx.temp(alpha.shape[0], 2)
    for index, axis in enumerate(axes):
        projection = emit_dot3(cx, axis, fields['temperature_gradient'])
        cx.issue('copy', gradient.cols(index), projection)
        cx.release(projection)
    thermal = _scale(cx, alpha, gradient)
    cx.issue('neg', thermal, thermal)
    reference = cx.binary('add', fields['rest_curvature'], thermal)
    fields.update(gradient=gradient, thermal_curvature=thermal, reference_curvature=reference,
                  reference_change=cx.binary('sub', reference, fields['previous_reference']))


def _hinges(cx, axes, before, after):
    fields = cx.fields
    valid = _independent(cx, *axes)
    resolved = _independent(cx, before, after)
    cosine = emit_dot3(cx, before, after)
    nonpositive = cx.binary('le', cosine, 0.)
    one = cx.binary('fill', cosine, 1.)
    cx.issue('copy_if', one, resolved, nonpositive)
    cx.issue('mul', valid, valid, one)
    cx.issue('copy', fields['hinge_valid'], valid)
    _release(cx, cosine, nonpositive, one, resolved)

    jump = cx.binary('sub', after, before)
    length = fields['reference_length']
    inverse = emit_recip(cx, length)
    natural = _scale(cx, length, fields['reference_curvature'])
    spring = _scale(cx, inverse, fields['stiffness'])
    integrated = cx.temp(length.shape[0], 2)
    for index, axis in enumerate(axes):
        projection = emit_dot3(cx, jump, axis)
        cx.issue('mul', integrated.cols(index), projection, valid)
        cx.issue('mul', natural.cols(index), natural.cols(index), valid)
        cx.release(projection)
    _release(cx, valid, jump)
    fields['curvature'] = _scale(cx, inverse, integrated)
    change = cx.binary('sub', integrated, natural)
    _release(cx, inverse, integrated, natural)
    moment = cx.binary('mul', spring, change)
    fields['moment'] = moment
    cx.issue('mul', change, change, moment)
    energy = cx.binary('add', change.cols(0), change.cols(1))
    cx.issue('scale', energy, energy, 0.5)
    fields['energy'] = energy
    _release(cx, change, spring)
    first = _scale(cx, moment.cols(0), axes[0])
    world = emit_scale_add(cx, first, moment.cols(1), axes[1])
    cx.release(first)
    return world


def _loads(cx, starts, ends, arm, tangent, inverse, world):
    fields = cx.fields
    force, frame = fields['node_force'], fields['frame_moment']
    outer = []
    for hinges, neighbors, sign in ((ends, starts, -1.), (starts, ends, 1.)):
        local = _conv.gather_static(cx, world, hinges)
        parallel = emit_dot3(cx, local, tangent)
        normal = _scale(cx, parallel, tangent)
        cx.issue('sub', normal, normal, local)
        endpoint = _scale(cx, inverse, normal)
        _release(cx, local, parallel, normal)
        couple = emit_cross(cx, arm, endpoint)
        cx.issue('scale', couple, couple, sign)
        _conv.scatter_add_static(cx, force, hinges, endpoint)
        _conv.scatter_add_static(cx, frame, hinges, couple)
        outer.append((neighbors, endpoint, couple))
    cx.issue('neg', force, force)
    cx.issue('neg', frame, frame)
    total = cx.binary('copy', frame)
    for neighbors, endpoint, couple in outer:
        _conv.scatter_add_static(cx, force, neighbors, endpoint)
        _conv.scatter_add_static(cx, total, neighbors, couple)
        _release(cx, endpoint, couple)
    fields['node_moment'] = total
    reaction = _zeros(cx, total.shape[0], 3)
    for col in range(3):
        cx.issue('copy_if', reaction.cols(col), total.cols(col), fields['fixed'])
    cx.issue('neg', reaction, reaction)
    fields['reaction_moment'] = reaction


def emit(cx, starts, ends):
    fields = cx.fields
    position = fields['position']
    nodes = position.shape[0]
    axes = [cx.binary('copy', fields['frame'].cols(offset, 3)) for offset in (0, 3)]
    for axis in axes:
        undo = _rescale(cx, axis)
        _release(cx, undo, *_normalize(cx, axis, 0.))
    _material(cx, axes)
    fields['hinge_valid'] = cx.temp(nodes, 1, nl.int32)
    fields['node_force'] = _zeros(cx, nodes, 3)
    fields['frame_moment'] = _zeros(cx, nodes, 3)
    if not starts:
        cx.issue('fill', fields['hinge_valid'], fields['hinge_valid'], 0)
        for name, width in (('curvature', 2), ('moment', 2), ('energy', 1),
                            ('node_moment', 3), ('reaction_moment', 3)):
            fields[name] = _zeros(cx, nodes, width)
        _release(cx, *axes)
        return

    arm = _conv.gather_static(cx, position, ends)
    origin = _conv.gather_static(cx, position, starts)
    cx.issue('sub', arm, arm, origin)
    cx.release(origin)
    tangent = cx.binary('copy', arm)
    undo = _rescale(cx, tangent)
    length, valid = _normalize(cx, tangent, 0.)
    cx.issue('mul', length, length, undo)
    inverse = emit_recip_or(cx, length, valid, 0.)
    _release(cx, length, valid, undo)
    before, after = _zeros(cx, nodes, 3), _zeros(cx, nodes, 3)
    _conv.scatter_static(cx, before, ends, tangent)
    _conv.scatter_static(cx, after, starts, tangent)
    world = _hinges(cx, axes, before, after)
    _release(cx, before, after, *axes)
    _loads(cx, starts, ends, arm, tangent, inverse, world)
    _release(cx, arm, tangent, inverse, world)


def build(nnode, edges, G=1):
    edges = np.asarray(edges)
    if edges.ndim != 2 or edges.shape[1] != 2 or not np.issubdtype(edges.dtype, np.integer):
        raise ValueError('expected integer edges of shape (nedge, 2)')
    starts, ends = edges.T.tolist()
    if nnode < 0 or any(not 0 <= node < nnode for node in starts + ends):
        raise ValueError('node index out of range')
    if any(len(set(indices)) != len(indices) for indices in (starts, ends)):
        raise ValueError('expected at most one incoming and one outgoing edge per node')
    cx = _conv.Context(G)
    for name, width in _INPUTS.items():
        cx.fields[name] = cx.temp(nnode, width, nl.int32 if name == 'fixed' else nl.float32)
    emit(cx, starts, ends)
    outputs = tuple(cx.fields[name].slot for name in BINDING.writes)
    shapes, dtypes, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    cx.instructions['DMA'] += len(_INPUTS) + len(outputs)

    @nki.jit
    def kernel(position, frame, stiffness, reference_length, expansion, temperature_gradient,
               temperature_change, rest_curvature, previous_reference, fixed):
        inputs = (position, frame, stiffness, reference_length, expansion, temperature_gradient,
                  temperature_change, rest_curvature, previous_reference, fixed)
        slots = [nl.ndarray(shape, dtypes[index], buffer=nl.sbuf) for index, shape in enumerate(shapes)]
        for index, source in enumerate(inputs):
            nisa.dma_copy(dst=slots[index], src=source)
        _conv.execute_ops(slots, ops)
        results = []
        for index in outputs:
            result = nl.ndarray(shapes[index], dtypes[index], buffer=nl.shared_hbm)
            nisa.dma_copy(dst=result, src=slots[index])
            results.append(result)
        return tuple(results)

    types = (np.float32,) * (len(_INPUTS) - 1) + (np.int32,)
    return _conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions,
                        cx.peak, kernel, shapes[:len(_INPUTS)], types)


def prepare(position, frame, stiffness, reference_length, expansion, temperature_gradient,
            temperature_change=0, rest_curvature=0, previous_reference=None, fixed=False):
    """Broadcast logical inputs without evaluating any material or geometric quantities."""
    if position.ndim != 3 or position.shape[-1] != 3 or position.dtype != np.float32:
        raise ValueError('expected float32 positions of shape (nenv, nnode, 3)')
    shape = position.shape[:2]

    def field(value, *tail):
        data = np.broadcast_to(np.asarray(value, np.float32), (*shape, *tail))
        if not np.isfinite(data).all():
            raise ValueError('expected finite section data')
        return data

    length, stiffness = field(reference_length), field(stiffness, 2)
    fixed = np.broadcast_to(fixed, shape)
    if any(value <= 0 for value in length.flat) or any(value < 0 for value in stiffness.flat):
        raise ValueError('expected positive length and nonnegative stiffness')
    if fixed.dtype != np.bool_:
        raise ValueError('expected boolean fixed mask')
    cold = field(rest_curvature, 2)
    previous = cold if previous_reference is None else field(previous_reference, 2)
    outputs = [np.empty((*shape, width) if width > 1 else shape, np.float32)
               for width in (1, 2, 2, 2, 2, 2, 2, 1, 3, 3, 3, 3)]
    return _CableData(shape[0], position.dtype, position, field(frame, 2, 3), stiffness, length,
                      field(expansion), field(temperature_gradient, 3), field(temperature_change),
                      cold, previous, fixed, *outputs, np.empty(shape, bool))


def run(position, edges, frame, stiffness, reference_length, expansion, temperature_gradient,
        temperature_change=0, rest_curvature=0, previous_reference=None, fixed=False):
    data = prepare(position, frame, stiffness, reference_length, expansion, temperature_gradient,
                   temperature_change, rest_curvature, previous_reference, fixed)
    kernel = build(position.shape[1], edges)
    result = kernel.simulate(data) if position.shape[1] else data
    return CableThermalBend(*(getattr(result, name) for name in BINDING.writes))
