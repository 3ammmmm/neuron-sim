"""Runtime section integrals and consistent endpoint forces for tapered cables."""

from typing import NamedTuple

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.runtime import conv as _conv
from neuron_sim.cable.core.cable_axial_force.kernel import _unit_and_length
from neuron_sim.cable.core.cable_node_force import _runs
from neuron_sim.primitives.prim_recip import emit_recip, emit_recip_or
from neuron_sim.types import Binding, make_data_class


class CableTaperedSection(NamedTuple):
    edge_mass: np.ndarray
    center_of_mass: np.ndarray
    compliance: np.ndarray
    stiffness: np.ndarray
    tension: np.ndarray
    edge_valid: np.ndarray
    node_mass: np.ndarray
    body_force: np.ndarray
    distributed_force: np.ndarray
    axial_force: np.ndarray
    node_force: np.ndarray


BINDING = Binding('cable_tapered_section', ('reference_position', 'position', 'radius', 'density', 'young',
                                            'edge_load', 'endpoint_load', 'acceleration'), CableTaperedSection._fields)
_Data = make_data_class(BINDING.reads + BINDING.writes)


def _inverse_modulus(cx, radius, young):
    """Integrate reciprocal modulus in the coordinate u = t*r1/r(t)."""
    op = cx.binary
    ratio = emit_recip(cx, radius)
    cx.issue('mul', ratio, ratio, young)
    swap = op('greater', ratio.cols(1), ratio.cols(0))
    high = cx.select(swap, ratio.cols(1), ratio.cols(0))
    low = cx.select(swap, ratio.cols(0), ratio.cols(1))
    cx.release(ratio)
    relative = emit_recip(cx, high)
    cx.issue('mul', relative, relative, low)
    cx.release(high)
    cx.release(low)
    gap = op('fill', relative, 1.)
    cx.issue('sub', gap, gap, relative)
    far = op('ge', gap, 0.25)
    logarithm = cx.temp(*gap.shape)
    cx.ops.append(('log', logarithm.ref(), relative.ref(), None))
    cx.instructions['GpSimd'] += 1
    cx.issue('neg', logarithm, logarithm)
    cx.issue('sub', logarithm, logarithm, gap)
    cx.issue('mul', logarithm, logarithm, relative)
    cx.release(relative)
    square = op('mul', gap, gap)
    weight = emit_recip_or(cx, square, far, 0.)
    cx.release(square)
    cx.issue('mul', weight, weight, logarithm)
    cx.release(logarithm)
    series = op('fill', gap, -1. / 156.)
    for power in range(10, 0, -1):
        cx.issue('mul', series, series, gap)
        cx.issue('offset', series, series, -1. / ((power + 1) * (power + 2)))
    cx.issue('mul', series, series, gap)
    cx.issue('offset', series, series, 0.5)
    cx.issue('copy_if', series, weight, far)
    for tile in (gap, weight, far):
        cx.release(tile)
    inverse = emit_recip(cx, young)
    first = cx.select(swap, inverse.cols(1), inverse.cols(0))
    second = cx.select(swap, inverse.cols(0), inverse.cols(1))
    cx.release(swap)
    cx.release(inverse)
    cx.issue('sub', second, second, first)
    cx.issue('mul', second, second, series)
    cx.issue('add', first, first, second)
    cx.release(second)
    cx.release(series)
    return first


def _moments(cx, rest, product):
    op = cx.binary
    radius, density = cx.fields['radius'], cx.fields['density']
    square = op('mul', radius, radius)
    cross = op('add', square.cols(0), square.cols(1))
    cx.issue('scale', cross, cross, 3.)
    mixed = op('scale', product, 4.)
    cx.issue('add', cross, cross, mixed)
    cx.issue('scale', mixed, product, 6.)
    factor = op('scale', rest, np.pi)
    cx.issue('scale', factor, factor, 1. / 60.)
    masses = []
    for side in (0, 1):
        mass = op('scale', square.cols(side), 12.)
        cx.issue('add', mass, mass, mixed)
        other = op('scale', square.cols(1 - side), 2.)
        cx.issue('add', mass, mass, other)
        cx.issue('mul', mass, mass, density.cols(side))
        cx.issue('mul', other, cross, density.cols(1 - side))
        cx.issue('add', mass, mass, other)
        cx.issue('mul', mass, mass, factor)
        cx.release(other)
        masses.append(mass)
    for tile in (square, cross, mixed, factor):
        cx.release(tile)
    total = op('add', *masses)
    cx.fields['edge_mass'] = total
    empty = op('le', total, 0.)
    half = op('fill', total, 0.5)
    safe = cx.select(empty, half, total)
    fraction = emit_recip(cx, safe)
    cx.issue('mul', fraction, fraction, masses[1])
    cx.issue('copy_if', fraction, half, empty)
    for tile in (empty, half, safe):
        cx.release(tile)
    return masses, fraction


def _accumulate(cx, edges, target, sources):
    for first, count, left, right in _runs(edges):
        pairs = ((left, sources[0]), (right, sources[1]))
        for base, source in (pairs if left >= right else pairs[::-1]):
            block = target.rows(base, count)
            cx.issue('add', block, block, source.rows(first, count))
    for source in sources:
        cx.release(source)


def emit(cx, edges, nnode):
    fields, op = cx.fields, cx.binary
    for name in BINDING.writes[6:]:
        target = cx.temp(nnode, 1 if name == 'node_mass' else 3)
        if not edges or name in ('node_mass', 'distributed_force', 'axial_force'):
            cx.issue('fill', target, target, 0.)
        fields[name] = target
    if not edges:
        return
    starts, ends = zip(*edges, strict=True)
    origin = _conv.gather_static(cx, fields['reference_position'], starts)
    delta = _conv.gather_static(cx, fields['reference_position'], ends)
    cx.issue('sub', delta, delta, origin)
    cx.release(origin)
    rest, valid = _unit_and_length(cx, delta)
    cx.release(delta)
    radius = fields['radius']
    product = op('mul', radius.cols(0), radius.cols(1))
    compliance = _inverse_modulus(cx, radius, fields['young'])
    area = op('scale', product, np.pi)
    inverse = emit_recip(cx, area)
    cx.issue('mul', compliance, compliance, rest)
    cx.issue('mul', compliance, compliance, inverse)
    cx.release(area)
    cx.release(inverse)
    stiffness = emit_recip_or(cx, compliance, valid, 0.)
    fields.update(compliance=compliance, stiffness=stiffness)
    masses, fraction = _moments(cx, rest, product)
    cx.release(product)
    _accumulate(cx, edges, fields['node_mass'], masses)
    start = _conv.gather_static(cx, fields['position'], starts)
    end = _conv.gather_static(cx, fields['position'], ends)
    tangent = op('sub', end, start)
    complement = op('fill', fraction, 1.)
    cx.issue('sub', complement, complement, fraction)
    for axis in range(3):
        cx.issue('mul', start.cols(axis), start.cols(axis), complement)
        cx.issue('mul', end.cols(axis), end.cols(axis), fraction)
    cx.issue('add', start, start, end)
    fields['center_of_mass'] = start
    for tile in (end, complement, fraction):
        cx.release(tile)
    length, defined = _unit_and_length(cx, tangent)
    cx.issue('mul', valid, valid, defined)
    cx.release(defined)
    fields['edge_valid'] = cx.temp(len(edges), 1, nl.int32)
    cx.issue('copy', fields['edge_valid'], valid)
    extension = op('sub', length, rest)
    cx.release(rest)
    cx.issue('mul', extension, extension, stiffness)
    tension = cx.select(valid, extension, 0.)
    fields['tension'] = tension
    cx.release(valid)
    cx.release(extension)
    for axis in range(3):
        cx.issue('mul', tangent.cols(axis), tangent.cols(axis), tension)
    _accumulate(cx, edges, fields['axial_force'], (tangent, op('neg', tangent)))
    loads = [op('add', fields['endpoint_load'].cols(offset, 3), fields['edge_load']) for offset in (0, 3)]
    forces = []
    for side in (0, 1):
        force = op('scale', loads[side], 2.)
        cx.issue('add', force, force, loads[1 - side])
        for axis in range(3):
            cx.issue('mul', force.cols(axis), force.cols(axis), length)
        cx.issue('scale', force, force, 1. / 6.)
        forces.append(force)
    for tile in (*loads, length):
        cx.release(tile)
    _accumulate(cx, edges, fields['distributed_force'], forces)
    for axis in range(3):
        cx.issue('mul_rows', fields['body_force'].cols(axis), fields['node_mass'], fields['acceleration'].cols(axis))
    cx.issue('add', fields['node_force'], fields['body_force'], fields['distributed_force'])
    cx.issue('add', fields['node_force'], fields['node_force'], fields['axial_force'])


def build(edges, nnode=None, G=1):
    """Specialize a static edge map and node count, or a model carrying both."""
    if nnode is None:
        edges, nnode = edges.edges, edges.nnode
    edges = np.asarray(edges)
    if edges.ndim != 2 or edges.shape[1] != 2 or edges.dtype.kind not in 'iu':
        raise ValueError('expected integer edges of shape (nedge, 2)')
    if nnode < 0 or any(not 0 <= int(node) < nnode for node in edges.flat):
        raise ValueError('node index out of range')
    edges = tuple((int(left), int(right)) for left, right in edges)
    nedge = len(edges)
    cx = _conv.Context(G)
    inputs = BINDING.reads if edges else ()
    sizes = ((nnode, 3), (nnode, 3), (nedge, 2), (nedge, 2), (nedge, 2), (nedge, 3), (nedge, 6), (1, 3))
    for name, size in zip(inputs, sizes[:len(inputs)], strict=True):
        cx.fields[name] = cx.temp(*size)
    if nnode:
        emit(cx, edges, nnode)
    writes = tuple(name for name in BINDING.writes if name in cx.fields)
    outputs = tuple(cx.fields[name].slot for name in writes)
    shapes, dtypes, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    cx.instructions['DMA'] += len(inputs) + len(outputs)

    def launch(args):
        slots = [nl.ndarray(shape, dtypes[index], buffer=nl.sbuf) for index, shape in enumerate(shapes)]
        for index, source in enumerate(args):
            nisa.dma_copy(dst=slots[index], src=source)
        for instruction in ops:
            if instruction[0] == 'log':
                nisa.activation(dst=_conv._view(slots, instruction[1]), data=_conv._view(slots, instruction[2]),
                                op=nl.log, engine=nisa.engine.gpsimd)
            else:
                _conv.execute_ops(slots, (instruction,))
        results = []
        for index in outputs:
            result = nl.ndarray(shapes[index], dtypes[index], buffer=nl.shared_hbm)
            nisa.dma_copy(dst=result, src=slots[index])
            results.append(result)
        return tuple(results)

    @nki.jit
    def kernel(reference_position, position, radius, density, young, edge_load, endpoint_load, acceleration):
        return launch((reference_position, position, radius, density, young, edge_load, endpoint_load, acceleration))

    @nki.jit
    def isolated():
        return launch(())

    function = kernel if edges else isolated
    return _conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions, cx.slot_bytes,
                        function, shapes[:len(inputs)], (np.float32,) * len(inputs), inputs, writes)


def prepare(reference_position, position, edges, radius, density, young, edge_load=0, endpoint_load=0, acceleration=0):
    """Validate and broadcast host inputs without evaluating any section properties."""
    if position.ndim != 3 or position.shape[-1] != 3 or position.dtype != np.float32:
        raise ValueError('expected float32 positions of shape (nenv, nnode, 3)')
    nenv, nnode = position.shape[:2]
    kernel = build(edges, nnode)
    shape = (nenv, len(edges))

    def field(value, size):
        return np.broadcast_to(np.asarray(value, np.float32), size)

    materials = []
    for name, value in (('radius', radius), ('density', density), ('young', young)):
        values = field(value, (*shape, 2))
        if any(not (0 <= value < np.inf if name == 'density' else 0 < value < np.inf) for value in values.flat):
            raise ValueError(f'invalid {name}')
        materials.append(values)
    inputs = (field(reference_position, position.shape), position, *materials, field(edge_load, (*shape, 3)),
              field(endpoint_load, (*shape, 2, 3)), field(acceleration, (nenv, 3)))
    outputs = [np.empty(shape, np.float32), np.empty((*shape, 3), np.float32),
               *(np.empty(shape, np.float32) for _ in range(3)), np.empty(shape, bool),
               np.empty((nenv, nnode), np.float32), *(np.empty_like(position) for _ in range(4))]
    return kernel, _Data(nenv, position.dtype, *inputs, *outputs)


def run(reference_position, position, edges, radius, density, young, edge_load=0, endpoint_load=0, acceleration=0):
    kernel, data = prepare(reference_position, position, edges, radius, density, young, edge_load, endpoint_load,
                           acceleration)
    result = kernel.simulate(data)
    return CableTaperedSection(*(getattr(result, name) for name in BINDING.writes))
