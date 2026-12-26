"""Moving FEM patches coupled to runtime-selected rigid thermal reservoirs."""

from types import SimpleNamespace
from typing import NamedTuple

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.runtime import conv as _conv
from neuron_sim.primitives.vector_math import kernel as _math
from neuron_sim.primitives.prim_recip import emit_recip
from neuron_sim.primitives.prim_rsqrt import emit_rsqrt
from neuron_sim.types import Binding


class FemRigidHeat(NamedTuple):
    position: np.ndarray
    area: np.ndarray
    surface_temperature: np.ndarray
    contact_heat: np.ndarray
    nodal_heat: np.ndarray
    body_heat: np.ndarray
    external_heat: np.ndarray
    temperature: np.ndarray
    body_temperature: np.ndarray


BINDING = Binding('fem_rigid_heat', ('temperature', 'body_temperature', 'current', 'nodal_capacity',
                                   'body_capacity', 'body_fixed', 'dt', 'body_id', 'resistance',
                                   'area_fraction', 'active'), FemRigidHeat._fields)


def _triple(first, second, third):
    return sum(first[axis] * (second[head] * third[tail] - second[tail] * third[head])
               for axis, head, tail in ((0, 1, 2), (1, 2, 0), (2, 0, 1)))


def _patches(reference, tets, face_id, weights):
    if reference.ndim != 2 or reference.shape[1] != 3 or not np.isfinite(reference).all():
        raise ValueError('expected finite reference (node, 3)')
    if reference.dtype != np.float32:
        raise TypeError('expected float32 coordinates')
    if tets.ndim != 2 or tets.shape[1] != 4 or tets.dtype.kind not in 'iu':
        raise ValueError('expected integer tetrahedra')
    if (tets < 0).any() or (tets >= len(reference)).any():
        raise IndexError('invalid tetrahedron node')
    boundary = {}
    for tet in map(sorted, tets.tolist()):
        origin, first, second, third = reference[tet]
        if len(set(tet)) != 4 or _triple(first - origin, second - origin, third - origin) == 0:
            continue
        for index, opposite in enumerate(tet):
            key = tuple(tet[:index] + tet[index + 1:])
            boundary[key] = None if key in boundary else opposite
    faces = []
    for key, opposite in sorted(boundary.items()):
        if opposite is not None:
            start, mid, end = reference[list(key)]
            inward = _triple(reference[opposite] - start, mid - start, end - start) > 0
            faces.append(key[::-1] if inward else key)
    ids = np.asarray(face_id)
    if ids.ndim != 1 or ids.dtype.kind not in 'iu':
        raise TypeError('expected integer face indices')
    if (ids < 0).any() or (ids >= len(faces)).any():
        raise IndexError('invalid face index')
    weights = np.asarray(weights, np.float32)
    if weights.shape != (len(ids), 3) or (weights < 0).any() or not np.isfinite(weights).all():
        raise ValueError('expected nonnegative finite weights (contact, 3)')
    total = weights.sum(axis=1, keepdims=True)
    if (abs(total - 1) > 8 * np.finfo(np.float32).eps).any():
        raise ValueError('weights must sum to one')
    return [faces[index] for index in ids], (weights / total).tolist()


def _sample(cx, nodes, weights):
    fields = cx.fields
    position = cx.temp(len(nodes), 3)
    surface = cx.temp(len(nodes), 1)
    for row, face in enumerate(nodes):
        base = fields['temperature'].rows(face[0], 1)
        point, local = position.rows(row, 1), surface.rows(row, 1)
        cx.issue('copy', local, base)
        for corner, node in enumerate(face):
            weight = weights[row][corner]
            term = cx.binary('scale', fields['current'].rows(node, 1), weight)
            if corner:
                cx.issue('add', point, point, term)
                delta = cx.binary('sub', fields['temperature'].rows(node, 1), base)
                cx.issue('scale', delta, delta, weight)
                cx.issue('add', local, local, delta)
                cx.release(delta)
            else:
                cx.issue('copy', point, term)
            cx.release(term)
    first, second, third = [_conv.gather_static(cx, fields['current'], ids) for ids in zip(*nodes, strict=True)]
    cx.issue('sub', second, second, first)
    cx.issue('sub', third, third, first)
    normal = _math.emit_cross(cx, second, third)
    square = _math.emit_dot3(cx, normal, normal)
    _math._release(cx, first, second, third, normal)
    zero = cx.binary('le', square, 0.)
    one = cx.binary('fill', square, 1.)
    safe = cx.select(zero, one, square)
    inverse = emit_rsqrt(cx, safe)
    area = cx.binary('mul', square, inverse)
    cx.issue('scale', area, area, .5)
    cx.issue('mul', area, area, fields['area_fraction'])
    _math._release(cx, square, zero, one, safe, inverse)
    fields.update(position=position, area=area, surface_temperature=surface)


def _product(cx, left, column):
    result = cx.binary('mul_rows', left[0], column.rows(0, 1))
    for index, vector in enumerate(left[1:], 1):
        term = cx.binary('mul_rows', vector, column.rows(index, 1))
        cx.issue('add', result, result, term)
        cx.release(term)
    return result


def _integrate(cx, generator):
    """Last column of exp([[−dt G B C⁻¹ Bᵀ, dt G gap], [0, 0]]).

    Keep exp(A)−I throughout, omitting the zero bottom row. A degree-six
    Horner seed at A/2**24 is followed by U <- 2U + U², including the
    inhomogeneous column. No inverse of the (possibly singular) network.
    """
    for column in generator:
        cx.issue('scale', column, column, 2.**-24)
    state = [cx.binary('copy', column) for column in generator]
    for degree in range(6, 1, -1):
        for index, column in enumerate(state):
            term = _product(cx, generator[:-1], column)
            cx.issue('scale', term, term, 1. / degree)
            cx.issue('add', column, generator[index], term)
            cx.release(term)
    _math._release(cx, *generator)
    for _ in range(24):
        products = [_product(cx, state[:-1], column) for column in state]
        for column, term in zip(state, products, strict=True):
            cx.issue('add', column, column, column)
            cx.issue('add', column, column, term)
            cx.release(term)
    _math._release(cx, *state[:-1])
    return state[-1]


def _exchange(cx, nodes, weights, nodal_inverse, body_inverse):
    fields = cx.fields
    count = len(nodes)
    gain = emit_recip(cx, fields['resistance'])
    cx.issue('mul', gain, gain, fields['area'])
    cx.issue('mul_rows', gain, gain, fields['dt'])
    enabled = cx.select(fields['active'], gain, 0.)
    cx.release(gain)
    gap = cx.binary('neg', fields['surface_temperature'])
    masks = []
    for body in range(body_inverse.shape[0]):
        mask = cx.binary('ge', fields['body_id'], body)
        upper = cx.binary('lt', fields['body_id'], body + 1)
        cx.issue('mul', mask, mask, upper)
        masks.append(mask)
        value = cx.binary('mul_rows', mask, fields['body_temperature'].rows(body, 1))
        cx.issue('add', gap, gap, value)
        _math._release(cx, upper, value)
    cx.issue('mul', gap, gap, enabled)
    columns = []
    for index, face in enumerate(nodes):
        column = cx.temp(count, 1)
        cx.issue('fill', column, column, 0.)
        for body, mask in enumerate(masks):
            value = cx.binary('mul', mask.rows(index, 1), body_inverse.rows(body, 1))
            term = cx.binary('mul_rows', mask, value)
            cx.issue('add', column, column, term)
            _math._release(cx, value, term)
        for row, other in enumerate(nodes):
            dest = column.rows(row, 1)
            for corner, node in enumerate(face):
                if node in other:
                    factor = weights[index][corner] * weights[row][other.index(node)]
                    term = cx.binary('scale', nodal_inverse.rows(node, 1), factor)
                    cx.issue('add', dest, dest, term)
                    cx.release(term)
        cx.issue('mul', column, column, enabled)
        cx.issue('neg', column, column)
        columns.append(column)
    cx.release(enabled)
    heat = _integrate(cx, [*columns, gap])
    fields['contact_heat'] = heat
    for row, face in enumerate(nodes):
        for corner, node in enumerate(face):
            term = cx.binary('scale', heat.rows(row, 1), weights[row][corner])
            dest = fields['nodal_heat'].rows(node, 1)
            cx.issue('add', dest, dest, term)
            cx.release(term)
    for body, mask in enumerate(masks):
        dest = fields['body_heat'].rows(body, 1)
        cx.issue('mul', mask, mask, heat)
        for row in range(count):
            cx.issue('sub', dest, dest, mask.rows(row, 1))
        cx.release(mask)


def emit(cx, nodes, weights):
    fields = cx.fields
    fields['nodal_heat'] = cx.binary('fill', fields['temperature'], 0.)
    fields['body_heat'] = cx.binary('fill', fields['body_temperature'], 0.)
    if not nodes:
        fields['external_heat'] = cx.binary('fill', fields['body_temperature'], 0.)
        return
    _sample(cx, nodes, weights)
    nodal = emit_recip(cx, fields['nodal_capacity'])
    bodies = emit_recip(cx, fields['body_capacity'])
    zero = cx.binary('fill', bodies, 0.)
    cx.issue('copy_if', bodies, zero, fields['body_fixed'])
    cx.release(zero)
    _exchange(cx, nodes, weights, nodal, bodies)
    reaction = cx.binary('neg', fields['body_heat'])
    fields['external_heat'] = cx.select(fields['body_fixed'], reaction, 0.)
    cx.release(reaction)
    for name, inverse, heat in [('temperature', nodal, 'nodal_heat'), ('body_temperature', bodies, 'body_heat')]:
        delta = cx.binary('mul', fields[heat], inverse)
        updated = cx.binary('add', fields[name], delta)
        magnitude = cx.binary('abs', delta)
        unchanged = cx.binary('le', magnitude, 0.)
        cx.issue('copy_if', updated, fields[name], unchanged)
        fields[name] = updated
        _math._release(cx, inverse, delta, magnitude, unchanged)


class HeatKernel(_conv.Kernel):
    def frame(self, current, temperature, nodal_capacity, body_temperature, body_capacity, body_id, resistance,
              dt, *, area_fraction=1, active=True, body_fixed=False):
        nenv = len(current)
        count = self.shapes[-1][2] if 'active' in self.input_names else 0
        nodes, bodies = self.shapes[0][2], self.shapes[1][2]
        if current.shape != (nenv, nodes, 3) or temperature.shape != (nenv, nodes) or body_temperature.shape != (
                nenv, bodies):
            raise ValueError('inconsistent coordinates or temperatures')
        if any(value.dtype != np.float32 for value in (current, temperature, body_temperature)):
            raise TypeError('expected float32 coordinates and temperatures')
        ids = np.asarray(body_id)
        if ids.dtype.kind not in 'iu' or ids.shape != (count,):
            raise TypeError('expected one integer body index per contact')
        if (ids < 0).any() or (ids >= bodies).any():
            raise IndexError('invalid body index')
        shape = (nenv, count)

        def field(value, size):
            return np.broadcast_to(np.asarray(value, np.float32), size)

        data = SimpleNamespace(nenv=nenv, current=current, temperature=temperature, body_temperature=body_temperature,
                               nodal_capacity=field(nodal_capacity, temperature.shape),
                               body_capacity=field(body_capacity, body_temperature.shape),
                               body_fixed=np.broadcast_to(body_fixed, body_temperature.shape), dt=field(dt, (nenv,)),
                               body_id=np.broadcast_to(ids, shape), resistance=field(resistance, shape),
                               area_fraction=field(area_fraction, shape), active=np.broadcast_to(active, shape))
        if data.active.dtype != np.bool_ or data.body_fixed.dtype != np.bool_:
            raise TypeError('expected boolean masks')
        if not all(np.isfinite(value).all() for value in vars(data).values()):
            raise ValueError('expected finite inputs')
        if ((data.nodal_capacity <= 0).any() or (data.body_capacity <= 0).any() or (data.resistance <= 0).any()
                or (data.dt < 0).any() or (data.area_fraction < 0).any() or (data.area_fraction > 1).any()):
            raise ValueError('invalid capacity, resistance, step or fraction')
        return data

    def run(self, *args, launch=None, **kwargs):
        data = self.frame(*args, **kwargs)
        shape = data.active.shape
        outputs = FemRigidHeat(*(np.empty(size, np.float32) for size in (
            (*shape, 3), shape, shape, shape, data.temperature.shape, data.body_temperature.shape,
            data.body_temperature.shape, data.temperature.shape, data.body_temperature.shape)))
        width = 128 * self.G
        for batch, inputs in enumerate(self.batches(data)):
            results = (launch or self.simulate_batch)(*inputs)
            for name, value in zip(self.output_names, results, strict=True):
                chunk = getattr(outputs, name)[batch * width:(batch + 1) * width]
                chunk[:] = value.reshape(width, *chunk.shape[1:])[:len(chunk)]
        return outputs


def build(reference, tets, face_id, weights, nbody, G=1):
    nodes, coefficients = _patches(reference, tets, face_id, weights)
    count, nnode = len(nodes), len(reference)
    cx = _conv.Context(G)
    sizes = [(nnode, 1), (nbody, 1), (nnode, 3), (nnode, 1), (nbody, 1), (nbody, 1), (1, 1)] + [(count, 1)] * 4
    reads = BINDING.reads if count else BINDING.reads[:2]
    writes = BINDING.writes if count else BINDING.writes[4:]
    integers = ('active', 'body_fixed', 'body_id')
    for name, size in zip(reads, sizes[:len(reads)], strict=True):
        cx.fields[name] = cx.temp(*size, nl.int32 if name in integers else nl.float32)
    emit(cx, nodes, coefficients)
    outputs = tuple(cx.fields[name].slot for name in writes)
    shapes, dtypes, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    cx.instructions['DMA'] = len(reads) + len(outputs)

    @nki.jit
    def kernel(temperature, body_temperature, current=None, nodal_capacity=None, body_capacity=None, body_fixed=None,
               dt=None, body_id=None, resistance=None, area_fraction=None, active=None):
        args = (temperature, body_temperature, current, nodal_capacity, body_capacity, body_fixed, dt, body_id,
                resistance, area_fraction, active)
        slots = [nl.ndarray(shape, dtypes[index], buffer=nl.sbuf) for index, shape in enumerate(shapes)]
        for index in range(len(reads)):
            nisa.dma_copy(dst=slots[index], src=args[index])
        _conv.execute_ops(slots, ops)
        results = []
        for index in outputs:
            result = nl.ndarray(shapes[index], nl.float32, buffer=nl.shared_hbm)
            nisa.dma_copy(dst=result, src=slots[index])
            results.append(result)
        return tuple(results)

    types = tuple(np.int32 if name in integers else np.float32 for name in reads)
    return HeatKernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions, cx.slot_bytes,
                      kernel, shapes[:len(reads)], types, reads, writes)


def fem_rigid_heat(reference, tets, current, temperature, nodal_capacity, body_temperature, body_capacity,
                   face_id, weights, body_id, resistance, dt, *, area_fraction=1, active=True, body_fixed=False, G=1):
    kernel = build(reference, tets, face_id, weights, body_temperature.shape[1], G)
    return kernel.run(current, temperature, nodal_capacity, body_temperature, body_capacity, body_id, resistance, dt,
                      area_fraction=area_fraction, active=active, body_fixed=body_fixed)
