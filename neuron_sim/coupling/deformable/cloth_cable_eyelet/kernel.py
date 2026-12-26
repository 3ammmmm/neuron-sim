"""Ordered sliding eyelets. Only triangle indices, sizes and sweep count are static."""

from typing import NamedTuple

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.runtime import conv as _conv
from neuron_sim.cable.core.cable_axial_force.kernel import _unit_and_length
from neuron_sim.primitives.prim_recip import emit_div
from neuron_sim.types import Binding, make_data_class


class EyeletSide(NamedTuple):
    point_position: np.ndarray
    point_force: np.ndarray
    node_force: np.ndarray
    reaction: np.ndarray


class ClothCableEyelet(NamedTuple):
    coordinate: np.ndarray
    slip: np.ndarray
    segment: np.ndarray
    fraction: np.ndarray
    side_length: np.ndarray
    available: np.ndarray
    tension: np.ndarray
    cloth: EyeletSide
    cable: EyeletSide


_SIDES = ('cloth', 'cable')
_MASKS = ('cloth_fixed', 'cable_fixed', 'active')
BINDING = Binding('cloth_cable_eyelet',
                  ('cloth_position', 'cable_position', 'weights', 'rest_length', 'coordinate', 'stiffness',
                   'max_slip', *_MASKS),
                  (*ClothCableEyelet._fields[:7],
                   *(f'{side}_{name}' for side in _SIDES for name in EyeletSide._fields)))
_Data = make_data_class(BINDING.reads + BINDING.writes[1:])


def _weighted(cx, vector, weight):
    result = cx.temp(*vector.shape)
    for col in range(3):
        cx.issue('mul', result.cols(col), vector.cols(col), weight)
    return result


def _masked(cx, values, mask):
    result = cx.binary('fill', values, 0.)
    for col in range(values.shape[1]):
        cx.issue('copy_if', result.cols(col), values.cols(col), mask)
    return result


def _spans(cx, values, start, end, active):
    """Incoming spans in ring slots, followed by the span to the cable end."""
    count, width = values.shape
    path = cx.temp(count + 2, width)
    cx.issue('copy', path.rows(0, 1), start)
    for index in range(count):
        point = path.rows(index + 1, 1)
        cx.issue('copy', point, path.rows(index, 1))
        for col in range(width):
            cx.issue('copy_if', point.cols(col), values.rows(index, 1).cols(col), active.rows(index, 1))
    cx.issue('copy', path.rows(count + 1, 1), end)
    delta = cx.binary('sub', path.rows(1, count + 1), path.rows(0, count + 1))
    cx.release(path)
    return delta


def _right(cx, values, end, active):
    """Nearest active successor, excluding the ring itself."""
    count, width = active.shape[0], values.shape[1]
    result = cx.temp(count, width)
    cx.issue('copy', result.rows(count - 1, 1), end)
    for index in reversed(range(1, count)):
        target = result.rows(index - 1, 1)
        cx.issue('copy', target, result.rows(index, 1))
        for col in range(width):
            cx.issue('copy_if', target.cols(col), values.rows(index, 1).cols(col), active.rows(index, 1))
    return result


def _clip(cx, value, lower, upper):
    below = cx.binary('greater', lower, value)
    result = cx.select(below, lower, value)
    cx.issue('greater', below, result, upper)
    cx.issue('copy_if', result, upper, below)
    cx.release(below)
    return result


def _slide(cx, length, total, zero):
    fields = cx.fields
    active, initial = fields['active'], fields['coordinate']
    count = initial.shape[0]
    enabled = cx.binary('greater', fields['stiffness'], zero)
    limit = cx.binary('fill', initial, 0.)
    for index in range(count):
        cx.issue('copy_if', limit.rows(index, 1), fields['max_slip'].rows(index, 1), enabled)
    lower = cx.binary('sub', initial, limit)
    upper = cx.binary('add', initial, limit)
    current = cx.binary('copy', initial)
    outgoing = _right(cx, length, length.rows(count, 1), active)
    begin = len(cx.ops)
    successor = _right(cx, current, total, active)
    left = cx.binary('copy', zero)
    for index in range(count):
        right = successor.rows(index, 1)
        low = cx.binary('add', left, length.rows(index, 1))
        high = cx.binary('sub', right, outgoing.rows(index, 1))
        target = _clip(cx, initial.rows(index, 1), low, high)
        taut = cx.binary('greater', low, high)
        cx.issue('add', low, low, high)
        cx.issue('scale', low, low, .5)
        cx.issue('copy_if', target, low, taut)
        travel = _clip(cx, target, lower.rows(index, 1), upper.rows(index, 1))
        ordered = _clip(cx, travel, left, right)
        cx.issue('copy', current.rows(index, 1), ordered)
        cx.issue('copy_if', left, ordered, active.rows(index, 1))
        for tile in (low, high, target, taut, travel, ordered):
            cx.release(tile)
    finish = len(cx.ops)
    fields['coordinate'] = _masked(cx, current, active)
    fields['slip'] = _masked(cx, cx.binary('sub', current, initial), active)
    return begin, finish


def _locate(cx, knots):
    fields = cx.fields
    current, active = fields['coordinate'], fields['active']
    ones = cx.binary('fill', current, 1.)
    start = cx.binary('fill', current, 0.)
    index = cx.binary('fill', current, 0.)
    end = cx.binary('mul_rows', ones, knots.rows(1, 1))
    passed = [ones]
    for edge in range(1, knots.shape[0] - 1):
        before = cx.binary('greater', end, current)
        crossed = cx.binary('sub', ones, before)
        passed.append(crossed)
        cx.issue('add', index, index, crossed)
        cx.issue('copy_if', start, end, crossed)
        bound = cx.binary('mul_rows', ones, knots.rows(edge + 1, 1))
        cx.issue('copy_if', end, bound, crossed)
        cx.release(before)
        cx.release(bound)
    fraction = emit_div(cx, cx.binary('sub', current, start), cx.binary('sub', end, start))
    at_end = cx.binary('le', cx.binary('sub', end, current), 0.)
    cx.issue('copy_if', fraction, ones, at_end)
    fields['fraction'] = fraction
    segment = cx.temp(*index.shape, nl.int32)
    cx.issue('copy', segment, index)
    fields['segment'] = segment
    complement = cx.binary('sub', ones, fraction)
    passed.append(cx.binary('fill', current, 0.))
    cable = fields['cable_position']
    point = cx.binary('fill', fields['cloth_point_position'], 0.)
    nodes = cx.binary('fill', cable, 0.)
    for edge in range(len(passed) - 1):
        selected = cx.binary('sub', passed[edge], passed[edge + 1])
        for node, basis in ((edge, complement), (edge + 1, fraction)):
            weight = cx.binary('mul', selected, basis)
            load = _weighted(cx, fields['cable_point_force'], weight)
            for col in range(3):
                term = cx.binary('mul_rows', weight, cable.rows(node, 1).cols(col))
                cx.issue('add', point.cols(col), point.cols(col), term)
                cx.release(term)
            for ring in range(current.shape[0]):
                dest = nodes.rows(node, 1)
                cx.issue('add', dest, dest, load.rows(ring, 1))
            cx.release(load)
            cx.release(weight)
        cx.release(selected)
    fields.update(cable_point_position=_masked(cx, point, active), cable_node_force=nodes)


def emit(cx, faces):
    fields = cx.fields
    count = len(faces)
    cloth, cable, active = fields['cloth_position'], fields['cable_position'], fields['active']
    knots = cx.temp(cable.shape[0], 1)
    zero = knots.rows(0, 1)
    cx.issue('fill', zero, zero, 0.)
    for edge in range(cable.shape[0] - 1):
        cx.issue('add', knots.rows(edge + 1, 1), knots.rows(edge, 1), fields['rest_length'].rows(edge, 1))
    total = knots.rows(cable.shape[0] - 1, 1)
    point = cx.binary('fill', fields['weights'], 0.)
    corners = tuple(zip(*faces, strict=True))
    for col, indices in enumerate(corners):
        vertex = _conv.gather_static(cx, cloth, indices)
        term = _weighted(cx, vertex, fields['weights'].cols(col))
        cx.issue('add', point, point, term)
        cx.release(vertex)
        cx.release(term)
    fields['cloth_point_position'] = _masked(cx, point, active)
    tangent = _spans(cx, point, cable.rows(0, 1), cable.rows(cable.shape[0] - 1, 1), active)
    length, valid = _unit_and_length(cx, tangent)
    cx.release(valid)
    loop = _slide(cx, length, total, zero)
    available = _spans(cx, fields['coordinate'], zero, total, active)
    extension = cx.binary('sub', length, available)
    positive = cx.binary('ge', extension, 0.)
    tension = cx.binary('mul_rows', cx.select(positive, extension, 0.), fields['stiffness'])
    pull = _weighted(cx, tangent, tension)
    for name, spans in (('side_length', length), ('available', available), ('tension', tension), ('pull', pull)):
        outgoing = _right(cx, spans, spans.rows(count, 1), active)
        incoming = spans.rows(0, count)
        if name == 'pull':
            force = _masked(cx, cx.binary('sub', outgoing, incoming), active)
            fields.update(cloth_point_force=force, cable_point_force=cx.binary('neg', force))
        else:
            sides = cx.temp(count, 2)
            cx.issue('copy', sides.cols(0), incoming)
            cx.issue('copy', sides.cols(1), outgoing)
            fields[name] = _masked(cx, sides, active)
    nodes = cx.binary('fill', cloth, 0.)
    for ring, face in enumerate(faces):
        for col, node in enumerate(face):
            term = _weighted(cx, force.rows(ring, 1), fields['weights'].rows(ring, 1).cols(col))
            dest = nodes.rows(node, 1)
            cx.issue('add', dest, dest, term)
            cx.release(term)
    fields['cloth_node_force'] = nodes
    _locate(cx, knots)
    for side in _SIDES:
        opposite = cx.binary('neg', fields[side + '_node_force'])
        fields[side + '_reaction'] = _masked(cx, opposite, fields[side + '_fixed'])
    return loop


def build(ncloth, ncable, faces, iterations=32, G=1):
    faces = np.asarray(faces)
    if faces.ndim != 2 or faces.shape[1] != 3 or faces.dtype.kind not in 'iu':
        raise ValueError('expected integer triangles')
    faces = tuple(tuple(map(int, face)) for face in faces)
    if ncable < 2 or ncloth < 0 or any(len(set(face)) != 3 or min(face) < 0 or max(face) >= ncloth for face in faces):
        raise ValueError('invalid eyelet topology')
    if not isinstance(iterations, (int, np.integer)) or isinstance(iterations, bool) or iterations < 1:
        raise ValueError('expected positive sweep count')
    count = len(faces)
    sweeps = int(iterations) if count > 1 else 1
    cx = _conv.Context(G)
    sizes = ((ncloth, 3), (ncable, 3), (count, 3), (ncable - 1, 1), (count, 1), (1, 1), (count, 1),
             (ncloth, 1), (ncable, 1), (count, 1))
    if count:
        inputs, writes = BINDING.reads, BINDING.writes
        for name, size in zip(inputs, sizes, strict=True):
            cx.fields[name] = cx.temp(*size, nl.int32 if name in _MASKS else nl.float32)
        begin, finish = emit(cx, faces)
    else:
        inputs = ()
        begin = finish = 0
        for side, nodes in zip(_SIDES, (ncloth, ncable), strict=True):
            if nodes:
                for name in ('node_force', 'reaction'):
                    tile = cx.temp(nodes, 3)
                    cx.issue('fill', tile, tile, 0.)
                    cx.fields[side + '_' + name] = tile
        writes = tuple(cx.fields)
    prefix, sweep, suffix = tuple(cx.ops[:begin]), tuple(cx.ops[begin:finish]), tuple(cx.ops[finish:])
    shapes, dtypes = tuple(cx.shapes), tuple(cx.dtypes)
    outputs = tuple(cx.fields[name].slot for name in writes)
    cx.instructions['Vector'] += (sweeps - 1) * len(sweep)
    cx.instructions['DMA'] += len(inputs) + len(outputs)

    def launch(args):
        slots = [nl.ndarray(shape, dtypes[index], buffer=nl.sbuf) for index, shape in enumerate(shapes)]
        for index, source in enumerate(args):
            nisa.dma_copy(dst=slots[index], src=source)
        _conv.execute_ops(slots, prefix)

        def update(step):
            _conv.execute_ops(slots, sweep)

        if sweeps > 1:
            nl.fori_loop(0, sweeps, update, unroll=False)
        else:
            update(0)
        _conv.execute_ops(slots, suffix)
        results = []
        for index in outputs:
            result = nl.ndarray(shapes[index], dtypes[index], buffer=nl.shared_hbm)
            nisa.dma_copy(dst=result, src=slots[index])
            results.append(result)
        return tuple(results)

    @nki.jit
    def kernel(cloth_position, cable_position, weights, rest_length, coordinate, stiffness, max_slip,
               cloth_fixed, cable_fixed, active):
        return launch((cloth_position, cable_position, weights, rest_length, coordinate, stiffness, max_slip,
                       cloth_fixed, cable_fixed, active))

    @nki.jit
    def empty():
        return launch(())

    types = tuple(np.int32 if name in _MASKS else np.float32 for name in inputs)
    return _conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions, cx.slot_bytes,
                        kernel if count else empty, shapes[:len(inputs)], types, inputs, writes)


def prepare(cloth_position, cable_position, faces, weights, rest_length, coordinate, stiffness, *,
            max_slip=np.inf, cloth_fixed=False, cable_fixed=False, active=True):
    """Pack eyelet inputs for Kernel.batches; masks are runtime boolean fields."""
    nenv, count = len(cloth_position), len(faces)
    for position in (cloth_position, cable_position):
        if position.dtype != np.float32:
            raise TypeError('expected float32 positions')
        if position.ndim != 3 or position.shape[2] != 3 or len(position) != nenv or not np.isfinite(position).all():
            raise ValueError('expected finite (env, node, 3) positions')
    shape = (nenv, count)

    def real(value, axes):
        return np.broadcast_to(np.asarray(value, np.float32), axes)

    def mask(value, axes):
        result = np.broadcast_to(value, axes)
        if result.dtype != np.bool_:
            raise TypeError('expected boolean masks')
        return result

    rest = np.asarray(rest_length, np.float32)
    if rest.shape != (cable_position.shape[1] - 1,) or not rest.size:
        raise ValueError('expected one rest length per cable segment')
    total = np.float32(0)
    for size in rest:
        if not total < total + size < np.inf:
            raise ValueError('expected strictly increasing finite material knots')
        total += size
    initial, limit, spring = real(coordinate, shape), real(max_slip, shape), real(stiffness, (nenv, 1))
    bary = real(weights, (*shape, 3))
    enabled = mask(active, shape)
    if not ((spring >= 0) & (spring < np.inf)).all() or not (limit >= 0).all():
        raise ValueError('invalid stiffness or travel limit')
    if not ((bary >= 0) & (bary <= 1)).all() or (abs(bary.sum(-1) - 1) > 3 * np.finfo(np.float32).eps).any():
        raise ValueError('expected barycentric weights')
    for row, valid in zip(initial, enabled, strict=True):
        ordered = row[valid]
        if not ((ordered >= 0) & (ordered <= total)).all() or (ordered[1:] < ordered[:-1]).any():
            raise ValueError('expected ordered active coordinates on cable')
    arrays = dict(cloth_position=cloth_position, cable_position=cable_position, weights=bary,
                  rest_length=real(rest, (nenv, len(rest))), coordinate=initial, stiffness=spring, max_slip=limit,
                  cloth_fixed=mask(cloth_fixed, cloth_position.shape[:2]),
                  cable_fixed=mask(cable_fixed, cable_position.shape[:2]), active=enabled)
    arrays.update(slip=np.empty(shape, np.float32), segment=np.empty(shape, np.int32),
                  fraction=np.empty(shape, np.float32))
    for name in ('side_length', 'available', 'tension'):
        arrays[name] = np.empty((*shape, 2), np.float32)
    for side in _SIDES:
        for name in EyeletSide._fields:
            axes = (*shape, 3) if name.startswith('point') else arrays[side + '_position'].shape
            arrays[side + '_' + name] = np.empty(axes, np.float32)
    return _Data(nenv, np.float32, **arrays)


def result(data):
    sides = [EyeletSide(*(getattr(data, side + '_' + name) for name in EyeletSide._fields)) for side in _SIDES]
    return ClothCableEyelet(*(getattr(data, name) for name in BINDING.writes[:7]), *sides)


def cloth_cable_eyelet(cloth_position, cable_position, faces, weights, rest_length, coordinate, stiffness, *,
                       max_slip=np.inf, cloth_fixed=False, cable_fixed=False, iterations=32, active=True, G=1):
    """Run one float32 frame; omitted rings have zero output and do not split spans."""
    data = prepare(cloth_position, cable_position, faces, weights, rest_length, coordinate, stiffness,
                   max_slip=max_slip, cloth_fixed=cloth_fixed, cable_fixed=cable_fixed, active=active)
    kernel = build(cloth_position.shape[1], cable_position.shape[1], faces, iterations, G)
    return result(kernel.simulate(data))
