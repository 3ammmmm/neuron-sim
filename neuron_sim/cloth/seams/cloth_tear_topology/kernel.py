"""Resident corner-label propagation and transactional cloth cuts."""

from dataclasses import dataclass, field

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.runtime import conv as _conv
from neuron_sim.primitives.prim_recip import emit_div
from neuron_sim.types import Binding, make_data_class

_STATE = ('count', 'position', 'velocity', 'mass', 'fixed', 'faces', 'boundary', 'hinges', 'active',
          'rest_angle', 'seam_active')
_REAL = ('position', 'velocity', 'mass', 'reference_area', 'rest_angle')
BINDING = Binding('cloth_tear_topology',
                  ('count', 'position', 'velocity', 'mass', 'fixed', 'faces', 'boundary', 'reference_area',
                   'hinges', 'active', 'rest_angle', 'release', 'seam_active', 'seam_release'), (*_STATE, 'accepted'))
_Data = make_data_class((*BINDING.reads, 'accepted'))


@dataclass(frozen=True)
class Layout:
    capacity: int
    triangles: int
    sides: tuple
    seams: int
    kernels: dict = field(default_factory=dict, compare=False, repr=False)

    def cache(self, key, factory):
        if key not in self.kernels:
            self.kernels[key] = factory()
        return self.kernels[key]


def bind(state, release=False, seam_release=False):
    if any(getattr(state, name).dtype != np.float32 for name in _REAL):
        raise TypeError('expected float32 cloth')
    cuts = np.broadcast_to(release, state.active.shape)
    seams = np.broadcast_to(seam_release, state.seam_active.shape)
    if cuts.dtype != bool or seams.dtype != bool:
        raise TypeError('expected boolean events')
    sides = tuple(tuple(map(int, pair.flat)) for pair in state.sides)
    layout = Layout(state.mass.shape[1], state.faces.shape[1], sides, seams.shape[1])
    envs = len(state.count)
    return layout, _Data(envs, np.float32, **{name: getattr(state, name) for name in _STATE},
                         reference_area=state.reference_area, release=cuts, seam_release=seams,
                         accepted=np.empty(envs, bool))


def _execute(slots, ops):
    for instruction in ops:
        kind, dest, left, right = instruction
        dst = _conv._view(slots, dest)
        src = _conv._view(slots, left)
        groups, rows, width = dst.shape[1:]
        if kind == 'indices':
            nisa.iota(dst=dst, pattern=[[0, groups], [1, rows], [0, 1]])
        elif kind == 'across':
            nisa.tensor_copy(dst=dst, src=src.permute((0, 1, 3, 2)).broadcast(2, rows), engine=nisa.vector_engine)
        elif kind == 'expand':
            nisa.tensor_copy(dst=dst, src=src.broadcast(2, rows), engine=nisa.vector_engine)
        elif kind == 'repeat':
            repeated = src.broadcast(3, 3)
            nisa.tensor_copy(dst=slots[dest[0]].reshape(repeated.shape), src=repeated, engine=nisa.vector_engine)
        elif kind == 'total':
            nisa.tensor_reduce(dst=dst, data=src.permute((0, 1, 3, 2)), op=nl.add, axis=(3,), engine=nisa.vector_engine)
        elif kind == 'is_node':
            nisa.tensor_scalar(dst=dst, data=src, op0=nl.equal, operand0=right, engine=nisa.vector_engine)
        elif kind in ('same', 'after', 'minimum'):
            other = _conv._view(slots, right)
            func = nl.equal if kind == 'same' else (nl.greater if kind == 'after' else nl.minimum)
            nisa.tensor_tensor(dst=dst, data1=src.broadcast(3, width), data2=other, op=func, engine=nisa.vector_engine)
        elif kind == 'commit':
            mask = _conv._view(slots, right).view(nl.uint32)
            if src.shape[2] == 1:
                src = src.broadcast(2, rows)
            if mask.shape[2] == 1:
                mask = mask.broadcast(2, rows)
            if width > 1:
                mask = mask.broadcast(3, width)
            nisa.tensor_copy_predicated(dst=dst, src=src, predicate=mask)
        else:
            _conv.execute_ops(slots, (instruction,))


def _issue(cx, kind, dst, src, other=None):
    cx.ops.append((kind, dst.ref(), src.ref(), other.ref() if isinstance(other, _conv.Tile) else other))
    cx.instructions['GpSimd' if kind == 'indices' else 'Vector'] += 1
    return dst


def _across(cx, vector, rows):
    return _issue(cx, 'across', cx.temp(rows, vector.shape[0]), vector)


def _pairs(cx, kind, left, right):
    matrix = _across(cx, right, left.shape[0])
    return _issue(cx, kind, matrix, left, matrix)


def _reduce(cx, matrix, op='sum_cols'):
    result = cx.temp(matrix.shape[0], 1)
    cx.issue(op, result, matrix)
    return result


def _weighted(cx, mask, vector):
    matrix = _across(cx, vector, mask.shape[0])
    cx.issue('mul', matrix, matrix, mask)
    result = _reduce(cx, matrix)
    cx.release(matrix)
    return result


def _corner(face, start, offset=0):
    return 3 * face + (start + offset) % 3


def _labels(cx, layout, indices, live):
    """A fan path visits at most one corner of each triangle."""
    size = indices.shape[0]
    penalty = cx.temp(size, size)
    cx.issue('fill', penalty, penalty, float(size))
    blocked = cx.binary('lt', live, .5)
    cx.issue('scale', blocked, blocked, float(size))
    for edge, (left, first, right, second) in enumerate(layout.sides):
        for offset in (0, 1):
            start = _corner(left, first, offset)
            end = _corner(right, second, 1 - offset)
            cx.issue('copy', penalty.rows(start, 1).cols(end), blocked.rows(edge, 1))
            cx.issue('copy', penalty.rows(end, 1).cols(start), blocked.rows(edge, 1))
    cx.release(blocked)
    labels = cx.binary('copy', indices)
    for _ in range(layout.triangles - 1):
        neighbors = _across(cx, labels, size)
        cx.issue('add', neighbors, neighbors, penalty)
        best = _reduce(cx, neighbors, 'min_cols')
        _issue(cx, 'minimum', labels, labels, best)
        cx.release(best)
        cx.release(neighbors)
    cx.release(penalty)
    return labels


def _claims(cx, layout, live):
    """Rank extra roots by (first old incidence, first component incidence)."""
    old = cx.fields['faces']
    size = old.shape[0]
    indices = cx.temp(size, 1)
    _issue(cx, 'indices', indices, indices)
    labels = _labels(cx, layout, indices, live)
    incident = _pairs(cx, 'same', old, old)
    order = _across(cx, indices, size)
    candidates = cx.select(incident, order, float(size))
    first = _reduce(cx, candidates, 'min_cols')
    cx.release(order)
    cx.release(candidates)
    root = _issue(cx, 'same', cx.temp(size, 1), indices, labels)
    extra = cx.binary('greater', labels, first)
    claim = cx.binary('mul', root, extra)
    required = _issue(cx, 'total', cx.temp(1, 1), claim)
    count = cx.binary('add', cx.fields['count'], required)
    accepted = cx.binary('le', count, float(layout.capacity))
    key = cx.binary('scale', first, float(size))
    cx.issue('add', key, key, labels)
    preceding = _pairs(cx, 'after', key, key)
    rank = _weighted(cx, preceding, claim)
    cx.release(preceding)
    start = _issue(cx, 'expand', cx.temp(size, 1), cx.fields['count'])
    cx.issue('add', rank, rank, start)
    faces = cx.select(extra, rank, old)
    split = _weighted(cx, incident, claim)
    cx.issue('ge', split, split, 1.)
    cx.issue('mul', root, root, split)
    expanded = _issue(cx, 'repeat', cx.temp(size, 1), cx.fields['reference_area'])
    total = _weighted(cx, incident, expanded)
    cx.release(incident)
    component = _pairs(cx, 'same', labels, labels)
    weight = _weighted(cx, component, expanded)
    cx.release(component)
    return accepted, count, faces, root, emit_div(cx, weight, total)


def _nodes(cx, capacity, faces, root, shares):
    slots = cx.temp(capacity, 1)
    _issue(cx, 'indices', slots, slots)
    owns = _pairs(cx, 'same', slots, faces)
    roots = _across(cx, root, capacity)
    cx.issue('mul', owns, owns, roots)
    cx.release(roots)
    changed = _reduce(cx, owns)
    source = _weighted(cx, owns, cx.fields['faces'])
    fraction = _weighted(cx, owns, shares)
    cx.release(owns)
    result = {name: cx.binary('copy', cx.fields[name]) for name in ('mass', 'fixed', 'position', 'velocity')}
    for node in range(capacity):
        match = _issue(cx, 'is_node', cx.temp(capacity, 1), source, float(node))
        cx.issue('mul', match, match, changed)
        for name, dst in result.items():
            _issue(cx, 'commit', dst, cx.fields[name].rows(node, 1), match)
        cx.release(match)
    mass = cx.binary('mul', result['mass'], fraction)
    cx.issue('copy_if', result['mass'], mass, changed)
    return result


def emit(cx, layout):
    """Borrow resident fields and return new tiles, committing only complete environments."""
    fields = cx.fields
    borrowed = set(range(len(cx.shapes))) - cx.free
    if layout.sides:
        cuts = cx.binary('mul', fields['active'], fields['release'])
        live = cx.binary('sub', fields['active'], cuts)
        accepted, count, faces, root, shares = _claims(cx, layout, live)
        result = _nodes(cx, layout.capacity, faces, root, shares)
        boundary = cx.binary('copy', fields['boundary'])
        hinges = cx.temp(len(layout.sides), 4)
        for edge, (left, first, right, second) in enumerate(layout.sides):
            corners = (_corner(left, first), _corner(left, first, 1), _corner(left, first, 2),
                       _corner(right, second, 2))
            for column, corner in enumerate(corners):
                cx.issue('copy', hinges.rows(edge, 1).cols(column), faces.rows(corner, 1))
            for corner in (corners[0], _corner(right, second)):
                side = boundary.rows(corner, 1)
                cx.issue('add', side, side, cuts.rows(edge, 1))
        valid = cx.binary('fill', hinges, 0.)
        _issue(cx, 'commit', valid, hinges, live)
        result.update(count=count, faces=faces, active=live, hinges=valid, boundary=boundary,
                      rest_angle=cx.select(live, fields['rest_angle'], 0.))
        changed = _issue(cx, 'total', cx.temp(1, 1), cuts)
        cx.issue('ge', changed, changed, 1.)
        cx.issue('mul', changed, changed, accepted)
    else:
        accepted = cx.binary('fill', fields['count'], 1.)
        result = {}
    if layout.seams:
        keep = cx.binary('lt', fields['seam_release'], .5)
        result['seam_active'] = cx.binary('mul', fields['seam_active'], keep)
    outputs = {'accepted': accepted}
    for name in _STATE:
        if name in fields:
            outputs[name] = cx.binary('copy', fields[name])
            if name in result:
                _issue(cx, 'commit', outputs[name], result[name], accepted if name == 'seam_active' else changed)
    retained = borrowed | {tile.slot for tile in outputs.values()}
    for slot, shape in enumerate(cx.shapes):
        if slot not in retained and slot not in cx.free:
            cx.release(_conv.Tile(slot, 0, shape[2], 0, shape[3]))
    return outputs


def build(m, G=1):
    return m.cache((__name__, G), lambda: _build(m, G))


def _build(layout, groups):
    cx = _conv.Context(groups)
    capacity, triangles, edges, seams = layout.capacity, layout.triangles, len(layout.sides), layout.seams
    sizes = dict(count=(1, 1), position=(capacity, 3), velocity=(capacity, 3), mass=(capacity, 1), fixed=(capacity, 1),
                 faces=(3 * triangles, 1), boundary=(3 * triangles, 1), hinges=(edges, 4), active=(edges, 1),
                 rest_angle=(edges, 1), seam_active=(seams, 1), reference_area=(triangles, 1), release=(edges, 1),
                 seam_release=(seams, 1))
    inputs = tuple(name for name in BINDING.reads if sizes[name][0])
    physical = {name: cx.temp(*sizes[name], nl.float32 if name in _REAL else nl.int32) for name in inputs}
    for name, tile in physical.items():
        cx.fields[name] = tile if name in _REAL else cx.binary('copy', tile)
    values = emit(cx, layout)
    outputs = tuple(name for name in BINDING.writes if name in values)
    indices = []
    for name in outputs:
        value = values[name]
        if name not in _REAL:
            integer = cx.temp(*value.shape, nl.int32)
            cx.issue('copy', integer, value)
            value = integer
        indices.append(value.slot)
    indices = tuple(indices)
    shapes, dtypes, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    num_inputs = len(inputs)
    cx.instructions['DMA'] = num_inputs + len(outputs)
    if cx.slot_bytes > _conv.CAPACITY:
        raise _conv.CapacityError(f'{cx.slot_bytes} bytes per partition')

    @nki.jit
    def kernel(count, position=None, velocity=None, mass=None, fixed=None, faces=None, boundary=None,
               reference_area=None, hinges=None, active=None, rest_angle=None, release=None, seam_active=None,
               seam_release=None):
        args = (count, position, velocity, mass, fixed, faces, boundary, reference_area, hinges, active, rest_angle,
                release, seam_active, seam_release)
        slots = [nl.ndarray(shapes[index], dtypes[index], buffer=nl.sbuf) for index in range(len(shapes))]
        for index in range(num_inputs):
            nisa.dma_copy(dst=slots[index], src=args[index])
        _execute(slots, ops)
        results = []
        for index in indices:
            out = nl.ndarray(shapes[index], dtypes[index], buffer=nl.shared_hbm)
            nisa.dma_copy(dst=out, src=slots[index])
            results.append(out)
        return tuple(results)

    types = tuple(np.float32 if name in _REAL else np.int32 for name in inputs)
    return _conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, groups, cx.instructions, cx.slot_bytes,
                        kernel, shapes[:num_inputs], types, inputs, outputs)


def cloth_tear_topology(state, release=False, seam_release=False, *, G=1):
    layout, data = bind(state, release, seam_release)
    result = build(layout, G).simulate(data)
    return type(state)(*(getattr(result, name) if name in _STATE else value.copy()
                         for name, value in zip(state._fields, state, strict=True))), result.accepted
