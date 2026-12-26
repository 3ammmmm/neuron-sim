"""One resident three-grid force evaluation and semi-implicit commit."""

from collections import namedtuple

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.runtime import conv as _conv
from neuron_sim.primitives.prim_rsqrt import emit_rsqrt
from neuron_sim.types import Binding, Model, Option, make_data_class

Point = namedtuple('Point', 'position velocity force')
Connection = namedtuple('Connection', 'first second tension')
Nodes = namedtuple('Nodes', 'exchange_force total_force reaction position velocity')
_GRIDS = ('fem', 'cloth', 'cable')
_PAIRS = {'axial': ('cable', 'cable'), 'fem_cable': ('fem', 'cable'),
          'cloth_cable': ('cloth', 'cable'), 'fem_cloth': ('fem', 'cloth')}
_NAMES = (*_GRIDS, *_PAIRS)
Step = namedtuple('Step', (*_PAIRS, *_GRIDS))
BINDING = Binding('fem_cloth_cable', _NAMES + tuple(name + '_fixed' for name in _GRIDS)
                  + tuple(name + '_valid' for name in _PAIRS) + ('dt',),
                  tuple(name + '_out' for name in _NAMES))
_Data = make_data_class(BINDING.reads + BINDING.writes)


def _parameter(value, shape):
    data = np.broadcast_to(np.asarray(value, np.float32), shape)
    if not np.isfinite(data).all() or (data < 0).any():
        raise ValueError('expected finite nonnegative parameters')
    return data


def _mask(value, shape):
    data = np.broadcast_to(value, shape)
    if data.dtype != np.bool_:
        raise TypeError('expected boolean mask')
    return data[..., None]


def prepare(fem, cloth, cable, segments, fem_cable, cloth_cable, dt, *, fem_cloth=None, valid=None):
    """Separate immutable topology from frame inputs. valid maps connection names to boolean rows."""
    nenv = len(fem.position)
    fields = {'dt': _parameter(dt, (nenv, 1))[..., None]}
    sizes, indices, modes = {}, {}, {}
    valid = {} if valid is None else valid
    if valid.keys() - _PAIRS.keys():
        raise ValueError('unknown connection mask')
    for name, mesh in zip(_GRIDS, (fem, cloth, cable), strict=True):
        shape = mesh.position.shape
        if len(shape) != 3 or shape[::2] != (nenv, 3) or mesh.velocity.shape != shape:
            raise ValueError('expected matching (env, node, 3) states')
        if mesh.position.dtype != np.float32 or mesh.velocity.dtype != np.float32:
            raise TypeError('expected float32 states')
        sizes[name] = shape[1]
        forces = [np.broadcast_to(np.asarray(load, np.float32), shape)
                  for load in (mesh.internal_force, mesh.external_force)]
        fields[name] = np.concatenate((mesh.position, mesh.velocity, *forces,
                                       _parameter(mesh.inv_mass, shape[:2])[..., None]), axis=2)
        fields[name + '_fixed'] = _mask(mesh.fixed, shape[:2])

    edges = np.asarray(segments.edges)
    if edges.ndim != 2 or edges.shape[1] != 2 or segments.rest_length is None:
        raise ValueError('expected cable edge pairs and rest lengths')
    for name, joint in zip(_PAIRS, (segments, fem_cable, cloth_cable, fem_cloth), strict=True):
        if name == 'axial':
            sides = ((edges[:, :1], 1), (edges[:, 1:], 1))
        elif joint is None and name == 'fem_cloth':
            sides = ((np.empty((0, 4), int), 0), (np.empty((0, 3), int), 0))
        else:
            sides = (joint.first, joint.second)
        sizes[name] = len(sides[0][0])
        shape = (nenv, sizes[name])
        weights = []
        for grid, side, (nodes, weight) in zip(_PAIRS[name], ('first', 'second'), sides, strict=True):
            nodes = np.asarray(nodes)
            widths = {'fem': (4,), 'cloth': (3,), 'cable': (1, 2)}[grid]
            if (nodes.ndim != 2 or nodes.shape[1] not in widths or len(nodes) != shape[1]
                    or nodes.dtype.kind not in 'iu'):
                raise ValueError('invalid material point topology')
            if (nodes < 0).any() or (nodes >= sizes[grid]).any():
                raise IndexError('material point outside its mesh')
            indices[name + side] = nodes.copy()
            barycentric = _parameter(weight, (*shape, nodes.shape[1]))
            if (abs(barycentric.sum(-1) - 1) > nodes.shape[1] * np.finfo(np.float32).eps).any():
                raise ValueError('expected barycentric weights')
            weights.append(barycentric)
        modes[name] = None if joint is None else joint.rest_length is not None
        params = (joint.stiffness, joint.damping, joint.rest_length if modes[name] else 0) if joint else (0, 0, 0)
        fields[name] = np.concatenate((*weights, np.stack([_parameter(item, shape) for item in params], -1)), -1)
        fields[name + '_valid'] = _mask(valid.get(name, True), shape)

    for name in _NAMES:
        if not sizes[name]:
            for key in (name, name + ('_fixed' if name in _GRIDS else '_valid')):
                fields[key] = np.zeros((nenv, 1, fields[key].shape[-1]), fields[key].dtype)
        fields[name + '_out'] = np.empty((nenv, max(1, sizes[name]), 15 if name in _GRIDS else 19), np.float32)
    return Model(Option(), sizes, indices, modes, np.float32), _Data(nenv, np.float32, **fields)


def _scale(cx, vector, factor):
    result = cx.temp(*vector.shape)
    cx.ops.append(('scale_rows', result.ref(), vector.ref(), factor.ref()))
    cx.instructions['Vector'] += 1
    return result


def _execute(slots, ops):
    for instruction in ops:
        kind, dest, left, right = instruction
        if kind == 'scale_rows':
            vector = _conv._view(slots, left)
            factor = _conv._view(slots, right).broadcast(3, vector.shape[3])
            nisa.tensor_tensor(dst=_conv._view(slots, dest), data1=vector, data2=factor,
                               op=nl.multiply, engine=nisa.vector_engine)
        else:
            _conv.execute_ops(slots, (instruction,))


def _sample(cx, state, nodes, weights, point):
    for col, ids in enumerate(nodes.T):
        values = _conv.gather_static(cx, state.cols(0, 6), ids)
        term = _scale(cx, values, weights.cols(col))
        if col == 0:
            cx.issue('copy', point, term)
        else:
            cx.issue('add', point, point, term)
        cx.release(term)
        cx.release(values)


def _scatter(cx, load, nodes, weights, force):
    terms = [_scale(cx, force, weights.cols(col)) for col in range(nodes.shape[1])]
    for row, ids in enumerate(nodes):
        for node, term in zip(ids, terms, strict=True):
            target = load.rows(int(node), 1)
            cx.issue('add', target, target, term.rows(row, 1))
    for term in terms:
        cx.release(term)


def _dot(cx, left, right):
    product = cx.binary('mul', left, right)
    result = cx.binary('add', product.cols(0), product.cols(1))
    cx.issue('add', result, result, product.cols(2))
    cx.release(product)
    return result


def _connect(cx, model, name, loads):
    fields = cx.fields
    out, params, valid = fields[name + '_out'], fields[name], fields[name + '_valid']
    sides = []
    offset = 0
    for grid, side, start in zip(_PAIRS[name], ('first', 'second'), (0, 9), strict=True):
        nodes = model.arrays[name + side]
        weights = params.cols(offset, nodes.shape[1])
        offset += nodes.shape[1]
        _sample(cx, fields[grid], nodes, weights, out.cols(start, 6))
        sides.append((loads[grid], nodes, weights, out.cols(start + 6, 3)))
    spring, damping, rest = (params.cols(offset + col) for col in range(3))
    gap = cx.binary('sub', out.cols(9, 3), out.cols(0, 3))
    relative = cx.binary('sub', out.cols(12, 3), out.cols(3, 3))
    tension = out.cols(18)
    cx.issue('fill', tension, tension, 0.)
    if model.stat[name]:
        squared = _dot(cx, gap, gap)
        safe = cx.select(cx.binary('le', squared, 0.), cx.binary('fill', squared, 1.), squared)
        inverse = emit_rsqrt(cx, safe)
        length = cx.binary('mul', squared, inverse)
        direction = _scale(cx, gap, inverse)
        extension = cx.binary('sub', length, rest)
        trial = cx.binary('add', cx.binary('mul', spring, extension),
                          cx.binary('mul', damping, _dot(cx, relative, direction)))
        positive = cx.select(cx.binary('greater', trial, tension), trial, 0.)
        pull = cx.select(cx.binary('greater', length, rest), positive, 0.)
        cx.issue('copy_if', tension, pull, valid)
        force = _scale(cx, direction, tension)
    else:
        force = cx.binary('add', _scale(cx, gap, spring), _scale(cx, relative, damping))
    first, second = out.cols(6, 3), out.cols(15, 3)
    cx.issue('fill', first, first, 0.)
    for axis in range(3):
        cx.issue('copy_if', first.cols(axis), force.cols(axis), valid)
    cx.issue('neg', second, first)
    for side in sides:
        _scatter(cx, *side)


def _advance(cx, name, axial):
    state, out = cx.fields[name], cx.fields[name + '_out']
    exchange, total, reaction, position, velocity = (out.cols(start, 3) for start in range(0, 15, 3))
    cx.issue('copy', total, exchange)
    if name == 'cable':
        cx.issue('add', total, total, axial)
    for start in (6, 9):
        cx.issue('add', total, total, state.cols(start, 3))
    mass = state.cols(12)
    fixed = cx.binary('le', mass, 0.)
    cx.issue('copy_if', fixed, cx.binary('fill', mass, 1.), cx.fields[name + '_fixed'])
    dt = cx.fields['dt']
    increment = _scale(cx, total, cx.binary('mul_rows', mass, dt))
    cx.issue('add', velocity, state.cols(3, 3), increment)
    cx.issue('fill', reaction, reaction, 0.)
    negative = cx.binary('neg', total)
    for axis in range(3):
        cx.issue('copy_if', reaction.cols(axis), negative.cols(axis), fixed)
        cx.issue('copy_if', velocity.cols(axis), state.cols(3 + axis), fixed)
        delta = cx.binary('mul_rows', velocity.cols(axis), dt)
        cx.issue('add', position.cols(axis), state.cols(axis), delta)
        cx.issue('copy_if', position.cols(axis), state.cols(axis), fixed)


def emit(cx, model):
    """Evaluate all links before committing any state; keep edge and exchange loads separate."""
    loads = {name: cx.fields[name + '_out'].cols(0, 3) for name in _GRIDS}
    axial = cx.temp(*loads['cable'].shape)
    for tile in (*loads.values(), axial):
        cx.issue('fill', tile, tile, 0.)

    def stage(function, *args):
        resident = set(range(len(cx.shapes))) - cx.free
        function(cx, *args)
        for slot in set(range(len(cx.shapes))) - resident - cx.free:
            cx.release(_conv.Tile(slot, 0, cx.shapes[slot][2], 0, cx.shapes[slot][3]))

    for name in _PAIRS:
        if model.sizes[name]:
            stage(_connect, model, name, {'cable': axial} if name == 'axial' else loads)
        else:
            empty = cx.fields[name + '_out']
            cx.issue('fill', empty, empty, 0.)
    for name in _GRIDS:
        stage(_advance, name, axial)
    cx.release(axial)


def build(model, G=1):
    return model.cache((__name__, G), lambda: _build(model, G))


def _build(model, group):
    cx = _conv.Context(group)
    for name in _NAMES:
        width = 13 if name in _GRIDS else 3 + sum(model.arrays[name + side].shape[1] for side in ('first', 'second'))
        cx.fields[name] = cx.temp(max(1, model.sizes[name]), width)
    for name, key in zip(_NAMES, BINDING.reads[7:14], strict=True):
        cx.fields[key] = cx.temp(max(1, model.sizes[name]), 1, nl.int32)
    cx.fields['dt'] = cx.temp(1, 1)
    inputs = tuple(cx.shapes)
    for name in _NAMES:
        cx.fields[name + '_out'] = cx.temp(max(1, model.sizes[name]), 15 if name in _GRIDS else 19)
    emit(cx, model)
    outputs = tuple(cx.fields[key].slot for key in BINDING.writes)
    shapes, dtypes, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    cx.instructions['DMA'] = len(inputs) + len(outputs)

    @nki.jit
    def kernel(fem, cloth, cable, edges, anchors, seams, surface, fixed_f, fixed_s, fixed_c,
               valid_e, valid_a, valid_s, valid_f, dt):
        args = (fem, cloth, cable, edges, anchors, seams, surface, fixed_f, fixed_s, fixed_c,
                valid_e, valid_a, valid_s, valid_f, dt)
        slots = [nl.ndarray(shape, dtypes[index], buffer=nl.sbuf) for index, shape in enumerate(shapes)]
        for index, source in enumerate(args):
            nisa.dma_copy(dst=slots[index], src=source)
        _execute(slots, ops)
        results = []
        for index in outputs:
            result = nl.ndarray(shapes[index], nl.float32, buffer=nl.shared_hbm)
            nisa.dma_copy(dst=result, src=slots[index])
            results.append(result)
        return tuple(results)

    types = (np.float32,) * 7 + (np.int32,) * 7 + (np.float32,)
    return _conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, group, cx.instructions,
                        cx.slot_bytes, kernel, inputs, types)


def unpack(model, data):
    def connection(name):
        if model.stat[name] is None:
            return None
        rows = getattr(data, name + '_out')[:, :model.sizes[name]]
        vectors = np.split(rows[..., :18], 6, axis=-1)
        return Connection(Point(*vectors[:3]), Point(*vectors[3:]), rows[..., 18] if model.stat[name] else None)

    def nodes(name):
        return Nodes(*np.split(getattr(data, name + '_out')[:, :model.sizes[name]], 5, axis=-1))

    return Step(*(connection(name) for name in _PAIRS), *(nodes(name) for name in _GRIDS))


def fem_cloth_cable(fem, cloth, cable, segments, fem_cable, cloth_cable, dt, *, fem_cloth=None, valid=None):
    model, data = prepare(fem, cloth, cable, segments, fem_cable, cloth_cable, dt, fem_cloth=fem_cloth, valid=valid)
    result, _ = _conv.run_segment(model, data, BINDING.segment)
    return unpack(model, result)
