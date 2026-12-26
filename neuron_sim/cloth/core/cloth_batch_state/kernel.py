"""Transactional material-space restore and dynamic endpoint adapters for cloth."""

from dataclasses import dataclass, field
from types import SimpleNamespace

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.runtime import conv as _conv
from neuron_sim.cloth.core.cloth_crease_history import kernel as cloth_crease_history
from neuron_sim.cloth.seams.cloth_seam_damage import kernel as cloth_seam_damage
from neuron_sim.cloth.seams.cloth_tear_topology.kernel import (
    Layout,
    _across,
    _corner,
    _execute,
    _issue,
    _labels,
    _pairs,
    _reduce,
    _weighted,
)
from neuron_sim.types import Binding, make_data_class

_NODE = ('position', 'velocity', 'mass', 'fixed')
_FACE = ('plastic_stretch', 'previous', 'direction', 'reversal', 'damage')
_STATE = ('count', 'node_id', *_NODE, 'face_id', 'faces', 'boundary', *_FACE, 'hinge_id', 'hinges',
          'active', 'rest_angle', 'seam_id', 'seam_edges', 'seam_active', 'seam_damage')
_REAL = ('position', 'velocity', 'mass', *_FACE, 'rest_angle', 'seam_damage')
BINDING = Binding('cloth_batch_state', ('reals', 'indices'), (*_STATE, 'accepted'))
_Data = make_data_class((*BINDING.reads, *BINDING.writes))


@dataclass(frozen=True)
class Bound:
    """Local launch cache for the immutable, registry-independent binding."""

    model: object
    kernels: dict = field(default_factory=dict, compare=False, repr=False)

    def cache(self, key, factory):
        if key not in self.kernels:
            self.kernels[key] = factory()
        return self.kernels[key]


def _release_except(cx, borrowed, *results):
    retained = borrowed | {tile.slot for tile in results if tile is not None}
    for index, shape in enumerate(cx.shapes):
        if index not in retained and index not in cx.free:
            cx.release(_conv.Tile(index, 0, shape[2], 0, shape[3]))


def _index(cx, size):
    tile = cx.temp(size, 1)
    return _issue(cx, 'indices', tile, tile)


def _match(cx, left, right):
    result = _pairs(cx, 'same', left.cols(0), right.cols(0))
    for column in range(1, left.shape[1]):
        same = _pairs(cx, 'same', left.cols(column), right.cols(column))
        cx.issue('mul', result, result, same)
        cx.release(same)
    return result


def _take(cx, match, data):
    """One-hot reads; unclaimed rows are zero, including when unused slots contain NaNs.

    Each column is copied across the rows of the match only where it holds (``take``), into one zeroed matrix:
    no second matrix of the match's shape holds the unselected copy."""
    rows = match.shape[0]
    result = cx.temp(rows, data.shape[1])
    selected = cx.temp(*match.shape)
    for column in range(data.shape[1]):
        cx.issue('fill', selected, selected, 0.)
        _issue(cx, 'take', selected, data.cols(column), match)
        cx.issue('sum_cols', result.cols(column), selected)
    cx.release(selected)
    return result


def _choose(cx, mask, yes, no):
    result = cx.binary('copy', no) if isinstance(no, _conv.Tile) else cx.binary('fill', yes, no)
    return _issue(cx, 'commit', result, yes, mask)


def _flat(cx, tile, width=1):
    rows, columns = tile.shape
    if columns == width:
        return tile
    return _issue(cx, 'reshape', cx.temp(rows * columns // width, width), tile)


def _check(cx, valid, left, right):
    same = _issue(cx, 'same', cx.temp(*left.shape), left, right)
    total = _issue(cx, 'total', cx.temp(1, 1), _reduce(cx, same))
    cx.issue('ge', total, total, float(left.shape[0] * left.shape[1]))
    cx.issue('mul', valid, valid, total)


def _prefix(cx, indices, count):
    expanded = _issue(cx, 'expand', cx.temp(*indices.shape), count)
    return cx.binary('greater', expanded, indices)


def _fans(cx, model, live):
    """Build canonical tear-topology slots, then recover both components of each fan key."""
    borrowed = set(range(len(cx.shapes))) - cx.free
    initial = model.initial
    capacity = len(initial.mass)
    size = initial.faces.size
    vertices = int(initial.count)
    slots = _index(cx, capacity)
    count = cx.binary('fill', cx.fields['selected'], float(vertices))
    if not size:
        present = _prefix(cx, slots, count)
        keys = cx.temp(capacity, 2)
        cx.issue('fill', keys, keys, -1.)
        cx.issue('copy_if', keys.cols(0), slots, present)
        return count, None, keys, present
    original = cx.fields['base_faces']
    faces = original
    if live is not None:
        sides = tuple(tuple(map(int, pair.flat)) for pair in initial.sides)
        layout = Layout(capacity, len(initial.faces), sides, len(model.seam_sides))
        corners = _index(cx, size)
        labels = _labels(cx, layout, corners, live)
        incident = _match(cx, original, original)
        order = _across(cx, corners, size)
        first = _reduce(cx, cx.select(incident, order, float(size)), 'min_cols')
        extra = cx.binary('greater', labels, first)
        root = _issue(cx, 'same', cx.temp(size, 1), labels, corners)
        claim = cx.binary('mul', root, extra)
        required = _issue(cx, 'total', cx.temp(1, 1), claim)
        cx.issue('add', count, count, required)
        key = cx.binary('scale', first, float(size))
        cx.issue('add', key, key, labels)
        rank = _weighted(cx, _pairs(cx, 'after', key, key), claim)
        cx.issue('offset', rank, rank, float(vertices))
        faces = cx.select(extra, rank, original)
    _release_except(cx, borrowed, slots, count, faces)
    present = _prefix(cx, slots, count)
    keys = cx.temp(capacity, 2)
    incidence = _match(cx, slots, faces)
    used = cx.binary('ge', _reduce(cx, incidence), 1.)
    for column, values in enumerate((original, cx.fields['face_numbers'])):
        candidates = cx.select(incidence, _across(cx, values, capacity), float(max(size, capacity)))
        minimum = _reduce(cx, candidates, 'min_cols')
        fallback = slots if column == 0 else -1.
        value = cx.select(used, minimum, fallback)
        cx.issue('copy', keys.cols(column), cx.select(present, value, -1.))
    _release_except(cx, borrowed, count, faces, keys, present)
    return count, faces, keys, present


def _references(cx, model, canonical, node, live, orders):
    if canonical is None:
        return {}
    borrowed = set(range(len(cx.shapes))) - cx.free
    faces = _take(cx, _match(cx, canonical, _index(cx, node.shape[0])), node)
    boundary = cx.binary('fill', faces, 1.)
    result = {}
    if live is not None:
        corners = []
        cuts = cx.binary('lt', live, .5)
        for edge, pair in enumerate(model.initial.sides.tolist()):
            left, right = pair
            corners.extend([_corner(*left, offset) for offset in range(3)] + [_corner(*right, 2)])
            for side in pair:
                cx.issue('copy', boundary.rows(_corner(*side), 1), cuts.rows(edge, 1))
        hinges = _flat(cx, _conv.gather_static(cx, faces, corners), 4)
        result['hinges'] = _take(cx, orders['hinge_id'], _choose(cx, live, hinges, 0.))
    if len(model.seam_sides):
        corners = [_corner(*side, offset) for pair in model.seam_sides.tolist() for side in pair for offset in (0, 1)]
        edges = _flat(cx, _conv.gather_static(cx, faces, corners), 4)
        result['seam_edges'] = _take(cx, orders['seam_id'], edges)
    for name, value in (('faces', faces), ('boundary', boundary)):
        result[name] = _take(cx, orders['face_id'], _flat(cx, value, 3))
    _release_except(cx, borrowed, *result.values())
    return result


def _verify(cx, model, data, reset=None):
    borrowed = set(range(len(cx.shapes))) - cx.free
    valid = cx.binary('fill', data['count'], 1.)
    orders = {}
    live = None
    for name in ('face_id', 'hinge_id', 'seam_id'):
        if name not in data:
            continue
        ids = data[name]
        indices = _index(cx, ids.shape[0])
        inverse = _match(cx, indices, ids)
        _check(cx, valid, _reduce(cx, inverse), cx.binary('fill', ids, 1.))
        orders[name] = _match(cx, ids, indices)
        if name == 'hinge_id':
            live = _take(cx, inverse, data['active'])
            if reset is not None:
                live = _choose(cx, reset, cx.binary('fill', live, 1.), live)
            dead = cx.binary('lt', data['active'], .5)
            _check(cx, valid, cx.select(dead, data['rest_angle'], 0.), cx.binary('fill', dead, 0.))
        if name == 'seam_id':
            active = _take(cx, inverse, data['seam_active'])
            _check(cx, valid, active, cx.binary('mul', active, cx.fields['base_seam_active']))
    count, faces, keys, present = _fans(cx, model, live)
    capacity = len(model.initial.mass)
    cx.issue('mul', valid, valid, cx.binary('le', count, float(capacity)))
    _check(cx, valid, count, data['count'])
    stored = _choose(cx, present, data['node_id'], -2.)
    matches = _match(cx, keys, stored)
    _check(cx, valid, _reduce(cx, matches), present)
    node = _weighted(cx, matches, _index(cx, capacity))
    for name, expected in _references(cx, model, faces, node, live, orders).items():
        _check(cx, valid, data[name], expected)
    _release_except(cx, borrowed, valid, *orders.values(), count, faces, keys, present, live)
    return valid, orders, count, faces, keys, present, live


def _assign(cx, old, keys, present, slots):
    """Pair unclaimed canonical and destination slots by exclusive free rank."""
    eligible = _choose(cx, present, old, -2.)
    keep = _match(cx, keys, eligible)
    before = _pairs(cx, 'after', slots, slots)
    missing = cx.binary('sub', present, _reduce(cx, keep))
    empty = cx.binary('sub', present, _reduce(cx, _match(cx, eligible, keys)))
    needed = cx.select(missing, _weighted(cx, before, missing), -1.)
    free = cx.select(empty, _weighted(cx, before, empty), -2.)
    cx.issue('add', keep, keep, _match(cx, needed, free))
    return _weighted(cx, keep, slots)


def emit(cx, model):
    borrowed = set(range(len(cx.shapes))) - cx.free
    fields = cx.fields
    target = {name: fields[name] for name in _STATE if name in fields}
    source = {name: fields['src_' + name] for name in target}
    reset = fields['reset']
    valid, orders, _, _, _, old_present, _ = _verify(cx, model, target)
    _release_except(cx, borrowed, valid, *orders.values(), old_present)
    good, _, count, faces, keys, present, live = _verify(cx, model, source, reset)
    cx.issue('copy_if', good, reset, reset)
    accepted = cx.binary('mul', valid, good)
    cx.issue('mul', accepted, accepted, fields['selected'])
    slots = _index(cx, len(model.initial.mass))
    old = _choose(cx, old_present, target['node_id'], -2.)
    node = _assign(cx, old, keys, present, slots)
    values = _references(cx, model, faces, node, live, orders)
    destination = _match(cx, slots, cx.select(present, node, -1.))
    values.update(count=count, node_id=_choose(cx, present, _take(cx, destination, keys), -1.))
    mapping = _match(cx, values['node_id'], _choose(cx, present, source['node_id'], -2.))
    for name in _NODE:
        initial = _take(cx, destination, fields['base_' + name])
        values[name] = _choose(cx, reset, initial, _take(cx, mapping, source[name]))
    for identity, names in (('face_id', _FACE), ('hinge_id', ('active', 'rest_angle')),
                            ('seam_id', ('seam_active', 'seam_damage'))):
        if identity not in orders:
            continue
        mapping = _match(cx, target[identity], source[identity])
        for name in names:
            migrated = _take(cx, mapping, source[name])
            if 'base_' + name in fields:
                initial = _take(cx, orders[identity], fields['base_' + name])
            else:
                initial = cx.binary('fill', migrated, float(name == 'active'))
            values[name] = _choose(cx, reset, initial, migrated)
    outputs = {name: _choose(cx, accepted, values[name], tile) if name in values else tile
               for name, tile in target.items()}
    _release_except(cx, borrowed, *outputs.values(), accepted)
    return dict(outputs, accepted=accepted)


def _execute_ops(slots, ops):
    for instruction in ops:
        kind, dest, left, right = instruction
        if kind == 'reshape':
            source = _conv._view(slots, left)
            nisa.tensor_copy(dst=slots[dest[0]].reshape(source.shape), src=source, engine=nisa.vector_engine)
        elif kind == 'take':
            # _take: the source column across every row of the match, written only where the match holds
            dst = _conv._view(slots, dest)
            source = _conv._view(slots, left).permute((0, 1, 3, 2)).broadcast(2, dst.shape[2])
            nisa.tensor_copy_predicated(dst=dst, src=source, predicate=_conv._view(slots, right).view(nl.uint32))
        elif kind == 'same' and left[4] - left[3] > 1:
            nisa.tensor_tensor(dst=_conv._view(slots, dest), data1=_conv._view(slots, left),
                               data2=_conv._view(slots, right), op=nl.equal, engine=nisa.vector_engine)
        else:
            _execute(slots, (instruction,))


def _program(segment, groups, specs, compute, integers):
    cx = _conv.Context(groups)
    ports = [cx.temp(sum(rows * width for rows, width, kind in specs.values() if kind == integer), 1, dtype)
             for integer, dtype in enumerate((nl.float32, nl.int32))]
    offsets = [0, 0]
    for name, (rows, width, integer) in specs.items():
        source = ports[integer].rows(offsets[integer], rows * width)
        cx.fields[name] = _issue(cx, 'reshape', cx.temp(rows, width), source)
        offsets[integer] += rows * width
    outputs = compute(cx)
    output_slots = []
    for name, value in outputs.items():
        if name in integers and cx.dtypes[value.slot] != nl.int32:
            result = cx.temp(*value.shape, nl.int32)
            cx.issue('copy', result, value)
            value = result
        output_slots.append(value.slot)
    output_slots = tuple(output_slots)
    shapes, types, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    cx.instructions['DMA'] = 2 + len(output_slots)
    if cx.slot_bytes > _conv.CAPACITY:
        raise _conv.CapacityError(f'{cx.slot_bytes} bytes per partition')

    @nki.jit
    def kernel(reals, indices):
        slots = [nl.ndarray(shapes[index], types[index], buffer=nl.sbuf) for index in range(len(shapes))]
        nisa.dma_copy(dst=slots[0], src=reals)
        nisa.dma_copy(dst=slots[1], src=indices)
        _execute_ops(slots, ops)
        results = []
        for index in output_slots:
            out = nl.ndarray(shapes[index], types[index], buffer=nl.shared_hbm)
            nisa.dma_copy(dst=out, src=slots[index])
            results.append(out)
        return tuple(results)

    return _conv.Kernel(segment, BINDING.reads, tuple(outputs), groups, cx.instructions, cx.slot_bytes,
                        kernel, shapes[:2], (np.float32, np.int32))


def _specs(model):
    base = model.initial
    if base.position.dtype != np.float32:
        raise TypeError('expected float32 cloth binding')
    nodes, faces, hinges, seams = len(base.mass), len(base.faces), len(base.active), len(base.seam_active)
    sizes = dict(count=(1, 1), node_id=(nodes, 2), position=(nodes, 3), velocity=(nodes, 3), mass=(nodes, 1),
                 fixed=(nodes, 1), face_id=(faces, 1), faces=(faces, 3), boundary=(faces, 3),
                 plastic_stretch=(faces, 2), previous=(faces, 3), direction=(faces, 3), reversal=(faces, 3),
                 damage=(faces, 3), hinge_id=(hinges, 1), hinges=(hinges, 4), active=(hinges, 1),
                 rest_angle=(hinges, 1), seam_id=(seams, 1), seam_edges=(seams, 4), seam_active=(seams, 1),
                 seam_damage=(seams, 1))
    specs = {prefix + name: (*shape, name not in _REAL) for prefix in ('', 'src_')
             for name, shape in sizes.items() if shape[0]}
    specs.update({'base_' + name: specs[name] for name in (*_NODE, 'plastic_stretch', 'rest_angle', 'seam_active')
                  if name in specs})
    if faces:
        specs.update(base_faces=(3 * faces, 1, True), face_numbers=(3 * faces, 1, True))
    specs.update(selected=(1, 1, True), reset=(1, 1, True))
    return specs


def build(m, G=1):
    if isinstance(m, Bound):
        return m.cache((__name__, G), lambda: build(m.model, G))
    return _program(BINDING.segment, G, _specs(m), lambda cx: emit(cx, m), set(BINDING.writes) - set(_REAL))


def _pack(specs, values, size):
    ports = [[], []]
    for name, (rows, width, integer) in specs.items():
        value = np.asarray(values[name])
        if value.shape[0] != size or value.size != size * rows * width:
            raise ValueError(f'incompatible {name} shape')
        if integer:
            if value.dtype.kind not in 'biu' or (value.size and (value.min() < -2**24 or value.max() > 2**24)):
                raise ValueError(f'invalid integer port {name}')
        elif value.dtype != np.float32:
            raise TypeError(f'expected float32 {name}')
        ports[integer].append(value.reshape(size, rows * width))
    return SimpleNamespace(nenv=size, reals=np.concatenate(ports[0], axis=1),
                           indices=np.concatenate(ports[1], axis=1, dtype=np.int32))


def _slots(ids, keys):
    if not isinstance(keys, np.ndarray) and any(isinstance(key, (bool, np.bool_)) for key in keys):
        raise ValueError('boolean environment ID')
    ids, keys = np.asarray(ids), np.asarray(keys)
    for vector in (ids, keys):
        if vector.ndim != 1 or (vector.size and (vector.dtype.kind not in 'iu' or vector.min() < 0)):
            raise ValueError('expected nonnegative integer environment IDs')
    lookup = {key: slot for slot, key in enumerate(ids)}
    if len(lookup) != len(ids) or any(key not in lookup for key in keys):
        raise ValueError('duplicate or unknown environment')
    return np.array([lookup[key] for key in keys], int)


def prepare(model, target, dst_ids, source=None, src_ids=None):
    """Only route environment rows. All material and slot identities remain runtime inputs."""
    if isinstance(model, Bound):
        model = model.model
    size = len(target.env_id)
    dst = _slots(target.env_id, dst_ids)
    if len(np.unique(dst)) != len(dst) or (source is None and src_ids is not None):
        raise ValueError('invalid restore request')
    values = {name: getattr(target, name) for name in _STATE}
    selected = np.zeros(size, bool)
    selected[dst] = True
    values.update(selected=selected, reset=selected if source is None else np.zeros(size, bool))
    if source is not None:
        src = _slots(source.env_id, dst_ids if src_ids is None else src_ids)
        if len(src) != len(dst):
            raise ValueError('mismatched environment counts')
    for name in _STATE:
        routed = values[name].copy()
        if source is not None:
            raw = getattr(source, name)
            if raw.shape != (len(source.env_id), *routed.shape[1:]) or raw.dtype != routed.dtype:
                raise ValueError(f'incompatible source {name}')
            routed[dst] = raw[src]
        values['src_' + name] = routed
    base = model.initial
    for name in (*_NODE, 'plastic_stretch', 'rest_angle', 'seam_active', 'faces'):
        field = getattr(base, name)
        values['base_' + name] = np.broadcast_to(field, (size, *field.shape))
    values['face_numbers'] = np.broadcast_to(np.arange(len(base.faces))[None, :, None], (size, *base.faces.shape))
    packed = _pack(_specs(model), values, size)
    return _Data(size, np.float32, reals=packed.reals, indices=packed.indices, accepted=np.zeros(size, bool),
                 **{name: values[name] for name in _STATE})


def _run(program, data, launch):
    chunks = {name: [] for name in program.writes}
    for args in program.batches(data):
        outputs = program.simulate_batch(*args) if launch is None else launch(program, *args)
        for name, output in zip(program.writes, outputs, strict=True):
            chunks[name].append(output.reshape(-1, *output.shape[2:]))
    return {name: np.concatenate(parts)[:data.nenv] for name, parts in chunks.items()}


def _unpack(batch, values):
    fields = dict(batch._asdict())
    for name, original in fields.items():
        if name not in values:
            fields[name] = original.copy()
        else:
            fields[name] = values[name].reshape(original.shape).astype(original.dtype)
    return type(batch)(**fields)


def restore(model, target, dst_ids, source=None, src_ids=None, *, program=None, launch=None):
    """Return a private snapshot and a per-environment commit mask (false also for unselected rows)."""
    data = prepare(model, target, dst_ids, source, src_ids)
    if not data.nenv:
        return _unpack(target, {}), np.zeros(0, bool)
    if program is None and launch is None:
        bound = model if isinstance(model, Bound) else Bound(model)
        result, _ = _conv.run_segment(bound, data, BINDING.segment)
        return _unpack(target, {name: getattr(result, name) for name in _STATE}), result.accepted
    values = _run(build(model) if program is None else program, data, launch)
    return _unpack(target, values), values['accepted'].reshape(-1).astype(bool)


_CREASE = ('yield_min', 'yield_max', 'stiffness', 'damping')
_SEAM = ('coordinate', 'stiffness', 'damping', 'strength', 'rate', 'dt', 'rest_gap')


def _load_specs(model):
    specs = _specs(model)
    names = ('position', 'velocity', 'fixed', 'hinge_id', 'hinges', 'active', 'rest_angle',
             'seam_id', 'seam_edges', 'seam_active', 'seam_damage')
    inputs = {name: specs[name] for name in names if name in specs}
    for group, params in (('hinge', _CREASE), ('seam', _SEAM)):
        if group + '_id' in inputs:
            rows = inputs[group + '_id'][0]
            for name in params:
                inputs[group + '_' + name] = (rows, {'coordinate': 2, 'rest_gap': 3}.get(name, 1), False)
    return inputs


def _emit_loads(cx):
    """Lift dynamic endpoints to private virtual nodes for crease history and seam damage, then scatter back."""
    state = cx.fields
    result = {}
    nodes = _index(cx, state['position'].shape[0])
    for group, params, references in (('hinge', _CREASE, 'hinges'), ('seam', _SEAM, 'seam_edges')):
        if references not in state:
            continue
        ids = state[group + '_id']
        rows = ids.shape[0]
        order = _match(cx, ids, _index(cx, rows))
        endpoints = _flat(cx, state[references])
        gather = _match(cx, endpoints, nodes)
        scatter = _match(cx, nodes, endpoints)
        cx.fields = {name: _take(cx, order, state[group + '_' + name]) for name in params}
        for name in ('position', 'velocity'):
            cx.fields[name] = _take(cx, gather, state[name])
        virtual = np.arange(4 * rows).reshape(rows, 4)
        if group == 'hinge':
            cx.fields.update(fixed=_take(cx, gather, state['fixed']), active=state['active'],
                             rest_angle=state['rest_angle'])
            cloth_crease_history.emit(cx, virtual)
            outputs = {name: cx.fields[name] for name in cloth_crease_history.BINDING.writes}
            outputs['reaction'] = _take(cx, scatter, outputs['reaction'])
        else:
            cx.fields.update(active=state['seam_active'], damage=state['seam_damage'],
                             reset=cx.binary('fill', ids, 0.))
            tiles = cloth_seam_damage.emit(cx, virtual.reshape(rows, 2, 2))
            outputs = dict(zip(cloth_seam_damage.BINDING.writes, tiles, strict=True))
            failed = cx.binary('copy', outputs['failed'])
            result['seam_active'] = cx.binary('mul', state['seam_active'], cx.binary('lt', failed, .5))
        outputs['node_force'] = _take(cx, scatter, outputs['node_force'])
        result.update({group + '_' + name: value for name, value in outputs.items()})
    if not result:
        result['empty_force'] = cx.binary('fill', state['position'], 0.)
    cx.fields = state
    return result


def build_loads(m, G=1):
    if isinstance(m, Bound):
        return m.cache((__name__, 'loads', G), lambda: build_loads(m.model, G))
    return _program('cloth_batch_loads', G, _load_specs(m), _emit_loads, {'hinge_valid', 'seam_failed', 'seam_active'})


def loads(model, data, *, crease, seam, program=None, launch=None):
    """Advance one frame of a validated batch with shared, material-ordered parameters."""
    size = len(data.env_id)
    if not size:
        raise ValueError('loads require at least one environment')
    if program is None:
        program = build_loads(model)
    if isinstance(model, Bound):
        model = model.model
    specs = _load_specs(model)
    values = data._asdict()
    for group, params, material in (('hinge', _CREASE, crease), ('seam', _SEAM, seam)):
        for name in params:
            port = group + '_' + name
            if port in specs:
                rows, width, _ = specs[port]
                if name == 'coordinate':
                    value = model.coordinate
                elif name == 'rest_gap' or (group == 'hinge' and name in ('stiffness', 'damping')):
                    value = material.get(name, float(name == 'stiffness'))
                else:
                    value = material[name]
                shape = (size, rows, width) if width > 1 else (size, rows)
                values[port] = np.broadcast_to(np.asarray(value, np.float32), shape)
    physical = _pack(specs, values, size)
    raw = _run(program, physical, launch)
    updates = {}

    def read(group, name):
        rows = getattr(data, group + '_id').shape[1]
        tail = {'force': (rows, 4, 3), 'node_force': data.position.shape[1:], 'reaction': data.position.shape[1:],
                'trial_force': (rows, 2, 3), 'point_force': (rows, 2, 3)}.get(name, (rows,))
        dtype = bool if name in ('failed', 'valid') else np.float32
        key = group + '_' + name
        if key in raw:
            return raw[key].reshape(size, *tail).astype(dtype)
        if rows:
            raise KeyError(key)
        if name in ('node_force', 'reaction') and 'empty_force' in raw:
            return raw['empty_force'].reshape(size, *tail).copy()
        return np.zeros((size, *tail), dtype)

    bend = cloth_crease_history.ClothCreaseHistory(*(read('hinge', name)
                                                   for name in cloth_crease_history.BINDING.writes))
    pair = cloth_seam_damage.ClothSeamDamage(*(read('seam', name) for name in cloth_seam_damage.BINDING.writes))
    updates.update(rest_angle=bend.rest_angle, seam_damage=pair.damage)
    if 'seam_active' in raw:
        updates['seam_active'] = raw['seam_active']
    return _unpack(data, updates), bend, pair
