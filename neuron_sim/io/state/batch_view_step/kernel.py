"""Publish immutable versioned rows, then gather Cartesian requests by indirect DMA."""

from dataclasses import dataclass
from math import prod

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.runtime.layout_contact import make_contact_layout
from neuron_sim.runtime import conv as _conv
from neuron_sim.io.state.view_snapshot_publish.kernel import _execute, _unpack, _words
from neuron_sim.io.state.batch_view_step.static import BINDING, BODY_FIELDS, CONTACT_FIELDS, STATE_AXES
from neuron_sim.types import JointType, make_data_class

_State = make_data_class(BINDING.reads)
_IDS = CONTACT_FIELDS[:2]
_REAL = tuple(name for name in BINDING.reads if name not in _IDS)
_JOINTS = ('qpos', 'qvel')
_COUNT = len(BINDING.reads)


def _layout(model, slots):
    sizes = dict(nq=model.nq, nv=model.nv, body=model.nbody, slot=slots)
    return {name: tuple(sizes.get(axis, axis) for axis in axes[1:]) for name, axes in STATE_AXES.items()}


def _width(model, name, joint):
    kind = JointType(model.jnt_type[joint])
    if kind == JointType.FREE:
        return 7 if name == 'qpos' else 6
    if kind == JointType.BALL:
        return 4 if name == 'qpos' else 3
    return 1


def _vector(cx, op, dst, src, mask=None):
    cx.ops.append((op, dst.ref(), src.ref(), None if mask is None else mask.ref()))
    cx.instructions['Vector'] += 1


def _newer(cx, left, right):
    higher = cx.binary('greater', left, right)
    changed = cx.binary('add', higher, cx.binary('greater', right, left))
    result = cx.binary('copy', higher.cols(0))
    for digit in range(1, 4):
        cx.issue('copy_if', result, higher.cols(digit), changed.cols(digit))
    return result


def emit(cx, values, ids, tags, versions, old, history):
    """One decision for all fields, including raw inactive contact slots."""
    expected = cx.temp(_COUNT, 8, nl.int32)
    _vector(cx, 'expand', expected, tags.cols(0, 8))
    equal = cx.temp(_COUNT, 8)
    _vector(cx, 'equal', equal, expected, versions)
    coherent = cx.temp(_COUNT, 1)
    cx.issue('min_cols', coherent, equal)
    generation, frame = tags.cols(0, 4), tags.cols(4, 4)
    reset = _newer(cx, generation, history.cols(0, 4))
    stale = _newer(cx, history.cols(0, 4), generation)
    commit = _newer(cx, frame, history.cols(4, 4))
    cx.issue('copy_if', commit, reset, reset)
    for condition in (cx.binary('lt', stale, 1), cx.binary('ge', frame.cols(3), 0), tags.cols(8),
                      *(coherent.rows(index, 1) for index in range(_COUNT))):
        cx.issue('mul', commit, commit, condition)
    keep = cx.binary('lt', reset, 1)
    header = cx.temp(1, history.shape[1], nl.int32)
    cx.issue('fill', header, header, -1)
    cx.issue('fill', header.cols(4, 3), header.cols(4, 3), 65535)
    _vector(cx, 'masked', header, history, keep)
    _vector(cx, 'masked', header.cols(0, 4), generation, reset)
    _vector(cx, 'masked', header.cols(0, 8), tags.cols(0, 8), commit)
    cx.issue('ge', header.cols(8), header.cols(7), 0)
    cx.issue('copy', header.cols(9), commit)
    _vector(cx, 'masked', header.cols(10, ids.shape[1]), ids, commit)
    result = cx.temp(*values.shape)
    cx.issue('fill', result, result, 0.)
    _vector(cx, 'masked', result, old, keep)
    _vector(cx, 'masked', result, values, commit)
    return result, header


def _columns(shapes, names, start=0):
    offsets = {}
    for name in names:
        offsets[name] = start
        start += prod(shapes[name])
    return offsets, start


def _view_shapes():
    return dict(time=(), qpos=(7,), qvel=(6,), xpos=(3,), xquat=(4,), cvel=(6,), contact_dist=(),
                contact_includemargin=(), contact_pos=(3,), contact_frame=(3, 3), contact_cand=(), contact_geom=(2,))


def _gather(cx, model, shapes, requests, address, values, header):
    offsets = _columns(shapes, _REAL)[0] | _columns(shapes, _IDS, 10)[0]
    widths = _view_shapes()
    columns, size = _columns(widths, _REAL)
    result = cx.temp(1, size)
    status = cx.temp(1, 44, nl.int32)
    cx.issue('fill', result, result, 0.)
    cx.issue('fill', status, status, -1)
    cx.issue('copy', status.cols(0, 10), header.cols(0, 10))
    cx.issue('copy', result.cols(0), values.cols(0))
    ready = header.cols(8)
    match = cx.temp(1, 1)
    index = cx.temp(1, 1, nl.int32)

    def select(axis, number):
        cx.issue('fill', index, index, number)
        _vector(cx, 'equal', match, requests.cols(axis), index)
        cx.issue('mul', match, match, ready)

    for joint in range(model.njnt):
        select(0, joint)
        for name, starts, base in zip(_JOINTS, (model.jnt_qposadr, model.jnt_dofadr), (10, 17), strict=True):
            start, width = int(starts[joint]), _width(model, name, joint)
            if start < 0 or start + width > shapes[name][0]:
                raise ValueError('joint outside state')
            _vector(cx, 'masked', result.cols(columns[name], width), values.cols(offsets[name] + start, width), match)
            for component in range(width):
                cx.issue('fill', index, index, start + component)
                cx.issue('copy_if', status.cols(base + component), index, match)
    cx.issue('ge', status.cols(23, 13), status.cols(10, 13), 0)
    for body in range(model.nbody):
        select(1, body)
        for name in BODY_FIELDS:
            width = prod(widths[name])
            _vector(cx, 'masked', result.cols(columns[name], width), values.cols(offsets[name] + body * width, width),
                    match)
    candidate = cx.temp(1, 3, nl.int32)
    payload = cx.temp(1, 14)
    cx.issue('fill', candidate, candidate, -1)
    cx.issue('fill', payload, payload, 0.)
    for slot in range(shapes['contact_cand'][0]):
        select(2, slot)
        for name in CONTACT_FIELDS:
            width = prod(widths[name])
            if name in _IDS:
                target, source = candidate.cols(int(name == 'contact_geom'), width), header
            else:
                target, source = payload.cols(columns[name] - columns['contact_dist'], width), values
            _vector(cx, 'masked', target, source.cols(offsets[name] + slot * width, width), match)
    valid = cx.binary('greater', payload.cols(1), payload.cols(0))
    for condition in (cx.binary('ge', candidate, 0), cx.binary('lt', candidate.cols(1, 2), model.ngeom)):
        for component in range(condition.shape[1]):
            cx.issue('mul', valid, valid, condition.cols(component))
    _vector(cx, 'masked', result.cols(columns['contact_dist'], 14), payload, valid)
    _vector(cx, 'masked', status.cols(36, 3), candidate, valid)
    cx.issue('copy', status.cols(39), valid)
    cx.issue('copy', status.cols(40, 3), requests)
    cx.issue('copy', status.cols(43), address)
    return result, status


def build(m, G=1, *, slots=None, batches=0):
    """Default: publish one physical batch. Positive batches: gather from that many HBM batches."""
    if slots is None:
        slots = make_contact_layout(m).ncon_max
    if G != 1 or min(slots, batches) < 0:
        raise ValueError('expected G=1 and nonnegative capacities')
    return m.cache((__name__, G, slots, batches), lambda: _build(m, slots, batches))


def _build(model, slots, batches):
    cx = _conv.Context(1)
    layout = _layout(model, slots)
    width, count = _columns(layout, _REAL)[1], max(1, 3 * slots)
    values = cx.temp(1, width)
    header = cx.temp(1, count + 10, nl.int32)
    if batches:
        requests = cx.temp(1, 3, nl.int32)
        address = cx.temp(1, 1, nl.uint32)
        outputs = _gather(cx, model, layout, requests, address, values, header)
        names = ('values', 'header', 'objects', 'env_ids')
    else:
        ids = cx.temp(1, count, nl.int32)
        tags = cx.temp(1, 9, nl.int32)
        versions = cx.temp(_COUNT, 8, nl.int32)
        previous = cx.temp(1, width)
        outputs = emit(cx, values, ids, tags, versions, previous, header)
        names = ('values', 'history', 'ids', 'tags', 'versions', 'previous')
    if cx.slot_bytes > _conv.CAPACITY:
        raise _conv.CapacityError('snapshot exceeds SBUF')
    shapes, types, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    targets = tuple(tile.slot for tile in outputs)
    ports = list(shapes[:len(names)])
    if batches:
        ports[:2] = [(128 * batches, width), (128 * batches, count + 10)]
    cx.instructions['DMA'] = len(names) + 2

    @nki.jit
    def kernel(first, second, third, fourth, fifth=None, sixth=None):
        tiles = [nl.ndarray(shapes[idx], types[idx], buffer=nl.sbuf) for idx in range(len(shapes))]
        if batches:
            nisa.dma_copy(dst=tiles[2], src=third)
            nisa.dma_copy(dst=tiles[3], src=fourth)
            indices = tiles[3].reshape((128, 1))
            for idx, source in enumerate((first, second)):
                length = source.shape[1]
                pattern = [[length, 128], [1, length]]
                nisa.dma_copy(dst=tiles[idx].reshape((128, length)),
                              src=source.ap(pattern, vector_offset=indices, indirect_dim=0))
        else:
            for idx, source in enumerate((first, second, third, fourth, fifth, sixth)):
                nisa.dma_copy(dst=tiles[idx], src=source)
        _execute(tiles, ops)
        result = [nl.ndarray(shapes[idx], types[idx], buffer=nl.shared_hbm) for idx in targets]
        for idx in range(2):
            nisa.dma_copy(dst=result[idx], src=tiles[targets[idx]])
        return tuple(result)

    dtypes = tuple({nl.int32: np.int32, nl.uint32: np.uint32, nl.float32: np.float32}[kind]
                   for kind in types[:len(names)])
    return _conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, 1, cx.instructions, cx.slot_bytes,
                        kernel, tuple(ports), dtypes, names, ('values', 'metadata'))


def _launch(kernel, *args):
    return kernel.simulate_batch(*args)


def _run(kernel, launch, inputs, shared=()):
    size = len(inputs[0])
    chunks = []
    for start in range(0, max(1, size), 128):
        args = []
        for array, shape, dtype in zip(inputs, kernel.shapes[len(shared):], kernel.dtypes[len(shared):], strict=True):
            tile = np.zeros(shape, dtype)
            part = array[start:start + 128]
            if len(part):
                tile[:] = part[0].reshape(shape[1:])
                tile[:len(part)] = part.reshape(len(part), *shape[1:])
            args.append(tile)
        chunks.append(launch(kernel, *shared, *args))
    return tuple(np.concatenate(parts).reshape(len(chunks) * 128, -1) for parts in zip(*chunks, strict=True))


def _indices(values, size):
    if values is None:
        return np.arange(size)
    array = np.asarray(values)
    if array.ndim != 1 or (array.dtype.kind not in 'iu' and (array.size or isinstance(values, np.ndarray))):
        raise ValueError('expected integer ID vector')
    if not isinstance(values, np.ndarray) and any(isinstance(item, (bool, np.bool_)) for item in values):
        raise ValueError('boolean ID')
    if array.size and (array.min() < 0 or array.max() >= size):
        raise IndexError('outside logical axis')
    return array.astype(np.int64)


def _metadata(header):
    return dict(generation=_unpack(header[:, :4]), frame=_unpack(header[:, 4:8]),
                ready=header[:, 8].astype(bool), committed=header[:, 9].astype(bool))


@dataclass(frozen=True)
class StateSnapshot:
    model: object
    data: object
    generation: np.ndarray
    frame: np.ndarray
    ready: np.ndarray
    committed: np.ndarray
    _values: np.ndarray
    _header: np.ndarray
    _launch: object

    def read(self, *, env_ids=None, joint_ids=None, body_ids=None, slot_ids=None):
        slots = self.data.contact_cand.shape[1]
        rows = _indices(env_ids, self.data.nenv)
        objects = (_indices(joint_ids, self.model.njnt), _indices(body_ids, self.model.nbody),
                   _indices(slot_ids, slots))
        count = max(1, *(len(axis) for axis in objects))
        requests = np.full((len(rows), count, 3), -1, np.int32)
        for axis, ids in enumerate(objects):
            requests[:, :len(ids), axis] = ids
        addresses = np.broadcast_to(rows[:, None], (len(rows), count))
        kernel = build(self.model, slots=slots, batches=len(self._header) // 128)
        inputs = (requests.reshape(-1, 3), addresses.reshape(-1, 1))
        outputs = _run(kernel, self._launch, inputs, (self._values, self._header))
        values, status = (port[:requests.shape[0] * count].reshape(len(rows), count, port.shape[1]) for port in outputs)
        view = _metadata(status[:, 0])
        view['env_ids'] = status[:, 0, 43].astype(np.int64)
        view['time'] = values[:, 0, 0].copy()
        for axis, name in enumerate(('joint_ids', 'body_ids', 'slot_ids')):
            ids = objects[axis]
            view[name] = status[0, :len(ids), 40 + axis].astype(np.int64) if len(rows) else ids
        widths = _view_shapes()
        offsets = _columns(widths, _REAL)[0]
        joints, bodies, contacts = map(len, objects)
        for name, base in zip(_JOINTS, (10, 17), strict=True):
            width = max((_width(self.model, name, idx) for idx in objects[0]), default=0) if len(rows) else 0
            start = offsets[name]
            view[name] = values[:, :joints, start:start + width].copy()
            view[name + '_adr'] = status[:, :joints, base:base + width].astype(np.int64)
            view[name + '_valid'] = status[:, :joints, base + 13:base + 13 + width].astype(bool)
        view['body_valid'] = status[:, :bodies, 8].astype(bool)
        view['contact_valid'] = status[:, :contacts, 39].astype(bool)
        view['contact_cand'] = status[:, :contacts, 36].copy()
        view['contact_geom'] = status[:, :contacts, 37:39].copy()
        if 'geom_source' in self.model.arrays:
            # Decomposed meshes: the step stores piece ids; contacts are reported on the MJCF (source) geoms.
            from neuron_sim.contact.wiring.nonconvex_mesh import source_geoms

            view['contact_geom'] = source_geoms(self.model, view['contact_geom'])
        for name in (*BODY_FIELDS, *CONTACT_FIELDS[2:]):
            length = bodies if name in BODY_FIELDS else contacts
            start = offsets[name]
            part = values[:, :length, start:start + prod(widths[name])]
            view[name] = part.reshape(len(rows), length, *widths[name]).copy()
        return view


def batch_view_step(model, data, *, nenv, frame, ready, generation=None, field_versions=None,
                    previous=None, launch=_launch):
    """Pack stable float32 Data and explicit version ports. No writes to Sim."""
    if isinstance(nenv, bool) or not isinstance(nenv, (int, np.integer)):
        raise TypeError('integer nenv required')
    if not 0 <= nenv <= data.nenv or data.dtype != np.float32 or data.contact_cand.ndim != 2:
        raise ValueError('invalid logical batch or precision')
    slots = data.contact_cand.shape[1]
    layout = _layout(model, slots)
    for name, tail in layout.items():
        array = getattr(data, name)
        if array.shape != (data.nenv, *tail) or array.dtype != (np.int32 if name in _IDS else np.float32):
            raise ValueError(f'invalid {name} layout')
    if previous is not None and (previous.model is not model or previous.data.nenv != nenv
                                 or previous.data.contact_cand.shape[1] != slots):
        raise ValueError('snapshot identity or layout changed')

    def tag(numbers):
        array = np.asarray(numbers)
        if array.shape != (nenv,) or array.dtype.kind != 'i':
            raise ValueError('expected signed version vector')
        return _words(array)

    generation = np.zeros(nenv, np.int64) if generation is None else np.asarray(generation)
    ready = np.asarray(ready)
    stamp = np.concatenate((tag(generation), tag(frame)), axis=1)
    if ready.shape != (nenv,) or ready.dtype != bool or generation.min(initial=0) < 0:
        raise ValueError('invalid readiness or generation')
    tags = np.concatenate((stamp, ready[:, None]), axis=1)
    if field_versions is None:
        versions = np.broadcast_to(stamp[:, None], (nenv, _COUNT, 8))
    else:
        if field_versions.keys() != layout.keys():
            raise ValueError('expected one version per field')
        versions = np.stack([np.concatenate((tag(epoch), tag(number)), axis=1)
                             for epoch, number in (field_versions[name] for name in BINDING.reads)], axis=1)

    def pack(names):
        return np.concatenate([getattr(data, name)[:nenv].reshape(nenv, prod(layout[name])) for name in names], axis=1)

    values = pack(_REAL)
    ids = pack(_IDS) if slots else np.full((nenv, 1), -1, np.int32)
    if previous is None:
        old = np.zeros_like(values)
        history = np.zeros((nenv, 10 + ids.shape[1]), np.int32)
        history[:, 4:8] = _words(np.full(nenv, -1, np.int64))
        history[:, 10:] = -1
    else:
        old, history = previous._values[:nenv], previous._header[:nenv]
    kernel = build(model, slots=slots)
    values, header = _run(kernel, launch, (values, history, ids, tags, versions, old))
    metadata = _metadata(header[:nenv])
    fields = {}
    for source, names, base in ((values, _REAL, 0), (header, _IDS, 10)):
        for name, start in _columns(layout, names, base)[0].items():
            fields[name] = source[:nenv, start:start + prod(layout[name])].reshape(nenv, *layout[name])
    for array in (values, header, *fields.values(), *metadata.values()):
        array.flags.writeable = False
    return StateSnapshot(model, _State(nenv, np.float32, **fields), **metadata,
                         _values=values, _header=header, _launch=launch)
