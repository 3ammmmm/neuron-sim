"""Runtime observation routing for independent environments."""

from dataclasses import dataclass
from math import prod
from typing import NamedTuple

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.runtime import conv as _conv
from neuron_sim.types import Binding

BINDING = Binding('env_observation_layout', ('rows', 'sources', 'channels', 'active', 'starts', 'widths',
                                            'members', 'fill'),
                  ('flat', 'valid', 'offsets', 'inverse', 'columns', 'values', 'group_valid'))
RESTORE = Binding('env_observation_restore', ('rows', 'flat', 'valid', 'inverse', 'selected', 'base'), ('restored',))


def _gather(cx, indices, *tables):
    unsigned = cx.temp(*indices.shape, nl.uint32)
    cx.issue('copy', unsigned, indices)
    results = []
    for table in tables:
        result = cx.temp(*indices.shape, cx.dtypes[table.slot])
        cx.ops.append(('gather', result.ref(), table.ref(), unsigned.ref()))
        cx.instructions['GpSimd'] += 1
        results.append(result)
    cx.release(unsigned)
    return results


def _route(cx, starts, widths, size, source_size=0):
    """Prefix widths and map each output lane to the last field starting at or before it."""
    offsets = cx.temp(*widths.shape, nl.int32)
    cx.issue('fill', offsets.rows(0, 1), offsets.rows(0, 1), 0)
    columns = cx.temp(size, 1, nl.int32)
    cx.issue('fill', columns, columns, 0)
    inverse = None
    if source_size:
        inverse = cx.temp(source_size, 1, nl.int32)
        cx.issue('fill', inverse, inverse, -1)
    for target, origin, destination in ((columns, offsets, starts), (inverse, starts, offsets)):
        if target is None:
            continue
        lanes = cx.temp(*target.shape)
        cx.ops.append(('iota', lanes.ref(), None, None))
        cx.instructions['GpSimd'] += 1
        ones = cx.binary('fill', lanes, 1.)
        for field in range(widths.shape[0]):
            width = widths.rows(field, 1)
            if target is columns and field:
                cx.issue('add', offsets.rows(field, 1), offsets.rows(field - 1, 1), widths.rows(field - 1, 1))
            start = cx.binary('mul_rows', ones, origin.rows(field, 1))
            relative = cx.binary('sub', lanes, start)
            cx.release(start)
            inside = cx.binary('ge', relative, 0)
            if target is inverse:
                extent = cx.binary('mul_rows', ones, width)
                cx.issue('greater', extent, extent, relative)
                cx.issue('mul', inside, inside, extent)
                cx.release(extent)
            address = cx.temp(*target.shape, nl.int32)
            origin_column = cx.binary('mul_rows', ones, destination.rows(field, 1))
            cx.issue('add', address, origin_column, relative)
            cx.release(origin_column)
            cx.issue('copy_if', target, address, inside)
            for tile in (address, relative, inside):
                cx.release(tile)
        cx.release(lanes)
        cx.release(ones)
    return offsets, columns, inverse


def emit(cx, sources, channels, active, starts, widths, members, fill, *, packed, grouped):
    offsets, slots, inverse = _route(cx, starts, widths, packed, sources.shape[0])
    values, valid = _gather(cx, slots, sources, channels)
    cx.release(slots)
    cx.issue('mul_rows', valid, valid, active)
    flat = cx.temp(packed, 1)
    cx.ops.append(('broadcast', flat.ref(), fill.ref(), None))
    cx.instructions['Vector'] += 1
    cx.issue('copy_if', flat, values, valid)
    cx.release(values)
    outputs = (flat, valid, offsets, inverse)
    if not grouped:
        return outputs
    origins, lengths = _gather(cx, members, offsets, widths)
    _, columns, _ = _route(cx, origins, lengths, grouped)
    return (*outputs, columns, *_gather(cx, columns, flat, valid))


def emit_restore(cx, flat, valid, inverse, selected, base):
    covered = cx.binary('ge', inverse, 0)
    safe = cx.binary('mul', covered, inverse)
    values, bits = _gather(cx, safe, flat, valid)
    cx.issue('mul', covered, covered, bits)
    cx.issue('mul_rows', covered, covered, selected)
    return (cx.select(covered, values, base),)


def _execute(slots, ops):
    for op, dest, left, right in ops:
        dst = _conv._view(slots, dest)
        if op == 'gather':
            nisa.nc_n_gather(dst=dst[:, 0, :, 0], data=_conv._view(slots, left)[:, 0, :, 0],
                             indices=_conv._view(slots, right)[:, 0, :, 0])
        elif op == 'iota':
            nisa.iota(dst=dst, pattern=[[0, 1], [1, dst.shape[2]], [0, 1]])
        elif op == 'broadcast':
            src = _conv._view(slots, left).broadcast(2, dst.shape[2])
            nisa.tensor_copy(dst=dst, src=src, engine=nisa.vector_engine)
        else:
            _conv.execute_ops(slots, ((op, dest, left, right),))


def _load(dst, data, ids):
    width = data.shape[1]
    nisa.dma_copy(dst=dst, src=data.ap(pattern=[[width, 128], [1, width]], vector_offset=ids, indirect_dim=0))


def build(m=None, G=1, *, rows=128, source=1, packed=1, fields=1, members=1, grouped=0, restore=False):
    """Specialize only physical extents; row IDs and field descriptors stay in HBM."""
    if G != 1:
        raise ValueError('indirect DMA requires one row per partition')
    if m is not None:
        key = (__name__, G, rows, source, packed, fields, members, grouped, restore)
        return m.cache(key, lambda: build(rows=rows, source=source, packed=packed, fields=fields,
                                         members=members, grouped=grouped, restore=restore))
    cx = _conv.Context(G)
    cx.temp(1, 1, nl.uint32)
    if restore:
        binding = RESTORE
        widths = (packed, packed, source, 1, source)
        types = (np.float32, np.int32, np.int32, np.int32, np.float32)
    else:
        binding = BINDING
        widths = (source, source, 1, fields, fields, members, 1)
        types = (np.float32, np.int32, np.int32, np.int32, np.int32, np.int32, np.float32)
    inputs = [cx.temp(width, 1, nl.float32 if dtype == np.float32 else nl.int32)
              for width, dtype in zip(widths, types, strict=True)]
    results = emit_restore(cx, *inputs) if restore else emit(cx, *inputs, packed=packed, grouped=grouped)
    outputs = tuple(tile.slot for tile in results)
    shapes, dtypes, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    cx.instructions['DMA'] = len(inputs) + 1 + len(outputs)
    if cx.slot_bytes > _conv.CAPACITY:
        raise _conv.CapacityError(f'{cx.slot_bytes} bytes per partition')

    def launch(ids, args):
        slots = [nl.ndarray(shapes[idx], dtype=dtypes[idx], buffer=nl.sbuf) for idx in range(len(shapes))]
        indices = slots[0].reshape((128, 1))
        nisa.dma_copy(dst=indices, src=ids)
        for idx in range(len(args)):
            dst = slots[idx + 1].reshape((128, widths[idx]))
            if idx < 3:
                _load(dst, args[idx], indices)
            else:
                nisa.dma_copy(dst=dst, src=args[idx])
        _execute(slots, ops)
        arrays = []
        for idx in outputs:
            shape = (128, shapes[idx][2])
            out = nl.ndarray(shape, dtype=dtypes[idx], buffer=nl.shared_hbm)
            nisa.dma_copy(dst=out, src=slots[idx].reshape(shape))
            arrays.append(out)
        return tuple(arrays)

    @nki.jit
    def pack_kernel(ids, sources, channels, active, starts, lengths, member_ids, fill):
        return launch(ids, (sources, channels, active, starts, lengths, member_ids, fill))

    @nki.jit
    def restore_kernel(ids, flat, valid, inverse, selected, base):
        return launch(ids, (flat, valid, inverse, selected, base))

    kernel = restore_kernel if restore else pack_kernel
    physical = ((128, 1),) + tuple((rows if idx < 3 else 128, width) for idx, width in enumerate(widths))
    return _conv.Kernel(binding.segment, binding.reads, binding.writes[:len(outputs)], G, cx.instructions,
                        cx.slot_bytes, kernel, physical, (np.uint32, *types))


def _batches(kernel, ids, tables, *local):
    chunks = []
    tables = tuple(np.ascontiguousarray(array) for array in tables)
    for start in range(0, len(ids), 128):
        indices = np.arange(start, start + 128)
        indices[indices >= len(ids)] = 0
        args = (ids[indices, None].astype(np.uint32), *tables, *(array[indices] for array in local))
        outputs = kernel.simulate_batch(*args)
        chunks.append(outputs if isinstance(outputs, tuple) else (outputs,))
    return tuple(np.concatenate(parts)[:len(ids)] for parts in zip(*chunks, strict=True))


class FieldSpan(NamedTuple):
    source: str
    start: int
    width: int
    offset: int


class GroupView(NamedTuple):
    values: np.ndarray
    valid: np.ndarray
    columns: np.ndarray


@dataclass
class ObservationLayout:
    flat: np.ndarray
    valid: np.ndarray
    env_ids: np.ndarray
    spans: dict[str, FieldSpan]
    groups: dict[str, GroupView]
    shapes: dict[str, tuple]
    _inverse: np.ndarray

    def restore(self, base, flat=None):
        """Route edits back to source order, keeping uncovered or masked base slots."""
        frame = self.flat if flat is None else flat
        if frame.shape != self.flat.shape or frame.dtype != np.float32:
            raise ValueError('expected a matching float32 frame')
        for name, shape in self.shapes.items():
            if base[name].shape != shape or base[name].dtype != np.float32:
                raise ValueError(f'base mismatch: {name}')
        if not frame.size:
            return {name: base[name].copy() for name in self.shapes}
        nenv = next(iter(self.shapes.values()))[0]
        widths = [prod(shape[1:]) for shape in self.shapes.values()]
        original = np.concatenate([base[name].reshape(nenv, width)
                                   for name, width in zip(self.shapes, widths, strict=True)], axis=1)
        rows = np.zeros(nenv, np.uint32)
        selected = np.zeros((nenv, 1), np.int32)
        rows[self.env_ids] = np.arange(len(frame), dtype=np.uint32)
        selected[self.env_ids] = 1
        kernel = build(rows=len(frame), source=sum(widths), packed=frame.shape[1], restore=True)
        tables = (frame, self.valid.astype(np.int32), self._inverse)
        restored, = _batches(kernel, rows, tables, selected, original)
        result = {}
        start = 0
        for name, width in zip(self.shapes, widths, strict=True):
            result[name] = restored[:, start:start + width].reshape(self.shapes[name]).copy()
            start += width
        return result


def _boolean(value, shape):
    array = np.asarray(value)
    if array.dtype != np.bool_:
        raise ValueError('expected a boolean mask')
    return np.broadcast_to(array, shape).astype(np.int32)


def env_observation_layout(sources, fields, groups, *, env_ids=None, env_valid=None,
                           channel_valid=None, fill_value=0):
    """Pack float32 source arrays in field order using runtime row and channel descriptors."""
    if not sources or not next(iter(sources.values())).ndim:
        raise ValueError('expected batched sources')
    nenv = len(next(iter(sources.values())))
    masks = {} if channel_valid is None else channel_valid
    if masks.keys() - sources.keys():
        raise ValueError('unknown mask source')
    data, channels, bounds = [], [], {}
    source_size = 0
    for name, array in sources.items():
        if array.shape[:1] != (nenv,) or array.dtype != np.float32:
            raise ValueError('expected float32 sources with the same batch size')
        width = prod(array.shape[1:])
        bounds[name] = source_size, width
        source_size += width
        data.append(array.reshape(nenv, width))
        channels.append(_boolean(masks.get(name, True), array.shape).reshape(nenv, width))
    ids = np.arange(nenv) if env_ids is None else np.asarray(env_ids)
    if ids.ndim != 1 or (ids.size and ids.dtype.kind not in 'iu') or len(np.unique(ids)) != ids.size:
        raise ValueError('expected distinct integer environment IDs')
    if ids.size and (ids.min() < 0 or ids.max() >= nenv):
        raise ValueError('environment outside source')
    ids = ids.astype(np.int64)
    if env_valid is not None and np.shape(env_valid) != (nenv,):
        raise ValueError('expected one mask bit per environment')
    active = _boolean(True if env_valid is None else env_valid, (nenv,))[:, None]

    starts, widths = [], []
    for source, start, width in fields.values():
        if any(isinstance(num, bool) or not isinstance(num, (int, np.integer)) for num in (start, width)):
            raise ValueError('expected integer field bounds')
        start, width = int(start), int(width)
        origin, length = bounds[source]
        if start < 0 or width < 0 or start + width > length:
            raise ValueError('field outside source')
        start += origin
        if any(max(start, prev) < min(start + width, prev + size) for prev, size in zip(starts, widths, strict=True)):
            raise ValueError('overlapping fields')
        starts.append(start)
        widths.append(width)
    numbers = {name: idx for idx, name in enumerate(fields)}
    members = [numbers[name] for group in groups.values() for name in group]
    sizes = [sum(widths[numbers[name]] for name in group) for group in groups.values()]
    packed, grouped = sum(widths), sum(sizes)
    if not grouped or not ids.size:
        columns = np.empty(grouped, np.int64)
        values = np.empty((ids.size, grouped), np.float32)
        bits = np.empty(values.shape, bool)
    if packed and ids.size:
        kernel = build(rows=nenv, source=source_size, packed=packed, fields=len(fields),
                       members=max(1, len(members)), grouped=grouped)
        tables = (np.concatenate(data, axis=1), np.concatenate(channels, axis=1), active)
        descriptors = [np.broadcast_to(np.asarray(seq, np.int32), (ids.size, len(seq)))
                       for seq in (starts, widths, members or [0])]
        outputs = _batches(kernel, ids, tables, *descriptors, np.full((ids.size, 1), fill_value, np.float32))
        flat, valid, offsets, inverse = outputs[:4]
        offsets = offsets[0]
        valid = valid.astype(bool)
        if grouped:
            columns, values, bits = outputs[4][0].astype(np.int64), outputs[5], outputs[6].astype(bool)
    else:
        flat = np.empty((ids.size, packed), np.float32)
        valid = np.empty(flat.shape, bool)
        inverse = np.empty((0, source_size), np.int32)
        offsets = [sum(widths[:idx]) for idx in range(len(fields))]
        columns = np.asarray([offsets[idx] + lane for idx in members for lane in range(widths[idx])], np.int64)
    spans = {name: FieldSpan(*fields[name], int(offsets[idx])) for name, idx in numbers.items()}
    views = {}
    start = 0
    for name, size in zip(groups, sizes, strict=True):
        section = slice(start, start + size)
        view = GroupView(values[:, section], bits[:, section], columns[section])
        for array in view:
            array.flags.writeable = False
        views[name] = view
        start += size
    ids.flags.writeable = valid.flags.writeable = inverse.flags.writeable = False
    shapes = {name: arr.shape for name, arr in sources.items()}
    return ObservationLayout(flat, valid, ids, spans, views, shapes, inverse)


run = env_observation_layout
