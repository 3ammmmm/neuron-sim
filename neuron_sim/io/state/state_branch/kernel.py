"""Branch packed state rows by indirect DMA from an immutable HBM input."""

from math import prod

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.runtime import conv as _conv
from neuron_sim.types import Binding, Data

BINDING = Binding('state_branch', ('state', 'src_ids', 'dst_ids'), ('state',))


def emit(snapshot, output, sources, targets, rows, width):
    """Gather into SBUF before committing to a distinct, initialized HBM output."""
    pattern = [[snapshot.shape[1], rows], [1, width]]
    selected = nl.ndarray((rows, width), dtype=nl.int32, buffer=nl.sbuf)
    nisa.dma_copy(dst=selected, src=snapshot.ap(pattern, vector_offset=sources, indirect_dim=0))
    nisa.dma_copy(dst=output.ap(pattern, vector_offset=targets, indirect_dim=0), src=selected)


def build(m=None, G=1, *, batches=1, width=1, count=1, copy_width=None):
    """Specialize the physical ports, not the index values, for one whole request."""
    if copy_width is None:
        copy_width = width
    if G != 1 or batches < 1 or width < 1 or not 0 <= copy_width <= width or not 0 <= count <= 128 * batches:
        raise ValueError('invalid state branch layout')
    cx = _conv.Context(G)
    cx.release(cx.temp(1, width, nl.int32))
    cx.instructions['DMA'] = 2 * batches
    if count and copy_width:
        cx.temp(1, 1, nl.uint32)
        cx.temp(1, 1, nl.uint32)
        cx.temp(1, copy_width, nl.int32)
        cx.instructions['DMA'] += 4 * ((count + 127) // 128)

    @nki.jit
    def branch(state, src_ids, dst_ids):
        output = nl.ndarray(state.shape, dtype=nl.int32, buffer=nl.shared_hbm)
        with nl.no_reorder():
            for batch in range(batches):
                start = 128 * batch
                tile = nl.ndarray((128, width), dtype=nl.int32, buffer=nl.sbuf)
                nisa.dma_copy(dst=tile, src=state[start:start + 128, :])
                nisa.dma_copy(dst=output[start:start + 128, :], src=tile)
            if copy_width:
                for offset in range(0, count, 128):
                    rows = min(count - offset, 128)
                    sources = nl.ndarray((rows, 1), dtype=nl.uint32, buffer=nl.sbuf)
                    targets = nl.ndarray((rows, 1), dtype=nl.uint32, buffer=nl.sbuf)
                    nisa.dma_copy(dst=sources, src=src_ids[offset:offset + rows, :])
                    nisa.dma_copy(dst=targets, src=dst_ids[offset:offset + rows, :])
                    emit(state, output, sources, targets, rows, copy_width)
        return output

    ids_shape = (max(1, count), 1)
    return _conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions, cx.peak,
                        branch, ((128 * batches, width), ids_shape, ids_shape), (np.int32, np.uint32, np.uint32))


def _ids(values, nenv):
    ids = np.asarray(values)
    if ids.ndim != 1 or (ids.size and ids.dtype.kind not in 'iu'):
        raise ValueError('expected one-dimensional integer IDs')
    if not isinstance(values, np.ndarray) and any(isinstance(item, (bool, np.bool_)) for item in values):
        raise ValueError('boolean IDs are not allowed')
    if ids.size and (ids.min() < 0 or ids.max() >= nenv):
        raise IndexError('environment ID outside batch')
    return np.ascontiguousarray(ids, dtype=np.uint32).reshape(-1, 1)


def state_branch(data: Data, src_ids, dst_ids, fields, *, history_fields=(), history='copy', launch=None) -> Data:
    """Run a state-branch request in the simulator or with a supplied (kernel, *ports) launcher."""
    if data.dtype != np.float32:
        raise TypeError('kernel simulation requires float32 Data')
    src, dst = _ids(src_ids, data.nenv), _ids(dst_ids, data.nenv)
    if src.size != dst.size or np.unique(dst).size != dst.size:
        raise ValueError('each source requires one distinct destination')
    if history not in ('copy', 'preserve') or isinstance(fields, str) or isinstance(history_fields, str):
        raise ValueError('expected field collections and copy or preserve mode')
    regular = tuple(fields)
    names = regular + tuple(history_fields)
    if any(not isinstance(name, str) or not isinstance(vars(data).get(name), np.ndarray) for name in names):
        raise ValueError('unknown Data field')
    if len(set(names)) != len(names):
        raise ValueError('duplicate Data field')

    arrays = [getattr(data, name) for name in names]
    widths = [prod(array.shape[1:]) * max(1, array.itemsize // 4) for array in arrays]
    width = sum(widths)
    if not data.nenv or not width:
        return data.replace(**{name: getattr(data, name).copy() for name in names})
    batches = (data.nenv + 127) // 128
    copy_width = width if history == 'copy' else sum(widths[:len(regular)])
    kernel = build(batches=batches, width=width, count=src.size, copy_width=copy_width)
    state = np.empty(kernel.shapes[0], np.int32)
    start = 0
    for array, size in zip(arrays, widths, strict=True):
        words = np.ascontiguousarray(array).view(np.int32) if array.itemsize >= 4 else array
        state[:data.nenv, start:start + size] = words.reshape(data.nenv, size)
        start += size
    state[data.nenv:] = state[0]
    if not src.size:
        src = dst = np.zeros((1, 1), np.uint32)
    args = (state, src, dst)
    output = kernel.simulate_batch(*args) if launch is None else launch(kernel, *args)
    result = {}
    start = 0
    for name, array, size in zip(names, arrays, widths, strict=True):
        words = output[:data.nenv, start:start + size]
        values = words.view(array.dtype) if array.itemsize >= 4 else words.astype(array.dtype)
        result[name] = values.reshape(array.shape)
        start += size
    return data.replace(**result)
