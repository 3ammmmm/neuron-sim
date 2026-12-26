"""Runtime observation routing for float32 field dictionaries."""

from functools import lru_cache
from math import prod

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.runtime import conv as _conv
from neuron_sim.types import Binding

BINDING = Binding('observation_pack', ('fields', 'addresses', 'available', 'fill'), ('values', 'valid'))
UNPACK = Binding('observation_unpack', ('targets', 'addresses', 'values', 'valid'), ('restored', 'counts'))


def emit(fields, addresses, available, frame):
    valid = nl.ndarray(addresses.shape, nl.uint32, buffer=nl.sbuf)
    selected = nl.ndarray(addresses.shape, nl.float32, buffer=nl.sbuf)
    nisa.nc_n_gather(dst=valid, data=available, indices=addresses)
    nisa.nc_n_gather(dst=selected, data=fields, indices=addresses)
    nisa.tensor_copy_predicated(dst=frame, src=selected, predicate=valid)
    return frame, valid


def emit_unpack(targets, addresses, values, valid):
    size = targets.shape[1]
    ids = nl.ndarray(targets.shape, nl.float32, buffer=nl.sbuf)
    counts = nl.ndarray(targets.shape, nl.float32, buffer=nl.sbuf)
    match = nl.ndarray(targets.shape, nl.uint32, buffer=nl.sbuf)
    nisa.iota(dst=ids, pattern=[[1, size]])
    nisa.memset(dst=counts, value=0.0, engine=nisa.vector_engine)
    nisa.tensor_copy_predicated(dst=addresses, src=-1.0, predicate=valid, reverse_pred=True)
    for column in range(addresses.shape[1]):
        nisa.tensor_scalar(dst=match, data=ids, op0=nl.equal, operand0=addresses[:, column:column + 1],
                           engine=nisa.vector_engine)
        nisa.tensor_tensor(dst=counts, data1=counts, data2=match, op=nl.add, engine=nisa.vector_engine)
        nisa.tensor_copy_predicated(dst=targets, src=values[:, column:column + 1].broadcast(1, size), predicate=match)
    return targets, counts


def build(m=None, G=1, *, components=1, width=1, reverse=False):
    """Specialize only the two port widths and direction; address zero denotes a missing target."""
    if G != 1 or components < 0 or width < 1:
        raise ValueError('expected G=1 and positive physical frame width')
    return _build(components + 1, width, reverse)


@lru_cache(maxsize=32)
def _build(size, width, reverse):
    binding = UNPACK if reverse else BINDING
    lengths = (size, width, width, width) if reverse else (size, width, size, width)
    dtypes = ((nl.float32, nl.float32, nl.float32, nl.uint32) if reverse else
              (nl.float32, nl.uint32, nl.uint32, nl.float32))
    shapes = tuple((128, length) for length in lengths)
    cx = _conv.Context(1)
    for length, dtype in zip(lengths, dtypes, strict=True):
        cx.temp(1, length, dtype)
    if reverse:
        cx.temp(1, size)
        cx.temp(1, size)
        cx.temp(1, size, nl.uint32)
        cx.instructions.update(Vector=2 + 3 * width, GpSimd=1, DMA=6)
    else:
        cx.temp(1, width)
        cx.temp(1, width, nl.uint32)
        cx.instructions.update(Vector=1, GpSimd=2, DMA=6)

    @nki.jit
    def route(fields, addresses, third, fourth):
        ports = [fields, addresses, third, fourth]
        tiles = [nl.ndarray(port.shape, port.dtype, buffer=nl.sbuf) for port in ports]
        for index in range(4):
            nisa.dma_copy(dst=tiles[index], src=ports[index])
        if reverse:
            data, bits = emit_unpack(tiles[0], tiles[1], tiles[2], tiles[3])
        else:
            data, bits = emit(tiles[0], tiles[1], tiles[2], tiles[3])
        output = nl.ndarray(data.shape, data.dtype, buffer=nl.shared_hbm)
        metadata = nl.ndarray(bits.shape, bits.dtype, buffer=nl.shared_hbm)
        nisa.dma_copy(dst=output, src=data)
        nisa.dma_copy(dst=metadata, src=bits)
        return output, metadata

    return _conv.Kernel(binding.segment, binding.reads, binding.writes, 1, cx.instructions, cx.peak,
                        route, shapes, tuple(np.dtype(dtype).type for dtype in dtypes))


def _index(value):
    if not isinstance(value, (int, np.integer)) or isinstance(value, bool):
        raise ValueError('expected integer address')
    if value < 0:
        raise IndexError('negative address')
    return int(value)


def _layout(fields, routes, width):
    if not fields:
        raise ValueError('empty field dictionary')
    first = next(iter(fields.values()))
    if not first.ndim:
        raise ValueError('missing batch axis')
    nenv = len(first)
    spans = {}
    size = 1
    for name, array in fields.items():
        if not isinstance(name, str) or not name or array.shape[:1] != (nenv,) or array.dtype != np.float32:
            raise ValueError('expected named float32 fields with common batch axis')
        end = size + prod(array.shape[1:])
        spans[name] = slice(size, end)
        size = end
    addresses = np.zeros((nenv, width), np.uint32)
    occupied = {}
    for route in routes:
        name, component, column, env = (*route, None) if len(route) == 3 else route
        if not isinstance(name, str) or not name:
            raise ValueError('invalid field name')
        component, column = _index(component), _index(column)
        if env is not None:
            env = _index(env)
        if column >= width or (env is not None and env >= nenv):
            raise IndexError('address outside frame')
        rows = occupied.setdefault(column, set())
        if nenv and (None in rows or env in rows or (env is None and rows)):
            raise ValueError('overlapping output columns')
        rows.add(env)
        address = 0
        if name in spans:
            address = spans[name].start + component
            if address >= spans[name].stop:
                raise IndexError('component outside field')
        addresses[slice(None) if env is None else env, column] = address
    state = np.zeros((nenv, size), np.float32)
    for name, span in spans.items():
        state[:, span] = fields[name].reshape(nenv, span.stop - span.start)
    return spans, state, addresses


def _run(state, addresses, third, fourth, reverse, launch):
    nenv, width = addresses.shape
    kernel = build(components=state.shape[1] - 1, width=width, reverse=reverse)
    outputs = []
    for start in range(0, nenv, 128):
        count = min(128, nenv - start)
        args = []
        for port in (state, addresses, third, fourth):
            tile = np.empty((128, port.shape[1]), port.dtype)
            tile[:count] = port[start:start + count]
            tile[count:] = port[0]
            args.append(tile)
        data, bits = kernel.simulate_batch(*args) if launch is None else launch(kernel, *args)
        outputs.append((data[:count], bits[:count]))
    return tuple(np.concatenate(parts) for parts in zip(*outputs, strict=True))


def observation_pack(fields, routes, width, *, available=None, fill_value=0, launch=None):
    """Pack a frame with the simulator or a supplied launch(kernel, *ports)."""
    spans, state, addresses = _layout(fields, routes, _index(width))
    masks = np.ones(state.shape, np.uint32)
    masks[:, 0] = 0
    for name, mask in ({} if available is None else available).items():
        if name not in fields or mask.shape != fields[name].shape or mask.dtype != np.bool_:
            raise ValueError('invalid availability mask')
        masks[:, spans[name]] = mask.reshape(masks[:, spans[name]].shape)
    if np.ndim(fill_value):
        raise ValueError('expected scalar fill')
    fill = np.full(addresses.shape, fill_value, np.float32)
    if not addresses.size:
        return fill, np.zeros(addresses.shape, bool)
    values, valid = _run(state, addresses, masks, fill, False, launch)
    return values, valid.astype(bool)


def observation_unpack(fields, routes, values, valid, *, launch=None):
    """Commit independent field copies only after validating all device write counts."""
    if values.ndim != 2 or values.dtype != np.float32 or valid.shape != values.shape or valid.dtype != np.bool_:
        raise ValueError('expected float32 frame and matching boolean mask')
    spans, state, addresses = _layout(fields, routes, values.shape[1])
    if addresses.shape != values.shape:
        raise ValueError('frame batch mismatch')
    if addresses.size:
        state, counts = _run(state, addresses.astype(np.float32), values, valid.astype(np.uint32), True, launch)
        if counts[:, 0].any():
            raise ValueError('valid slot without a target')
        if (counts > 1).any():
            raise ValueError('overlapping writes')
    return {name: state[:, span].reshape(fields[name].shape).copy() for name, span in spans.items()}
