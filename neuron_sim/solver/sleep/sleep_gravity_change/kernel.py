"""Runtime gravity loads and pre-solve wake propagation on maximal-coordinate bodies."""

from dataclasses import dataclass, field
from typing import NamedTuple

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.runtime import conv as _conv
from neuron_sim.types import Binding, make_data_class

_STATE = ('xpos', 'xquat', 'qvel', 'qacc_warmstart', 'sleeping')
_RESULT = ('previous_load', 'load', 'delta_load', 'source', 'wake', 'first_awake')
BINDING = Binding('sleep_gravity_change',
                  (*_STATE, 'quiet_time', 'body_island', 'edges', 'valid', 'mass', 'previous_gravity', 'gravity',
                   'previous_enabled', 'enabled', 'fixed', 'selected'), (*_RESULT, 'quiet_time', *_STATE))
_Data = make_data_class(BINDING.reads + _RESULT)


@dataclass(frozen=True)
class Spec:
    nbody: int
    nedge: int
    _kernels: dict = field(default_factory=dict, compare=False)

    def cache(self, key, factory):
        if key not in self._kernels:
            self._kernels[key] = factory()
        return self._kernels[key]


class GravityChange(NamedTuple):
    previous_load: np.ndarray
    load: np.ndarray
    delta_load: np.ndarray
    source: np.ndarray
    wake: np.ndarray
    first_awake: np.ndarray
    quiet_time: np.ndarray
    state: tuple


def bind(state, quiet_time, body_island, edges, valid, mass, previous_gravity, gravity, *,
         previous_enabled=True, enabled=True, fixed=False, selected=None):
    """Pack independent per-body ports, padding an empty edge list with one disabled slot."""
    shape = state.sleeping.shape
    nenv, nbody = shape
    if not nbody or edges.shape != (*valid.shape, 2) or valid.ndim != 2 or valid.shape[0] != nenv:
        raise ValueError('expected bodies and matching edge slots')
    for values, size in zip((*state[:4], quiet_time, previous_gravity, gravity),
                            (*(shape + (width,) for width in (3, 4, 6, 6)), shape, (nenv, 3), (nenv, 3)), strict=True):
        if values.shape != size or values.dtype != np.float32:
            raise ValueError('expected matching float32 state and gravity')
    mass = np.broadcast_to(mass, shape)
    if mass.dtype != np.float32 or not np.isfinite(mass).all() or (mass < 0).any():
        raise ValueError('expected finite nonnegative float32 mass')
    masks = tuple(np.broadcast_to(value, shape) for value in (previous_enabled, enabled, fixed))
    if selected is None:
        selected = np.ones(nenv, bool)
    if selected.shape != (nenv,) or any(mask.dtype != np.bool_ for mask in (*masks, selected, valid, state.sleeping)):
        raise ValueError('expected boolean masks')
    if (body_island.shape != shape or body_island.dtype.kind != 'i' or (body_island < -1).any()
            or (body_island > 2147483647).any() or edges.dtype.kind not in 'iu'):
        raise ValueError('expected int32 labels >= -1 and integer edge endpoints')
    live = edges[valid & selected[:, None]]
    if (live < 0).any() or (live >= nbody).any():
        raise ValueError('enabled edge endpoint out of range')
    if not valid.shape[1]:
        edges, valid = np.zeros((nenv, 1, 2), np.int32), np.zeros((nenv, 1), bool)
    outputs = tuple(np.empty((*shape, 3), np.float32) for _ in range(3))
    outputs += tuple(np.empty(shape, bool) for _ in range(3))
    return Spec(nbody, valid.shape[1]), _Data(nenv, np.float32, *state, quiet_time, body_island, edges, valid,
                                             mass, previous_gravity, gravity, *masks, selected, *outputs)


def run(state, *args, **kwargs):
    spec, data = bind(state, *args, **kwargs)
    result, _ = _conv.run_segment(spec, data, BINDING.segment)
    if not np.isfinite(result.previous_load).all() or not np.isfinite(result.load).all():
        raise ValueError('nonfinite gravity load')
    return GravityChange(*(getattr(result, name) for name in _RESULT), result.quiet_time,
                         type(state)(*(getattr(result, name) for name in _STATE)))


def _execute(slots, ops):
    for kind, dest, left, right in ops:
        dst = _conv._view(slots, dest)
        src = _conv._view(slots, left)
        if kind == 'expand':
            nisa.tensor_copy(dst=dst, src=src.broadcast(3, dst.shape[3]), engine=nisa.vector_engine)
        elif kind == 'zero':
            nisa.tensor_scalar(dst=dst, data=src, op0=nl.equal, operand0=0, engine=nisa.vector_engine)
        elif kind == 'positive':
            nisa.tensor_scalar(dst=dst, data=src, op0=nl.greater, operand0=0, engine=nisa.vector_engine)
        elif kind == 'sources':
            other = _conv._view(slots, right).permute((0, 1, 3, 2)).broadcast(2, dst.shape[2])
            nisa.tensor_tensor(dst=dst, data1=src, data2=other, op=nl.maximum, engine=nisa.vector_engine)
        elif kind in ('outer', 'xor', 'mixed'):
            other = _conv._view(slots, right).permute((0, 1, 3, 2))
            func = {'outer': nl.multiply, 'xor': nl.bitwise_xor, 'mixed': nl.not_equal}[kind]
            nisa.tensor_tensor(dst=dst, data1=src.broadcast(3, dst.shape[3]), data2=other.broadcast(2, dst.shape[2]),
                               op=func, engine=nisa.vector_engine)
        elif kind in ('union', 'different', 'match', 'through'):
            other = _conv._view(slots, right)
            if kind == 'match':
                other = other.broadcast(2, dst.shape[2])
            if kind == 'through':
                src = src.broadcast(3, dst.shape[3])
                other = other.broadcast(2, dst.shape[2])
            func = {'union': nl.maximum, 'different': nl.not_equal, 'match': nl.equal, 'through': nl.multiply}[kind]
            nisa.tensor_tensor(dst=dst, data1=src, data2=other, op=func, engine=nisa.vector_engine)
        else:
            _conv.execute_ops(slots, [(kind, dest, left, right)])


def emit(cx, spec):
    fields = cx.fields
    count = spec.nbody

    def issue(kind, dst, left, right=None):
        cx.ops.append((kind, dst.ref(), left.ref(), right.ref() if right is not None else None))
        cx.instructions['Vector'] += 1
        return dst

    def expand(mask, width):
        return issue('expand', cx.temp(count, width), mask)

    def any_cols(values):
        total = cx.temp(count, 1)
        cx.issue('sum_cols', total, values)
        return cx.binary('ge', total, 1)

    mass = fields['mass']
    positive = issue('positive', cx.temp(count, 1), mass)
    dynamic = cx.binary('mul', cx.binary('lt', fields['fixed'], 1), positive)
    selected = cx.binary('mul_rows', dynamic, fields['selected'])
    weights = expand(mass, 3)

    def load(gravity, enabled):
        active = cx.binary('mul', dynamic, fields[enabled])
        return cx.select(expand(active, 3), cx.binary('mul_rows', weights, fields[gravity]), 0.)

    previous = load('previous_gravity', 'previous_enabled')
    current = cx.select(expand(selected, 3), load('gravity', 'enabled'), previous)
    source = any_cols(issue('different', cx.temp(count, 3), current, previous))
    fields.update(previous_load=previous, load=current, delta_load=cx.binary('sub', current, previous))

    def matrix():
        return cx.temp(count, count)

    labels = fields['body_island']
    bits = issue('xor', cx.temp(count, count, nl.int32), labels, labels)
    graph = issue('zero', matrix(), bits)
    cx.release(bits)
    scratch = expand(cx.binary('ge', labels, 0), count)
    cx.issue('mul', graph, graph, scratch)
    indices = cx.temp(count, 1)
    for body in range(count):
        cx.issue('fill', indices.rows(body, 1), indices.rows(body, 1), float(body))
    left, right = cx.temp(count, 1), cx.temp(count, 1)
    for slot in range(spec.nedge):
        pair = fields['edges'].rows(slot, 1)
        issue('match', left, indices, pair.cols(0))
        issue('match', right, indices, pair.cols(1))
        cx.issue('mul_rows', left, left, fields['valid'].rows(slot, 1))
        for start, end in ((left, right), (right, left)):
            issue('outer', scratch, start, end)
            issue('union', graph, graph, scratch)
    issue('outer', scratch, selected, selected)
    cx.issue('mul', graph, graph, scratch)
    for pivot in range(count):
        issue('through', scratch, graph.cols(pivot), graph.rows(pivot, 1))
        issue('union', graph, graph, scratch)

    sleeping = cx.binary('copy', fields['sleeping'])
    issue('mixed', scratch, sleeping, sleeping)
    issue('sources', scratch, scratch, source)
    cx.issue('mul', graph, graph, scratch)
    wake = issue('union', cx.temp(count, 1), source, any_cols(graph))
    cx.release(scratch)
    cx.release(graph)
    first = cx.binary('mul', wake, sleeping)
    for name, mask in (('source', source), ('wake', wake), ('first_awake', first),
                       ('sleeping', cx.binary('sub', sleeping, first))):
        fields[name] = cx.temp(count, 1, nl.int32)
        cx.issue('copy', fields[name], mask)
    for name, mask in (('quiet_time', wake), ('qvel', first), ('qacc_warmstart', wake)):
        keep = cx.binary('lt', mask, 1)
        fields[name] = cx.select(expand(keep, 6) if name != 'quiet_time' else keep, fields[name], 0.)


def build(m, G=1):
    cx = _conv.Context(G)
    widths = dict(xpos=3, xquat=4, qvel=6, qacc_warmstart=6, edges=2, gravity=3, previous_gravity=3)
    integers = ('sleeping', 'body_island', 'edges', 'valid', 'previous_enabled', 'enabled', 'fixed', 'selected')
    for name in BINDING.reads:
        rows = m.nedge if name in ('edges', 'valid') else m.nbody
        if name in ('gravity', 'previous_gravity', 'selected'):
            rows = 1
        cx.fields[name] = cx.temp(rows, widths.get(name, 1), nl.int32 if name in integers else nl.float32)
    emit(cx, m)
    outputs = tuple(cx.fields[name].slot for name in BINDING.writes)
    shapes, dtypes, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    cx.instructions['DMA'] = len(BINDING.reads) + len(outputs)

    @nki.jit
    def kernel(xpos, xquat, qvel, qacc_warmstart, sleeping, quiet_time, body_island, edges, valid, mass,
               previous_gravity, gravity, previous_enabled, enabled, fixed, selected):
        args = (xpos, xquat, qvel, qacc_warmstart, sleeping, quiet_time, body_island, edges, valid, mass,
                previous_gravity, gravity, previous_enabled, enabled, fixed, selected)
        slots = [nl.ndarray(shape, dtypes[index], buffer=nl.sbuf) for index, shape in enumerate(shapes)]
        for index, arg in enumerate(args):
            nisa.dma_copy(dst=slots[index], src=arg)
        _execute(slots, ops)
        results = []
        for index in outputs:
            result = nl.ndarray(shapes[index], dtypes[index], buffer=nl.shared_hbm)
            nisa.dma_copy(dst=result, src=slots[index])
            results.append(result)
        return tuple(results)

    types = tuple(np.int32 if name in integers else np.float32 for name in BINDING.reads)
    return _conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions, cx.peak,
                        kernel, shapes[:len(types)], types)
