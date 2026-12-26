"""Fused SPH restore and advance for the local Data layout."""

from itertools import combinations
from types import SimpleNamespace

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.runtime import conv
from neuron_sim.sph.core import sph_force_accumulate
from neuron_sim.sph.core.sph_neighbor_cache import kernel as sph_neighbor_cache
from neuron_sim.sph.core.sph_pressure_step import kernel as sph_pressure_step
from neuron_sim.sph.core.sph_viscosity import kernel as sph_viscosity
from neuron_sim.types import Binding

_STATE = ('pos', 'vel', 'mass', 'temperature', 'smoothing_length', 'material_id', 'material_params',
          'particle_id', 'generation', 'valid', 'next_id')
_CACHE = ('cache_pos', 'cache_particle_id', 'cache_valid', 'cache_smoothing_length', 'cache_skin',
          'cache_pair', 'cache_generation')
_OUTPUT = ('density', 'pressure', 'force', 'pair_valid')
BINDING = Binding('sph_batch_state', _STATE + _CACHE, _STATE + _CACHE + _OUTPUT)
_WIDE = {'particle_id', 'material_id', 'generation', 'cache_particle_id', 'cache_generation', 'next_id'}
_GROUPS = dict(state=_STATE[:-1], cursor=('next_id',), reference=('cache_pos', 'cache_particle_id',
               'cache_generation', 'cache_valid'), radii=('cache_smoothing_length', 'cache_skin'),
               pairs=('cache_pair', 'pair_valid'), diagnostics=_OUTPUT[:3])


def _masked_copy(cx, dst, src, mask):
    cx.ops.append(('masked', dst.ref(), src.ref(), mask.ref()))
    cx.instructions['Vector'] += 1


def _execute(slots, ops):
    for instruction in ops:
        kind, dest, left, right = instruction
        if kind == 'masked':
            dst = conv._view(slots, dest)
            predicate = conv._view(slots, right).view(nl.uint32).broadcast(3, dst.shape[3])
            nisa.tensor_copy_predicated(dst=dst, src=conv._view(slots, left), predicate=predicate)
        elif kind == 'match_words':
            dst = conv._view(slots, dest)
            nisa.tensor_tensor(dst=dst, data1=conv._view(slots, left), op=nl.equal,
                               data2=conv._view(slots, right).broadcast(2, dst.shape[2]), engine=nisa.vector_engine)
        else:
            sph_force_accumulate.execute_ops(slots, (instruction,))


def _claim(cx, initial, history, enabled, present, channels):
    size, width = initial.shape
    keys = initial.cols(width - 9, 8)
    valid = cx.binary('mul_rows', initial.cols(width - 1), present)
    state = cx.binary('fill', initial, 0.)
    missing = state.cols(width - 9, 8)
    cx.issue('fill', missing, missing, 65535.)
    material_id = state.cols(9, 4)
    cx.issue('fill', material_id, material_id, 65535.)
    _masked_copy(cx, state, initial, valid)
    eligible = cx.binary('mul_rows', valid, enabled)
    words = cx.temp(size, 8)
    match = cx.temp(size, 1)
    material = state.cols(6, 7 + channels)
    for index in range(size):
        source = history.rows(index, 1)
        cx.ops.append(('match_words', words.ref(), keys.ref(), source.cols(width - 9, 8).ref()))
        cx.instructions['Vector'] += 1
        cx.issue('min_cols', match, words)
        cx.issue('mul', match, match, eligible)
        cx.issue('mul_rows', match, match, source.cols(width - 1))
        cx.ops.append(('sph_select', material.ref(), source.cols(6, 7 + channels).ref(), match.ref()))
        cx.instructions['Vector'] += 1
    for tile in (eligible, words, match):
        cx.release(tile)
    return state


def _integer(cx, value):
    result = cx.temp(*value.shape, nl.int32)
    cx.issue('copy', result, value)
    return result


def _dynamics(cx, state, support, viscosity, dt, pair, flags, density):
    size, width = state.shape
    capacity = pair.shape[0]
    fields = dict(pos=state.cols(0, 3), vel=state.cols(3, 3), mass=state.cols(6), smoothing_length=support,
                  valid=_integer(cx, state.cols(width - 1)))
    saved = cx.fields
    cx.fields = dict(**fields, density=density, viscosity=viscosity, pair=_integer(cx, pair),
                     pair_valid=_integer(cx, flags), weight=cx.temp(capacity, 1), forces=cx.temp(capacity, 6),
                     net=cx.temp(size, 3), active=cx.temp(capacity, 1, nl.int32))
    sph_viscosity.emit(cx, None, ())
    viscous = cx.fields['net']
    cx.fields = saved
    adjacency = cx.temp(size, size, nl.int32)
    cx.issue('fill', adjacency, adjacency, 0)
    keys = sph_neighbor_cache._old_keys(cx, pair, size)
    for left, right in combinations(range(size), 2):
        present = sph_neighbor_cache._contains(cx, keys, left * size + right)
        cx.issue('copy', adjacency.rows(left, 1).cols(right), present)
        cx.release(present)
    fields.update(neighbor_valid=adjacency, reference_density=state.cols(13), pressure_coefficient=state.cols(14),
                  external_force=viscous, dt=dt)
    result = sph_pressure_step.emit(cx, fields)
    for name in ('pos', 'vel'):
        cx.issue('copy', fields[name], result[name])
    diagnostics = cx.temp(size, 5)
    cx.issue('copy', diagnostics.cols(0), density)
    cx.issue('copy', diagnostics.cols(1), result['pressure'])
    cx.issue('copy', diagnostics.cols(2, 3), result['total_force'])
    return diagnostics


def emit(cx, model, constants):
    fields = cx.fields
    selected, recover, support, skin, dt, viscosity, present = (fields['controls'].cols(index) for index in range(7))
    state = _claim(cx, fields['initial'], fields['history'], recover, present, constants)
    width = state.shape[1]
    reference = cx.binary('copy', fields['reference'])
    pairs = cx.binary('copy', fields['pairs'])
    radii = fields['radii']
    cache = sph_neighbor_cache.emit(cx, state.cols(0, 3), state.cols(6), state.cols(width - 1),
                                    state.cols(width - 9, 8), support, skin, reference.cols(0, 3),
                                    reference.cols(3, 8), reference.cols(11), radii.cols(0), radii.cols(1),
                                    pairs.cols(0, 2))
    _, _, active, _, _, pair, rebuild, _, flags, density = cache
    cx.issue('copy', reference.cols(11), active)
    cx.issue('copy', pairs.cols(2), flags)
    diagnostics = _dynamics(cx, state, support, viscosity, dt, pair, flags, density)
    cursor = cx.binary('fill', fields['initial_cursor'], 0.)
    _masked_copy(cx, cursor, fields['initial_cursor'], present)
    updates = dict(state=state, cursor=cursor, reference=reference,
                   radii=fields['controls'].cols(2, 2), pairs=pairs, diagnostics=diagnostics)
    for name, value in updates.items():
        target = fields[name]
        ones = cx.binary('fill', target.cols(0), 1.)
        cx.issue('mul_rows', ones, ones, selected)
        _masked_copy(cx, target, value, ones)
        cx.release(ones)
    return (*[fields[name] for name in _GROUPS], cx.binary('mul', selected, rebuild))


def build(m=None, G=1, *, size=3, channels=2):
    """Specialize only to the local layout, never to a snapshot or mask."""
    if m is not None:
        size, channels = m.nparticle, m.nparam
    if size < 1 or channels < 2:
        raise ValueError('expected positive particle capacity and at least two material channels')
    cx = conv.Context(G)
    particle = (size, 22 + channels)
    capacity = max(1, size * (size - 1) // 2)
    specs = dict(state=particle, cursor=(1, 4), reference=(size, 12), radii=(1, 2), pairs=(capacity, 3),
                 diagnostics=(size, 5), initial=particle, initial_cursor=(1, 4), history=particle, controls=(1, 7))
    cx.fields = {name: cx.temp(*shape) for name, shape in specs.items()}
    outputs = tuple(tile.slot for tile in emit(cx, m, channels))
    shapes, dtypes, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    cx.instructions['DMA'] = len(specs) + len(outputs)
    if cx.slot_bytes > conv.CAPACITY:
        raise conv.CapacityError(cx.slot_bytes)

    @nki.jit
    def kernel(state, cursor, reference, radii, pairs, diagnostics, initial, initial_cursor, history, controls):
        sources = (state, cursor, reference, radii, pairs, diagnostics, initial, initial_cursor, history, controls)
        slots = [nl.ndarray(shape, dtypes[index], buffer=nl.sbuf) for index, shape in enumerate(shapes)]
        for index, source in enumerate(sources):
            nisa.dma_copy(dst=slots[index], src=source)
        _execute(slots, ops)
        results = []
        for index in outputs:
            result = nl.ndarray(shapes[index], nl.float32, buffer=nl.shared_hbm)
            nisa.dma_copy(dst=result, src=slots[index])
            results.append(result)
        return tuple(results)

    return conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions, cx.slot_bytes,
                       kernel, shapes[:len(specs)], input_names=tuple(specs), output_names=(*_GROUPS, 'rebuild'))


def _pack(data, group):
    columns = []
    for name in _GROUPS[group]:
        value = getattr(data, name)
        if name in _WIDE:
            value = sph_neighbor_cache._words(value)
        if value.ndim < 3:
            value = value.reshape(data.nenv, 1, -1) if group in ('cursor', 'radii') else value[..., None]
        columns.append(value)
    return np.concatenate(columns, axis=2, dtype=np.float32)


def run(leaf, data, initial, selected, support, skin, *, history=None, dt=0., viscosity=0., launch=None):
    """Restore a full snapshot under a boolean mask; use None to clear, data for a step."""
    count = data.nenv
    mask = np.asarray(selected)
    if mask.dtype != bool or mask.shape != (count,):
        raise ValueError('expected full-batch boolean selection')
    for source in (data, initial, history):
        if source is not None:
            if source.dtype != np.float32:
                raise TypeError('expected float32 Data')
            if source.material_params.shape != (count, leaf.shapes[0][2], leaf.shapes[0][3] - 22):
                raise ValueError('input does not match the batch layout')
    values = {name: getattr(data, name).copy() for name in BINDING.writes}
    rebuilt = np.empty(count, bool)
    if not count:
        return data.replace(**values), rebuilt
    inputs = (mask, history is not None, support, skin, dt, viscosity, initial is not None)
    controls = np.stack([np.broadcast_to(value, (count,)) for value in inputs], axis=1)
    if initial is None:
        initial = data
    packed = SimpleNamespace(nenv=count, **{group: _pack(data, group) for group in _GROUPS}, controls=controls,
                             initial=_pack(initial, 'state'), initial_cursor=_pack(initial, 'cursor'),
                             history=_pack(initial if history is None else history, 'state'))
    if not packed.pairs.shape[1]:
        packed.pairs = np.zeros((count, 1, 3), np.float32)
    for batch, args in enumerate(leaf.batches(packed)):
        outputs = leaf.simulate_batch(*args) if launch is None else launch(leaf, *args)
        start = batch * 128 * leaf.G
        rows = slice(start, min(count, start + 128 * leaf.G))
        length = rows.stop - start
        rebuilt[rows] = outputs[-1].reshape(-1)[:length]
        for names, tile in zip(_GROUPS.values(), outputs[:-1], strict=True):
            block = tile.reshape(-1, *tile.shape[2:])[:length]
            offset = 0
            for name in names:
                target = values[name][rows]
                width = 4 if name in _WIDE else (target.shape[2] if target.ndim == 3 else 1)
                value = block[:, :, offset:offset + width]
                if name in _WIDE:
                    value = value.astype(np.uint16).view(np.int64)
                if target.size:
                    target[:] = value.reshape(target.shape)
                offset += width
    return data.replace(**values), rebuilt
