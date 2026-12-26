"""Cross-set particle calorimetry with a frame-local dense stencil."""

from collections import namedtuple
from dataclasses import dataclass, field

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.runtime import conv as _conv
from neuron_sim.mpm.thermal.mpm_heat_capacity_curve import kernel as curve
from neuron_sim.coupling.deformable.mpm_sph_heat.static import BINDING
from neuron_sim.types import make_data_class

ParticleHeat = namedtuple('ParticleHeat', BINDING.writes)
_INPUTS = BINDING.reads[:-1]
_Data = make_data_class(dict.fromkeys(_INPUTS + BINDING.writes))


@dataclass(frozen=True)
class Plan:
    mpm: int
    sph: int
    materials: int
    fluids: int
    knots: int
    substeps: int
    _cache: dict = field(default_factory=dict, init=False, compare=False, repr=False)

    def cache(self, key, factory):
        if key not in self._cache:
            self._cache[key] = factory()
        return self._cache[key]


def _execute(slots, ops):
    for instruction in ops:
        op, dest, source, other = instruction
        dst, src = _conv._view(slots, dest), _conv._view(slots, source)
        if op == 'scalar_pair':
            nisa.tensor_copy(dst=dst, src=src.broadcast(2, dst.shape[2]).broadcast(3, dst.shape[3]),
                             engine=nisa.vector_engine)
        elif op == 'expand_mpm':
            nisa.tensor_copy(dst=dst, src=src.permute((0, 1, 3, 2)).broadcast(3, dst.shape[3]),
                             engine=nisa.vector_engine)
        elif op == 'expand_sph':
            nisa.tensor_copy(dst=dst, src=src.broadcast(2, dst.shape[2]), engine=nisa.vector_engine)
        elif op == 'coordinate':
            nisa.tensor_copy(dst=dst, src=src.permute((0, 1, 3, 2)), engine=nisa.vector_engine)
        elif op == 'sum_mpm':
            nisa.tensor_reduce(dst=dst, data=src.permute((0, 1, 3, 2)), axis=(3,), op=nl.add,
                               engine=nisa.vector_engine)
        else:
            curve._execute(slots, (instruction,))


def _map(cx, op, source, rows, width):
    result = cx.temp(rows, width)
    cx.ops.append((op, result.ref(), source.ref(), None))
    cx.instructions['Vector'] += 1
    return result


def _expand(cx, side, value):
    return _map(cx, 'expand_' + side, value, *cx.fields['pair_heat'].shape)


def _scalar(cx, value):
    return _map(cx, 'scalar_pair', value, *cx.fields['pair_heat'].shape)


def _live(cx):
    return set(range(len(cx.shapes))) - cx.free


def _release_scratch(cx, borrowed, *keep):
    for slot in _live(cx) - borrowed - {tile.slot for tile in keep}:
        rows, width = cx.shapes[slot][2:]
        cx.release(_conv.Tile(slot, 0, rows, 0, width))


def _stencil(cx, steps):
    fields = cx.fields
    borrowed = _live(cx)
    active = cx.binary('mul', *(_expand(cx, side, fields[side + '_valid']) for side in ('mpm', 'sph')))
    distance = cx.binary('fill', active, 0.)
    for axis in range(3):
        coords = []
        for side in ('mpm', 'sph'):
            position = fields[side + '_position']
            coord = _map(cx, 'coordinate', position.cols(axis), 1, position.shape[0])
            coords.append(_expand(cx, side, cx.select(fields[side + '_valid'], coord, 0.)))
        delta = cx.binary('sub', *coords)
        cx.issue('mul', delta, delta, delta)
        cx.issue('add', distance, distance, delta)
        for tile in (*coords, delta):
            cx.release(tile)
    radius = fields['smoothing_length']
    square = _scalar(cx, cx.binary('mul', radius, radius))
    inside = cx.binary('greater', square, distance)
    cx.issue('mul', inside, inside, active)
    fields['neighbor'] = cx.temp(*inside.shape, nl.int32)
    cx.issue('copy', fields['neighbor'], inside)
    fraction = curve._divide(cx, cx.select(inside, distance, 0.), square)
    base = cx.binary('sub', cx.binary('fill', fraction, 1.), fraction)
    weight = cx.binary('mul', cx.binary('mul', base, base), base)
    _release_scratch(cx, borrowed, inside, weight, fields['neighbor'])
    coeff = []
    for side in ('mpm', 'sph'):
        selected, = curve._gather(cx, fields[side + '_material'], [fields[side + '_conductivity']])
        coeff.append(_expand(cx, side, selected))
    total = cx.binary('add', *coeff)
    positive = cx.binary('greater', total, cx.binary('fill', total, 0.))
    numerator = cx.binary('mul', cx.binary('scale', coeff[0], 2.), coeff[1])
    harmonic = curve._divide(cx, numerator, cx.select(positive, total, 1.))
    _release_scratch(cx, borrowed, inside, weight, fields['neighbor'], harmonic)
    duration = curve._divide(cx, fields['dt'], cx.binary('fill', fields['dt'], float(steps)))
    rate = cx.binary('mul', _scalar(cx, duration), harmonic)
    factor = cx.select(inside, cx.binary('mul', rate, weight), 0.)
    _release_scratch(cx, borrowed, factor, fields['neighbor'])
    return factor


def _initial(cx, temperature):
    fields = cx.fields
    borrowed = _live(cx)
    knots, enthalpy = curve._tables(cx, fields['knot_temperature'], fields['specific_heat'],
                                    fields['reference_temperature'], fields['reference_enthalpy'])
    columns = [item for knot in knots for item in knot]
    columns.extend(enthalpy.cols(index) for index in range(len(knots)))
    selected = curve._gather(cx, fields['mpm_material'], columns)
    profile = [curve._Anchor(*selected[4 * index:4 * index + 4]) for index in range(len(knots))]
    source, first = curve._locate(cx, profile, temperature)
    partial, local = curve._integrate(cx, first, temperature)
    enthalpies = selected[-len(knots):]
    start = cx.binary('copy', enthalpies[0])
    for index, value in enumerate(enthalpies[1:], 1):
        hit = curve._op(cx, 'equal_scalar', source, float(index))
        cx.issue('copy_if', start, value, hit)
    initial = cx.select(fields['mpm_valid'], cx.binary('add', start, partial), 0.)
    _release_scratch(cx, borrowed, *selected[:4 * len(knots)], source, first.cumulative, partial, local, initial)
    return initial, (profile, source, first.cumulative, partial, local)


def _advance(cx, state, temperature, increment):
    profile, source, origin, partial, local = state
    relative = cx.binary('add', partial, increment)
    index, target = curve._locate(cx, profile, relative, origin)
    offset = cx.binary('sub', relative, cx.binary('sub', target.cumulative, origin))
    same = curve._op(cx, 'equal', source, index)
    final = curve._invert(cx, target, same, temperature, local, increment, offset)
    return final


def emit(cx, model):
    fields = cx.fields
    borrowed = _live(cx)
    sides = ('mpm', 'sph')
    pair = cx.temp(model.mpm, model.sph)
    fields['pair_heat'] = pair
    cx.issue('fill', pair, pair, 0.)
    factor = _stencil(cx, model.substeps)
    old = {side: fields[side + '_temperature'] for side in sides}
    start = {side: cx.select(fields[side + '_valid'], old[side], 0.) for side in sides}
    scale = {side: cx.select(fields[side + '_valid'], fields[name], 1.)
             for side, name in zip(sides, ('mpm_mass', 'sph_capacity'), strict=True)}
    initial, state = _initial(cx, start['mpm'])
    persistent = _live(cx)
    current = start.copy()
    for step in range(model.substeps):
        left, right = (_expand(cx, side, current[side]) for side in sides)
        cx.issue('sub', right, right, left)
        cx.issue('mul', right, factor, right)
        cx.issue('add', pair, pair, right)
        cx.release(left)
        cx.release(right)
        rows = cx.temp(model.mpm, 1)
        cx.issue('sum_cols', rows, pair)
        gains = {'mpm': _map(cx, 'coordinate', rows, 1, model.mpm)}
        cols = _map(cx, 'sum_mpm', pair, model.sph, 1)
        gains['sph'] = cx.binary('neg', _map(cx, 'coordinate', cols, 1, model.sph))
        for side in sides:
            heat = gains[side]
            fixed = fields[side + '_fixed']
            received = cx.binary('copy', heat)
            cx.issue('copy_if', received, cx.binary('fill', heat, 0.), fixed)
            increment = curve._divide(cx, received, scale[side])
            final = (_advance(cx, state, start[side], increment) if side == 'mpm'
                     else cx.binary('add', start[side], increment))
            unchanged = curve._op(cx, 'equal_scalar', received, 0.)
            if step == model.substeps - 1:
                if side == 'mpm':
                    fields['mpm_specific_enthalpy'] = cx.binary('add', initial, increment)
                fields[side + '_heat'] = heat
                fields[side + '_temperature'] = cx.select(unchanged, old[side], final)
                fields[side + '_fixed_heat'] = cx.select(fixed, cx.binary('neg', heat), 0.)
            else:
                current[side] = cx.select(unchanged, start[side], final)
        if step == model.substeps - 1:
            _release_scratch(cx, borrowed, *(fields[name] for name in BINDING.writes))
        else:
            _release_scratch(cx, persistent, *current.values())


def build(m, G=1):
    return m.cache((__name__, G), lambda: _build(m, G))


def _build(model, groups):
    cx = _conv.Context(groups)
    tails = []
    for count in (model.mpm, model.sph):
        tails.extend([(count, 3)] + [(1, count)] * 5)
    tails.extend([(model.materials, 1), (model.fluids, 1)] + [(model.materials, model.knots)] * 2
                 + [(model.materials, 1)] * 2 + [(1, 1)] * 2)
    dtypes = []
    for name, tail in zip(_INPUTS, tails, strict=True):
        integer = name.endswith(('_valid', '_fixed', '_material'))
        dtypes.append(np.int32 if integer else np.float32)
        cx.fields[name] = cx.temp(*tail, nl.int32 if integer else nl.float32)
    emit(cx, model)
    shapes, types, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    outputs = tuple(cx.fields[name].slot for name in BINDING.writes)
    cx.instructions['DMA'] += len(tails) + len(outputs)

    @nki.jit
    def kernel(mpm_position, mpm_temperature, mpm_mass, mpm_material, mpm_valid, mpm_fixed,
               sph_position, sph_temperature, sph_capacity, sph_material, sph_valid, sph_fixed,
               mpm_conductivity, sph_conductivity, knot_temperature, specific_heat,
               reference_temperature, reference_enthalpy, smoothing_length, dt):
        inputs = (mpm_position, mpm_temperature, mpm_mass, mpm_material, mpm_valid, mpm_fixed,
                  sph_position, sph_temperature, sph_capacity, sph_material, sph_valid, sph_fixed,
                  mpm_conductivity, sph_conductivity, knot_temperature, specific_heat,
                  reference_temperature, reference_enthalpy, smoothing_length, dt)
        slots = [nl.ndarray(shape, types[index], buffer=nl.sbuf) for index, shape in enumerate(shapes)]
        for index, source in enumerate(inputs):
            nisa.dma_copy(dst=slots[index], src=source)
        _execute(slots, ops)
        results = []
        for index in outputs:
            result = nl.ndarray(shapes[index], types[index], buffer=nl.shared_hbm)
            nisa.dma_copy(dst=result, src=slots[index])
            results.append(result)
        return tuple(results)

    return _conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, groups, cx.instructions, cx.slot_bytes,
                        kernel, shapes[:len(tails)], tuple(dtypes), input_names=_INPUTS)


def frame(mpm_position, mpm_temperature, mpm_mass, mpm_material, mpm_valid, mpm_fixed,
          sph_position, sph_temperature, sph_capacity, sph_material, sph_valid, sph_fixed,
          mpm_conductivity, sph_conductivity, knot_temperature, specific_heat,
          reference_temperature, reference_enthalpy, smoothing_length, dt, substeps):
    if isinstance(substeps, bool) or not isinstance(substeps, (int, np.integer)) or substeps < 1:
        raise ValueError('expected positive integer substeps')
    nenv = len(mpm_temperature)
    data = {}
    for side, position, temp, scale, material, valid, fixed, coeff in (
            ('mpm', mpm_position, mpm_temperature, mpm_mass, mpm_material, mpm_valid, mpm_fixed, mpm_conductivity),
            ('sph', sph_position, sph_temperature, sph_capacity, sph_material, sph_valid, sph_fixed, sph_conductivity)):
        if temp.ndim != 2 or len(temp) != nenv or position.shape != (*temp.shape, 3) or any(
                item.shape != temp.shape for item in (scale, material, valid, fixed)):
            raise ValueError('inconsistent particle shapes')
        if valid.dtype != bool or fixed.dtype != bool or material.dtype.kind not in 'iu':
            raise TypeError('expected integer IDs and boolean masks')
        if any(item.dtype != np.float32 for item in (position, temp, scale, coeff)):
            raise TypeError('expected float32 particles')
        if coeff.ndim != 1 or not np.isfinite(coeff).all() or (coeff < 0).any():
            raise ValueError('invalid conductivity')
        if (material[valid] < 0).any() or (material[valid] >= len(coeff)).any() or (scale[valid] <= 0).any() or any(
                not np.isfinite(item[valid]).all() for item in (position, temp, scale)):
            raise ValueError('invalid live particle')
        for name, value in zip(_INPUTS[0:6] if side == 'mpm' else _INPUTS[6:12],
                               (position, temp, scale, material, valid, fixed), strict=True):
            data[name] = value if temp.shape[1] else np.zeros((nenv, 1, *value.shape[2:]), value.dtype)
    tables = (mpm_conductivity, sph_conductivity, knot_temperature, specific_heat,
              reference_temperature, reference_enthalpy)
    if any(value.dtype != np.float32 for value in tables):
        raise TypeError('expected float32 tables')
    if knot_temperature.ndim != 2 or knot_temperature.shape[1] < 2 or specific_heat.shape != knot_temperature.shape or (
            len(knot_temperature) != len(mpm_conductivity) or any(value.shape != mpm_conductivity.shape
                                                                  for value in tables[-2:])):
        raise ValueError('inconsistent material tables')
    if any(not np.isfinite(value).all() for value in tables) or (specific_heat <= 0).any() or (
            knot_temperature[:, 1:] <= knot_temperature[:, :-1]).any():
        raise ValueError('invalid heat capacity curve')
    for name, value in zip(_INPUTS[12:18], tables, strict=True):
        data[name] = np.broadcast_to(value, (nenv, *value.shape))
    for name, value in [('smoothing_length', smoothing_length), ('dt', dt)]:
        data[name] = np.broadcast_to(np.asarray(value, np.float32), (nenv,))
        if not np.isfinite(data[name]).all() or (data[name] < 0).any():
            raise ValueError(name)
    if (data['smoothing_length'] == 0).any():
        raise ValueError('expected positive smoothing length')
    model = Plan(data['mpm_temperature'].shape[1], data['sph_temperature'].shape[1], len(mpm_conductivity),
                 len(sph_conductivity), knot_temperature.shape[1], int(substeps))
    for name in BINDING.writes:
        if name not in data:
            tail = (model.mpm, model.sph) if name in ('neighbor', 'pair_heat') else (
                model.mpm if name.startswith('mpm') else model.sph,)
            data[name] = np.empty((nenv, *tail), bool if name == 'neighbor' else np.float32)
    return model, _Data(nenv, np.float32, **data)


def mpm_sph_heat(mpm_position, mpm_temperature, mpm_mass, mpm_material, mpm_valid, mpm_fixed,
                 sph_position, sph_temperature, sph_capacity, sph_material, sph_valid, sph_fixed,
                 mpm_conductivity, sph_conductivity, knot_temperature, specific_heat,
                 reference_temperature, reference_enthalpy, smoothing_length, dt, substeps):
    model, data = frame(mpm_position, mpm_temperature, mpm_mass, mpm_material, mpm_valid, mpm_fixed,
                        sph_position, sph_temperature, sph_capacity, sph_material, sph_valid, sph_fixed,
                        mpm_conductivity, sph_conductivity, knot_temperature, specific_heat,
                        reference_temperature, reference_enthalpy, smoothing_length, dt, substeps)
    result, _ = _conv.run_segment(model, data, BINDING.segment)
    left, right = mpm_temperature.shape[1], sph_temperature.shape[1]
    return ParticleHeat(result.neighbor[:, :left, :right], result.pair_heat[:, :left, :right],
                        *(getattr(result, name)[:, :left if name.startswith('mpm') else right]
                          for name in BINDING.writes[2:]))


run = mpm_sph_heat
