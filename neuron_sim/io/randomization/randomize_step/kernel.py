"""One Philox block and an atomic material/inertia update per environment."""

from types import SimpleNamespace

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.runtime import conv as _conv
from neuron_sim.io.randomization.env_random_stream import kernel as stream
from neuron_sim.io.randomization.randomize_contact_material import kernel as contact
from neuron_sim.io.randomization.randomize_inertia import kernel as rigid
from neuron_sim.io.randomization.randomize_step.static import (
    BINDING, INERTIA, MATERIAL, PARAMETERS, SOURCE, STATE, parameter_shapes)

_EXTRA = ('lower', 'upper', 'baseline', 'min_timeconst', 'base_mass', 'base_ipos', 'base_inertia',
          'reference', 'fixed', 'has_current')
_INT = (*SOURCE, 'history_valid', 'history_start', 'words', 'selected', 'apply', 'fixed', 'has_current')


def _commit(cx, dest, value, enabled):
    mask = cx.temp(*dest.shape)
    contact._issue(cx, 'expand', mask, enabled)
    cx.issue('copy_if', dest, value, mask)
    cx.release(mask)


def emit(cx, group, width):
    """Consume resident inputs, updating history and material slots in place."""
    fields = cx.fields
    old_words = fields['words']
    fields['words'] = cx.temp(width, 1, nl.int32)
    fields['next_counts'] = cx.temp(2, 1, nl.int32)
    unit = fields['unit'] = cx.temp(width, 1)
    stream.emit(cx, width)
    stream_end = len(cx.ops)
    selected = fields['selected']
    _commit(cx, old_words, fields['words'], selected)
    cx.release(fields['words'])
    fields['words'] = old_words
    _commit(cx, fields['history_start'], fields['counts'], selected)
    cx.issue('copy_if', fields['history_valid'], selected, selected)
    fields['counts'] = fields['next_counts']

    low, high = fields['lower'], fields['upper']
    blend = cx.temp(width, 1)
    cx.issue('fill', blend, blend, 1.)
    cx.issue('sub', blend, blend, unit)
    cx.issue('mul', blend, blend, low)
    cx.issue('mul', unit, unit, high)
    cx.issue('add', blend, blend, unit)
    cx.issue('greater', unit, high, low)
    cx.issue('copy_if', low, blend, unit)
    start = 0
    for name in PARAMETERS:
        dest = fields[name]
        rows, cols = dest.shape
        sample = cx.temp(rows, cols)
        cx.ops.append(('unpack', sample.ref(), low.rows(start, rows * cols).ref(), None))
        cx.instructions['Vector'] += 1
        _commit(cx, dest, sample, selected)
        cx.release(sample)
        start += rows * cols
    cx.release(unit)
    cx.release(blend)
    before_body = len(cx.ops)
    frame = fields['rotation'] = cx.temp(fields['base_mass'].shape[0], 9)
    cx.issue('fill', frame, frame, 0.)
    for col in (0, 4, 8):
        cx.issue('fill', frame.cols(col), frame.cols(col), 1.)
    fields['selected'] = fields['apply']
    for name in INERTIA:
        fields['current_' + name] = fields[name]
    *bodies, bad, baseline_ok = rigid.emit(cx)
    fields.update(zip(INERTIA, bodies, strict=True))
    fields['bad'] = bad
    after_body = len(cx.ops)
    applied = fields['applied'] = cx.temp(1, 1, nl.int32)
    cx.issue('sub', applied, fields['apply'], bad)
    raw = _conv.gather_static(cx, fields['material_offset'], group)
    cx.issue('add', raw, raw, fields['baseline'])
    contact._legalize(cx, raw)
    for name, offset in zip(MATERIAL, (0, 3, 5), strict=True):
        dest = fields[name]
        _commit(cx, dest, raw.cols(offset, dest.shape[1]), applied)
    outputs = tuple(fields[name].slot for name in BINDING.writes) + (baseline_ok.slot,)
    return outputs, stream_end, before_body, after_body


def _execute(slots, ops):
    for instruction in ops:
        name, dest, source, _ = instruction
        if name == 'unpack':
            data = _conv._view(slots, source)
            nisa.tensor_copy(dst=slots[dest[0]].reshape(data.shape), src=data, engine=nisa.vector_engine)
        else:
            contact.execute_ops(slots, (instruction,))


def build(m, G=1):
    """Specialize only the topology; model values and bounds remain input ports."""
    if hasattr(m, 'cache'):
        return m.cache((__name__, G), lambda: _build(m, G))
    return _build(m, G)


class _ResidentDraw(_conv.Kernel):
    def simulate(self, data):
        from neuron_sim.io.randomization.randomize_step_adapter import kernel as randomize_step_adapter

        return randomize_step_adapter.build(self.model, self.G).simulate(data)


def resident_leaf(model, G=1):
    from neuron_sim.io.randomization.randomize_step_adapter.static import BINDING as adapter

    config = model.stat['randomize_config']
    if config.dtype != np.float32 or G != 1:
        raise ValueError('resident randomization requires float32 and G=1')
    leaf = _build(config, G, adapter)
    leaf.model = model
    return leaf


def build_resident(model, G=1):
    from neuron_sim.runtime import resident_plan as resident

    leaf = resident_leaf(model, G)
    inputs = {name: name for name in leaf.reads}
    outputs = {name: 'next_' + name for name in leaf.writes}
    stage = resident.Stage(leaf.segment, leaf, inputs, outputs)
    return resident.Plan(inputs, {value: key for key, value in outputs.items()}, (stage,), outputs)


def _constants(cx, model):
    material, inertia = model.material, model.inertia
    limits = np.concatenate([model.ranges[name].reshape(-1, 2) for name in PARAMETERS])
    bodies = len(inertia['body_mass'])
    fixed = inertia.get('fixed')
    values = (limits[:, 0], limits[:, 1], np.concatenate([material[name] for name in MATERIAL], axis=1),
              material.get('min_timeconst', 0.), inertia['body_mass'], inertia['body_ipos'],
              inertia['body_inertia'], inertia['reference'], np.zeros(bodies) if fixed is None else fixed,
              np.ones(bodies))
    for name, value in zip(_EXTRA, values, strict=True):
        tile = cx.fields[name]
        matrix = np.asarray(value).reshape(tile.shape)
        rows, columns = tile.shape
        for row in range(rows):
            for column in range(columns):
                scalar = matrix[row, column]
                cell = tile.rows(row, 1).cols(column)
                cx.issue('fill', cell, cell, int(scalar) if name in _INT else float(scalar))


def _build(model, G, adapter=None):
    group = np.asarray(model.material['group'])
    geoms = len(model.material['geom_friction'])
    slots_count = len(model.ranges['material_offset'])
    bodies = len(model.inertia['body_mass'])
    if (not bodies or not geoms or group.shape != (geoms,) or group.dtype.kind not in 'iu'
            or (group < 0).any() or (group >= slots_count).any()):
        raise ValueError('invalid randomization topology')
    width = 10 * slots_count + 7 * bodies
    scalar, pair, block = (1, 1), (2, 1), (width, 1)
    mass, vector, tensor = (bodies, 1), (bodies, 3), (bodies, 9)
    layout = (scalar, scalar, scalar, scalar, pair, scalar, pair, block, (slots_count, 10), mass, vector, vector,
              (geoms, 3), (geoms, 2), (geoms, 5), mass, vector, tensor, tensor, scalar, scalar,
              block, block, (geoms, 10), scalar, mass, vector, tensor, vector, mass, mass)
    cx = _conv.Context(G)
    names = BINDING.reads + _EXTRA
    for name, shape in zip(names, layout, strict=True):
        cx.fields[name] = cx.temp(*shape, nl.int32 if name in _INT else nl.float32)
    if adapter is not None:
        _constants(cx, model)
        names = adapter.reads
    constants = tuple(cx.ops)
    cx.ops.clear()
    outputs, first, second, third = emit(cx, tuple(map(int, group)), width)
    if adapter is not None:
        outputs = outputs[:-1]
    shapes, types = tuple(cx.shapes), tuple(cx.dtypes)
    draws, history = tuple(cx.ops[:first]), tuple(cx.ops[first:second])
    updates, materials = tuple(cx.ops[second:third]), tuple(cx.ops[third:])
    cx.instructions['DMA'] = len(names) + len(outputs)
    if cx.slot_bytes > _conv.CAPACITY:
        raise _conv.CapacityError('randomization slots exceed SBUF capacity')

    @nki.jit
    def kernel(seed, env_ids, episodes, channel, counts, history_valid, history_start, words, material_offset,
               mass_scale, shape_scale, com_offset, geom_friction, geom_solref, geom_solimp, body_mass, body_ipos,
               body_inertia, reference_inertia, selected, apply, lower=None, upper=None, baseline=None,
               min_timeconst=None, base_mass=None, base_ipos=None, base_inertia=None, reference=None,
               fixed=None, has_current=None):
        args = (seed, env_ids, episodes, channel, counts, history_valid, history_start, words, material_offset,
                mass_scale, shape_scale, com_offset, geom_friction, geom_solref, geom_solimp, body_mass, body_ipos,
                body_inertia, reference_inertia, selected, apply, lower, upper, baseline, min_timeconst, base_mass,
                base_ipos, base_inertia, reference, fixed, has_current)
        slots = [nl.ndarray(shape, types[index], buffer=nl.sbuf) for index, shape in enumerate(shapes)]
        for index in range(len(names)):
            nisa.dma_copy(dst=slots[index], src=args[index])
        _conv.execute_ops(slots, constants)
        flat = [tile.reshape(tile.shape[:3]) if tile.shape[3] == 1 else tile for tile in slots]
        stream.execute_ops(flat, draws)
        _execute(slots, history)
        rigid.execute_ops(slots, updates)
        contact.execute_ops(slots, materials)
        results = []
        for index in outputs:
            result = nl.ndarray(shapes[index], types[index], buffer=nl.shared_hbm)
            nisa.dma_copy(dst=result, src=slots[index])
            results.append(result)
        return tuple(results)

    inputs = tuple(np.dtype(dtype).type for dtype in types[:len(names)])
    if adapter is not None:
        return _ResidentDraw(adapter.segment, adapter.reads, adapter.writes, G, cx.instructions, cx.slot_bytes,
                             kernel, shapes[:len(names)], inputs, names, adapter.writes)
    program = _Program(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions, cx.slot_bytes,
                       kernel, shapes[:len(names)], inputs, names, (*BINDING.writes, 'baseline_ok'))
    program.model = model
    return program


class _Program(_conv.Kernel):
    def simulate(self, data):
        if getattr(data, 'dtype', np.float32) != np.float32:
            raise TypeError('expected float32 state')
        model = self.model
        current = {name: getattr(data, name) for name in STATE}
        result = self.run(seed=model.seed, channel=model.channel, env_ids=data.env_ids, episodes=data.episodes,
                          counts=data.counts, selected=data.selected, apply=data.apply, current=current)
        return data.replace(**result)

    def run(self, *, seed, channel, env_ids, episodes, counts, selected, apply=None, current=None):
        """Start a record or continue with the preceding record and its counts."""
        packed, result = _prepare(self.model, seed, channel, env_ids, episodes, counts, selected, apply, current)
        batch = 128 * self.G
        for index, args in enumerate(self.batches(packed)):
            *values, valid = self.simulate_batch(*args)
            if not valid.all():
                raise ValueError('invalid baseline mass parameters')
            start = index * batch
            for name, value in zip(self.writes, values, strict=True):
                dest = result[name][start:start + batch]
                if dest.dtype.kind == 'u':
                    value = value.reshape(batch, -1).view(dest.dtype)
                dest[:] = value.reshape(batch, *dest.shape[1:])[:len(dest)]
        return result


def _prepare(model, seed, channel, env_ids, episodes, counts, selected, apply, current):
    material, inertia, ranges = model.material, model.inertia, model.ranges
    bodies = len(inertia['body_mass'])
    shapes = parameter_shapes(len(ranges['material_offset']), bodies)
    if set(ranges) != set(PARAMETERS):
        raise ValueError('invalid parameter groups')
    bounds = []
    for name, shape in zip(PARAMETERS, shapes, strict=True):
        value = ranges[name]
        if value.dtype != np.float32 or value.shape != (*shape, 2) or not np.isfinite(value).all():
            raise ValueError(f'invalid bounds for {name}')
        bounds.append(value.reshape(-1, 2))
    limits = np.concatenate(bounds)
    width = len(limits)
    if (limits[:, 0] > limits[:, 1]).any():
        raise ValueError('unordered bounds')
    selected = np.asarray(selected)
    source = stream.bind(seed, env_ids, episodes, channel, counts, selected=selected, size=width)
    nenv = source.nenv
    apply = selected if apply is None else np.asarray(apply)
    if apply.shape != selected.shape or apply.dtype != bool or (apply & ~selected).any():
        raise ValueError('apply must be a boolean subset of selected')
    if np.unique(source.env_ids).size != nenv:
        raise ValueError('duplicate environment identity')

    def shared(value):
        return np.broadcast_to(value, (nenv, *value.shape))

    base = [material[name] for name in MATERIAL]
    mass, center, tensor, ref = (inertia[name] for name in (*INERTIA[:3], 'reference'))
    geoms = len(base[0])
    expected = ((geoms, 3), (geoms, 2), (geoms, 5), (bodies,), (bodies, 3), (bodies, 3, 3), (bodies, 3))
    for value, shape in zip((*base, mass, center, tensor, ref), expected, strict=True):
        if value.shape != shape or value.dtype != np.float32 or not np.isfinite(value).all():
            raise ValueError('invalid float32 model field')
    floor = np.asarray(material.get('min_timeconst', 0), np.float32)
    fixed = inertia.get('fixed')
    if fixed is None:
        fixed = np.zeros(bodies, bool)
    if fixed.dtype != bool or fixed.shape != (bodies,) or floor.ndim or not np.isfinite(floor) or floor < 0:
        raise ValueError('invalid fixed mask or minimum time constant')
    state = {name: getattr(source, name).view(np.uint32) for name in SOURCE[:-1]}
    state['counts'] = source.counts.view(np.uint64).reshape(nenv)
    state.update(history_valid=np.zeros(nenv, bool), history_start=np.zeros(nenv, np.uint64),
                 words=np.zeros((nenv, width), np.uint32))
    for name, shape in zip(PARAMETERS, shapes, strict=True):
        state[name] = np.zeros((nenv, *shape), np.float32)
    for name, value in zip((*MATERIAL, *INERTIA), (*base, mass, center, tensor, tensor), strict=True):
        state[name] = shared(value)
    if current is not None:
        for name, value in state.items():
            if name not in current or current[name].shape != value.shape or current[name].dtype != value.dtype:
                raise ValueError(f'invalid state layout for {name}')
            if name in SOURCE and not np.array_equal(current[name], value):
                raise ValueError(f'wrong stream source or stale {name}')
        if (current['history_valid'] & (current['history_start'] + np.uint64(width) != state['counts'])).any():
            raise ValueError('stream progress disagrees with last draw')
        state = {name: current[name] for name in STATE}
    result = {name: np.empty_like(value) for name, value in state.items()}
    result.update(applied=np.empty(nenv, bool), bad=np.empty(nenv, bool))
    for name in (*SOURCE, 'history_start', 'words'):
        state[name] = np.ascontiguousarray(state[name]).view(np.int32)
        if name in ('counts', 'history_start'):
            state[name] = state[name].reshape(nenv, 2)
    packed = SimpleNamespace(nenv=nenv, **state, selected=selected, apply=apply, lower=shared(limits[:, 0]),
                             upper=shared(limits[:, 1]), baseline=shared(np.concatenate(base, axis=1)),
                             min_timeconst=shared(floor), base_mass=shared(mass), base_ipos=shared(center),
                             base_inertia=shared(tensor), reference=shared(ref), fixed=shared(fixed),
                             has_current=np.full((nenv, bodies), current is not None))
    return packed, result


def randomize_step(*, material, inertia, ranges, G=1, **inputs):
    """Simulate one float32 step; use build(model).run for repeated launches."""
    model = SimpleNamespace(material=material, inertia=inertia, ranges=ranges)
    return build(model, G).run(**inputs)
