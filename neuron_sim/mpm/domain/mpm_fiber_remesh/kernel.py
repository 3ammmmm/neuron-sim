"""Resident fiber remeshing, bucket arbitration and constitutive response."""

from math import prod

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.runtime.layout import tile_shape
from neuron_sim.runtime import conv as _conv
from neuron_sim.mpm.core.mpm_fiber_batch import kernel as fiber
from neuron_sim.mpm.domain.mpm_material_coarsen import kernel as coarsen
from neuron_sim.mpm.domain.mpm_particle_refine import kernel as refine
from neuron_sim.primitives.vector_math.kernel import emit_dot3
from neuron_sim.mpm.core.mpm_batch_state.kernel import _BatchKernel
from neuron_sim.primitives.prim_recip import emit_recip_or
from neuron_sim.primitives.prim_rsqrt import emit_normalize3
from neuron_sim.mpm.core.mpm_batch_state import static as batch
from neuron_sim.mpm.core.mpm_fiber_batch.static import FIELDS, group_materials, validate_axes
from neuron_sim.mpm.domain.mpm_fiber_remesh.static import BASE, BINDING, GROUP, MATERIAL_CONFLICT, MISSING_GROUP, STATE
from neuron_sim.types import make_data_class

Data = make_data_class(dict.fromkeys(BINDING.reads + BINDING.writes))


def _digits(graph, identity):
    cx = graph.cx
    digits = graph.constant((identity.shape[0], 4), 0, nl.int32)
    for index, mask in enumerate((65535, 0x7fff0000)):
        cx.issue('mask_bits', digits.cols(index), identity, mask)
    return digits


def _original_mapping(graph):
    fields = graph.cx.fields
    valid = fields['particle_valid']
    return graph.cx.select(valid, graph.rows.ordinal(valid.shape[0]), -1.)


def _split(graph, digits):
    cx, fields = graph.cx, graph.cx.fields
    size = digits.shape[0]
    valid, counts = fields['particle_valid'], fields['split_count']
    old = cx.binary('copy', valid)
    cx.issue('copy', fields['target_slot'], _original_mapping(graph))
    cx.issue('fill', fields['retired'], fields['retired'], 0)
    if 'fraction' not in fields:
        bad = graph.rows.total(graph.not_(graph.equal(counts, 0)), counts.shape[0])
        cx.issue('copy', fields['unhandled'], graph.positive(bad))
        return
    low, high = (cx.select(old, cx.binary('copy', digits.cols(index)), 0.) for index in range(2))
    largest = graph.constant((1, 1), 0.)
    upper = graph.constant((1, 1), 0.)
    for slot in range(size):
        top, bottom = high.rows(slot, 1), low.rows(slot, 1)
        newer = graph.add(cx.binary('greater', top, upper),
                          graph.mul(graph.rows.equal(top, upper), cx.binary('greater', bottom, largest)))
        upper = cx.select(newer, top, upper)
        largest = cx.select(newer, bottom, largest)
    extras = cx.select(cx.binary('ge', counts, 2), cx.binary('offset', counts, -1.), 0.)
    end = graph.add(largest, graph.rows.total(extras, counts.shape[0]))
    overflow = graph.mul(cx.binary('ge', upper, 2147418112.), cx.binary('ge', end, 65536.))
    graph.op('where', counts, graph.constant(counts.shape, -1, nl.int32), overflow)
    payload = [fields[name] for name in (*BASE, 'particle_fraction', *GROUP) if name in fields]
    packed = cx.temp(size, sum(tile.shape[1] for tile in payload))

    def move(pack):
        start = 0
        for tile in payload:
            part = packed.cols(start, tile.shape[1])
            if pack:
                refine._move(cx, part, tile)
            else:
                refine._move(cx, tile, part)
            start += tile.shape[1]

    move(True)
    cx.fields = dict(fields, history=packed, volume=fields['reference_volume'], count=counts)
    refine.emit(cx)
    cx.fields = fields
    move(False)
    claimed = graph.mul(valid, graph.not_(old))
    for slot in range(size):
        take = claimed.rows(slot, 1)
        largest = graph.add(largest, take)
        carry = cx.binary('scale', cx.binary('ge', largest, 65536.), 65536.)
        largest = graph.sub(largest, carry)
        upper = graph.add(upper, carry)
        parts = [cx.temp(1, 1, nl.int32) for _ in range(2)]
        cx.issue('copy', parts[0], largest)
        cx.issue('copy', parts[1], upper)
        label = graph.op('xor', cx.temp(1, 1, nl.int32), *parts)
        cx.issue('copy_if', fields['particle_id'].rows(slot, 1), label, take)


def _pivot(graph, axis):
    cx = graph.cx
    pivot = axis.cols(0)
    for index in (1, 2):
        value = axis.cols(index)
        larger = cx.binary('greater', cx.binary('abs', value), cx.binary('abs', pivot))
        pivot = cx.select(larger, value, pivot)
    return pivot


def _blend(graph, routes):
    cx, rows, fields = graph.cx, graph.rows, graph.cx.fields
    labels, slots = fields['group_id'], fields['material_slot']
    size, groups = labels.shape
    live = cx.binary('ge', labels, 0)
    counts = cx.temp(size, 1)
    cx.issue('sum_cols', counts, live)
    missing = graph.not_(graph.same(counts))
    conflict = graph.constant(routes.shape, 0.)
    weight = graph.choose(routes, rows.expand(fields['particle_mass'], size, size))
    mass = rows.total(weight, size)
    inverse = emit_recip_or(cx, mass, graph.positive(mass), 0.)
    weight = graph.mul(weight, rows.expand(inverse, size))
    directions = fields['reference_direction']
    activation = fields['activation']
    axes = [emit_normalize3(cx, directions.cols(3 * group, 3))[0] for group in range(groups)]
    source_ids = rows.expand(labels, size, size)
    source_slots = rows.expand(slots, size, size)
    histories = []
    start = len(cx.shapes)
    for group, axis in enumerate(axes):
        enabled = rows.expand(live.cols(group), size)
        target = rows.op('columns', rows.expand(labels.cols(group), size), groups, source_ids.shape, nl.int32)
        matches = rows.equal(target, source_ids)
        material = rows.op('columns', rows.expand(slots.cols(group), size), groups, source_slots.shape, nl.int32)
        wrong = graph.mul(matches, graph.not_(rows.equal(material, source_slots)))
        missing = graph.add(missing, graph.mul(enabled, graph.all_cols(graph.not_(matches))))
        conflict = graph.add(conflict, graph.mul(enabled, graph.not_(graph.all_cols(graph.not_(wrong)))))
        aligned = graph.constant((size * size, 3), 0.)
        history = graph.constant(routes.shape, 0.)
        for source, unit in enumerate(axes):
            match = matches.cols(source)
            graph.op('where', aligned, rows.expand(unit, size, size), match)
            graph.op('where', history, rows.expand(activation.cols(source), size, size), match)
        anchor = rows.expand(axis, size)
        projection = emit_dot3(cx, aligned, anchor)
        tie = cx.binary('lt', graph.mul(_pivot(graph, aligned), _pivot(graph, anchor)), 0.)
        flip = graph.add(cx.binary('lt', projection, 0.), graph.mul(graph.equal(projection, 0.), tie))
        signed = cx.select(flip, cx.binary('neg', weight), weight)
        mean = rows.total(graph.mul(signed, aligned), size)
        unit = emit_normalize3(cx, mean)[0]
        value = rows.total(graph.mul(weight, history), size)
        histories.append((live.cols(group), unit, cx.select(cx.binary('le', value, 1.), value, 1.)))
        graph.release_except(start, (missing, conflict, *(tile for record in histories for tile in record)))

    def failed(mask):
        return graph.positive(rows.total(graph.mul(routes, mask), size))

    code = graph.mul(failed(conflict), graph.constant((size, 1), float(MATERIAL_CONFLICT)))
    code = cx.select(failed(missing), graph.constant(code.shape, float(MISSING_GROUP)), code)
    return histories, code


def _reject(graph, spec, code):
    cx, rows, fields = graph.cx, graph.rows, graph.cx.fields
    size, requests = spec.nparticle, spec.nrequest
    points = fields['particle_position']
    coord = graph.join([cx.binary('scale', cx.binary('offset', points.cols(axis), -spec.origin[axis]),
                                  1. / spec.spacing[axis]) for axis in range(3)])
    point = rows.expand(coord, requests, size)
    lower = rows.expand(cx.binary('copy', fields['cell']), size)
    inside = graph.all_cols(graph.mul(graph.not_(cx.binary('greater', lower, point)),
                                      cx.binary('greater', cx.binary('offset', lower, 1.), point)))
    member = graph.every([inside, rows.expand(fields['particle_valid'], requests, size),
                          rows.equal(rows.expand(fields['material'], requests, size),
                                     rows.expand(fields['merge_material'], size)),
                          rows.expand(graph.equal(fields['reason'], 0), size)])
    error = graph.constant((requests, 1), 0.)
    for slot in reversed(range(size)):
        current = code.rows(slot, 1)
        owned = _conv.gather_static(cx, member, range(slot, requests * size, size))
        mask = graph.mul(owned, graph.positive(current))
        graph.op('where', error, current, mask)
    reject = graph.positive(error)
    cx.issue('copy', fields['reason'], cx.select(reject, error, cx.binary('copy', fields['reason'])))
    return rows.total(graph.mul(member, rows.expand(reject, size)), requests, size)


def _merge(graph, spec, digits):
    cx, fields = graph.cx, graph.cx.fields
    history = graph.join([fields[name] for name in BASE])
    cx.fields = dict(fields, history=history, volume=fields['reference_volume'], particle_id=digits,
                     count=fields['merge_count'], request_material=fields['merge_material'])
    start = len(cx.shapes)
    routes, merged, retired, variance = coarsen._routes(graph, spec)
    graph.release_except(start, (routes, merged, retired, variance))
    updates = coarsen._moments(graph, spec, routes, variance, start, (merged, retired))
    graph.release_except(start, (routes, merged, retired, *updates.values()))
    cx.fields = fields
    if 'group_id' in fields:
        histories, code = _blend(graph, routes)
        reject = _reject(graph, spec, code)
        accepted = graph.not_(reject)
        merged, retired = graph.mul(merged, accepted), graph.mul(retired, accepted)
        mapping = cx.select(reject, _original_mapping(graph), cx.binary('copy', fields['target_slot']))
        cx.issue('copy', fields['target_slot'], mapping)
        cx.issue('copy', fields['retired'], retired)
        for group, (live, axis, activation) in enumerate(histories):
            mask = graph.mul(merged, live)
            graph.op('where', fields['reference_direction'].cols(3 * group, 3), axis, mask)
            graph.op('where', fields['activation'].cols(group), activation, mask)
    updates['reference_volume'] = updates.pop('volume')
    for name, value in updates.items():
        graph.op('where', fields[name], value, merged)
    for name in STATE:
        if name in fields:
            field = fields[name]
            empty = -1 if name in ('particle_id', 'group_id', 'material_slot') else 0
            graph.op('where', field, graph.constant(field.shape, empty, cx.dtypes[field.slot]), retired)


def emit(cx, model, spec):
    graph = coarsen._Graph(cx)
    start = len(cx.shapes)
    fields = cx.fields
    for name in (*batch.SCRATCH, 'unhandled'):
        if name in fields:
            cx.issue('fill', fields[name], fields[name], 0)
    if 'particle_id' in fields:
        if 'group_id' in fields:
            absent = cx.binary('lt', fields['group_id'], 0)
            for group in range(absent.shape[1]):
                for name, width in [('activation', 1), ('reference_direction', 3)]:
                    part = fields[name].cols(group * width, width)
                    graph.op('where', part, graph.constant(part.shape, 0.), absent.cols(group))
        digits = _digits(graph, fields['particle_id'])
        if 'split_count' in fields:
            _split(graph, digits)
        elif 'merge_count' in fields:
            _merge(graph, spec, digits)
        else:
            cx.issue('copy', fields['target_slot'], _original_mapping(graph))
            cx.issue('fill', fields['retired'], fields['retired'], 0)
    elif 'split_count' in fields:
        if 'child_slot' in fields:
            cx.issue('fill', fields['child_slot'], fields['child_slot'], -1)
        bad = graph.not_(graph.equal(fields['split_count'], 0))
        cx.issue('copy', fields['unhandled'], graph.positive(graph.rows.total(bad, spec.nrequest)))
    elif 'merge_count' in fields:
        same = graph.mul(graph.same(fields['cell']), graph.same(fields['merge_material']))
        duplicate = cx.binary('ge', graph.rows.total(same, spec.nrequest), 2.)
        legal = graph.mul(cx.binary('ge', fields['merge_material'], 0), cx.binary('ge', fields['merge_count'], 1))
        reason = cx.select(legal, graph.constant(legal.shape, 1.), 2.)
        cx.issue('copy', fields['reason'], cx.select(duplicate, graph.constant(legal.shape, 3.), reason))
    graph.release_except(start, ())
    boundary = len(cx.ops)
    fiber.emit(cx, model)
    for name in ('slot_force', 'grid_force'):
        if name in fields:
            cx.issue('fill', fields[name], fields[name], 0.)
    if 'material_valid' in fields:
        inactive = cx.binary('lt', fields['material_valid'], 1)
        for name in ('piola', 'tau'):
            zero = cx.binary('fill', fields[name], 0.)
            fiber._write(cx, fields[name], zero, inactive)
            cx.release(zero)
        cx.release(inactive)
    return boundary


class _RemeshKernel(_BatchKernel):
    def prepare(self, data, material, particle_fraction, *, split=None, merge=None):
        if (split is None) == (merge is None) or (split is not None) != (self.mode == 'split'):
            raise ValueError('expected one request matching the built mode')
        names = BINDING.reads[-7:-3] if split is not None else BINDING.reads[-3:]
        values = dict(zip(names, split if split is not None else merge, strict=True))
        values.update(material=material, particle_fraction=particle_fraction)
        for name, (shape, dtype) in self.layout.items():
            if name not in values:
                values[name] = (getattr(data, name) if name in STATE or name == 'env_id'
                                else np.empty((data.nenv, *shape), dtype))
            elif dtype == np.int32:
                value = values[name]
                if value.dtype.kind != 'i' or value.min(initial=0) < -2147483648 or value.max(initial=0) > 2147483647:
                    raise ValueError('expected signed labels fitting int32')
                values[name] = value.astype(np.int32, copy=False)
        return Data(data.nenv, data.dtype, **values)

    def batches(self, data):
        live = data.group_id >= 0
        valid = data.particle_valid
        if (np.unique(data.env_id).size != data.nenv or (data.env_id < 0).any()
                or (data.particle_id[valid] < 0).any() or (data.group_id < -1).any()
                or (live & ~valid[..., None]).any() or (data.material_slot[~live] != -1).any()
                or (data.material_slot[live] < 0).any() or (data.material_slot[live] >= self.materials).any()):
            raise ValueError('invalid identity or material reference')
        for labels, mask in ((data.particle_id, valid), (data.group_id, live)):
            shape = (prod(labels.shape[:-1]), labels.shape[-1])
            if any(len(set(row[active])) != active.sum()
                   for row, active in zip(labels.reshape(shape), mask.reshape(shape), strict=True)):
                raise ValueError('duplicate live identity')
        if self.mode == 'merge' and not np.isfinite(data.particle_position[valid]).all():
            raise ValueError('nonfinite live position')
        validate_axes(data.reference_direction[live], data.activation[live])
        yield from super().batches(data)


def build(m, G=1, *, mode='merge', requests=1, width=2, fraction_shape=(), origin=(0, 0, 0), spacing=1.):
    """Specialize capacities only; every call supplies its own identities and requests."""
    fraction_shape = tuple(fraction_shape)
    if mode not in ('split', 'merge') or min(requests, width) < 0 or prod(fraction_shape) < 1:
        raise ValueError('invalid remesh mode or capacity')
    origin = np.asarray(origin, np.float32)
    spacing = np.asarray(spacing, np.float32)
    if (origin.shape != (3,) or spacing.shape not in ((), (3,)) or not np.isfinite(origin).all()
            or not np.isfinite(spacing).all() or spacing.min() <= 0):
        raise ValueError('expected finite xyz origin and positive spacing')
    size = batch.dimensions(m).nparticle
    spec = coarsen.Spec(size, requests, len(BASE), prod(fraction_shape), tuple(map(float, origin)),
                        tuple(map(float, np.broadcast_to(spacing, (3,)))))
    key = (__name__, G, mode, spec, width, fraction_shape)
    return m.cache(key, lambda: _build(m, G, mode, spec, width, fraction_shape))


def _build(model, groups, mode, spec, width, fraction_shape):
    cx = _conv.Context(groups)
    kinds = {'real': np.float32, 'int': np.int32, 'bool': np.bool_}
    layout = {field.name: (tile_shape(field, model, groups)[2:], kinds[field.kind]) for field in FIELDS}
    size = spec.nparticle
    split, merge = (spec.nrequest, 0) if mode == 'split' else (0, spec.nrequest)
    children = (split, width if mode == 'split' else 0)
    layout.update(material=((size,), np.int32), particle_fraction=((size, *fraction_shape), np.float32),
                  parent_slot=((split,), np.int32), split_count=((split,), np.int32), fraction=(children, np.float32),
                  offset=((*children, 3), np.float32), cell=((merge, 3), np.int32), merge_material=((merge,), np.int32),
                  merge_count=((merge,), np.int32), child_slot=(children, np.int32), unhandled=((), np.bool_),
                  target_slot=((size,), np.int32), retired=((size,), np.bool_), reason=((merge,), np.int32))
    reads, writes = BINDING.reads, BINDING.writes
    layout = {name: layout[name] for name in dict.fromkeys(reads + writes)}
    inputs = tuple(name for name in reads if prod(layout[name][0]))
    outputs = tuple(name for name in writes if prod(layout[name][0]))
    for name in dict.fromkeys(inputs + outputs):
        shape, dtype = layout[name]
        rows, cols = (shape[0], prod(shape[1:])) if shape else (1, 1)
        cx.fields[name] = cx.temp(rows, cols, nl.float32 if dtype == np.float32 else nl.int32)
    boundary = emit(cx, model, spec)
    cx.instructions['DMA'] = len(inputs) + len(outputs)
    shapes, types = tuple(cx.shapes), tuple(cx.dtypes)
    routing, response = tuple(cx.ops[:boundary]), tuple(cx.ops[boundary:])
    results = tuple(cx.fields[name].slot for name in outputs)
    in_shapes = tuple((128, groups, *layout[name][0]) for name in inputs)
    out_shapes = tuple((128, groups, *layout[name][0]) for name in outputs)
    count = len(inputs)

    @nki.jit
    def kernel(arg0=None, arg1=None, arg2=None, arg3=None, arg4=None, arg5=None, arg6=None, arg7=None,
               arg8=None, arg9=None, arg10=None, arg11=None, arg12=None, arg13=None, arg14=None, arg15=None,
               arg16=None, arg17=None, arg18=None, arg19=None, arg20=None, arg21=None, arg22=None, arg23=None,
               arg24=None):
        sources = (arg0, arg1, arg2, arg3, arg4, arg5, arg6, arg7, arg8, arg9, arg10, arg11, arg12,
                   arg13, arg14, arg15, arg16, arg17, arg18, arg19, arg20, arg21, arg22, arg23, arg24)
        slots = [nl.ndarray(shape, types[index], buffer=nl.sbuf) for index, shape in enumerate(shapes)]
        for index in range(count):
            nisa.dma_copy(dst=slots[index], src=sources[index].reshape(shapes[index]))
        for instruction in routing:
            if instruction[0] == 'bits':
                refine._execute(slots, (instruction,))
            else:
                coarsen._execute(slots, (instruction,))
        fiber._execute(slots, response)
        returned = []
        for port, index in enumerate(results):
            out = nl.ndarray(out_shapes[port], types[index], buffer=nl.shared_hbm)
            nisa.dma_copy(dst=out, src=slots[index].reshape(out_shapes[port]))
            returned.append(out)
        return tuple(returned)

    dtypes = tuple(np.float32 if layout[name][1] == np.float32 else np.int32 for name in inputs)
    result = _RemeshKernel(BINDING.segment, reads, writes, groups, cx.instructions, cx.peak,
                           kernel, in_shapes, dtypes, inputs, outputs)
    result.layout = layout
    result.mode = mode
    result.materials = len(group_materials(model, np.float32)[1])
    return result
