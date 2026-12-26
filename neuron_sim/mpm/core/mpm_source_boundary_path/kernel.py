"""Resident moving-source integration and constrained thermal MPM steps."""

from collections import namedtuple
from dataclasses import dataclass, field
from math import prod

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.runtime import conv as _conv
from neuron_sim.mpm.thermal.mpm_heat_capacity_curve import kernel as curve
from neuron_sim.mpm.thermal.mpm_heat_transfer.kernel import _conduct, _positive
from neuron_sim.mpm.thermal.mpm_moving_heat.kernel import _expand, execute_ops
from neuron_sim.mpm.core.mpm_source_boundary_path.static import BINDING, MIDPOINTS
from neuron_sim.types import make_data_class

SourceBoundaryPath = namedtuple('SourceBoundaryPath', BINDING.writes)
_Data = make_data_class(BINDING.reads + BINDING.writes)
_READS = tuple(name for name in BINDING.reads if name != 'grid_shape')
_INTS = {'valid', 'material', 'neighbor_valid', 'node_index', 'enabled', 'material_mask', 'fixed'}


@dataclass(frozen=True)
class Model:
    grid_shape: tuple
    nparticle: int
    nneighbor: int
    nmaterial: int
    nknot: int
    nsource: int
    nstep: int
    _kernels: dict = field(default_factory=dict, compare=False, repr=False)

    def cache(self, key, factory):
        if key not in self._kernels:
            self._kernels[key] = factory()
        return self._kernels[key]


def _execute(slots, ops):
    for op, dest, source, arg in ops:
        if op in ('minimum', 'maximum'):
            func = nl.minimum if op == 'minimum' else nl.maximum
            nisa.tensor_tensor(dst=_conv._view(slots, dest), data1=_conv._view(slots, source),
                               data2=_conv._view(slots, arg), op=func, engine=nisa.vector_engine)
        elif op == 'row':
            tile = slots[source[0]]
            nisa.tensor_copy(dst=_conv._view(slots, dest), src=tile.reshape((128, tile.shape[1], 1, tile.shape[2])),
                             engine=nisa.vector_engine)
        elif op == 'expand':
            execute_ops(slots, ((op, dest, source, arg),))
        else:
            curve._execute(slots, ((op, dest, source, arg),))


def _row(cx, column):
    result = cx.temp(1, column.shape[0])
    cx.ops.append(('row', result.ref(), column.ref(), None))
    cx.instructions['Vector'] += 1
    return result


def _sum(cx, values):
    result = cx.temp(values.shape[0], 1)
    cx.issue('sum_cols', result, values)
    return result


def _accumulate(cx, terms):
    terms = iter(terms)
    result = cx.binary('copy', next(terms))
    for term in terms:
        cx.issue('add', result, result, term)
    return result


def _path(cx, stops, shape, active):
    fields = cx.fields
    enabled = fields['enabled']
    sources = enabled.shape[0]
    rows = sources * len(stops)

    def repeat(value):
        target = cx.temp(rows, 1)
        for step in range(len(stops)):
            cx.issue('copy', target.rows(step * sources, sources), value)
        return target

    duration = _expand(cx, stops[-1], enabled.shape)
    on, off, power, radius = (cx.select(enabled, fields[key], 0.) for key in ('on_time', 'off_time', 'power', 'radius'))
    left, right = cx.temp(rows, 1), cx.temp(rows, 1)
    previous = cx.binary('fill', stops[0], 0.)
    for step, stop in enumerate(stops):
        begin = curve._op(cx, 'maximum', on, _expand(cx, previous, on.shape))
        finish = curve._op(cx, 'minimum', off, _expand(cx, stop, off.shape))
        cx.issue('copy', left.rows(step * sources, sources), begin)
        cx.issue('copy', right.rows(step * sources, sources), curve._op(cx, 'maximum', begin, finish))
        previous = stop
    watts = repeat(power)
    fields['supplied_heat'] = cx.binary('mul', watts, cx.binary('sub', right, left))
    axes, cuts = [], []
    for axis, count in enumerate(shape):
        start, end = (cx.select(enabled, fields[key].cols(axis), 0.) for key in ('start', 'end'))
        speed = curve._divide(cx, cx.binary('sub', end, start), duration)
        axes.append((repeat(start), repeat(speed)))
        still = curve._op(cx, 'equal_scalar', speed, 0.)
        safe = cx.select(still, cx.binary('fill', speed, 1.), speed)
        for index in range(count):
            plane = cx.binary('scale', fields['spacing'].cols(axis), float(index))
            cx.issue('add', plane, fields['origin'].cols(axis), plane)
            distance = cx.binary('sub', _expand(cx, plane, start.shape), start)
            crossing = curve._divide(cx, distance, safe)
            cut = cx.select(still, cx.binary('fill', crossing, 0.), crossing)
            for order, prior in enumerate(cuts):
                cuts[order] = curve._op(cx, 'minimum', prior, cut)
                cut = curve._op(cx, 'maximum', prior, cut)
            cuts.append(cut)
    samples = rows, (len(cuts) + 1) * len(MIDPOINTS)
    times, portion = cx.temp(*samples), cx.temp(*samples)
    for piece in range(len(cuts) + 1):
        stop = right
        if piece < len(cuts):
            stop = curve._op(cx, 'minimum', right, curve._op(cx, 'maximum', left, repeat(cuts[piece])))
        width = cx.binary('sub', stop, left)
        part = cx.binary('scale', cx.binary('mul', watts, width), 1. / len(MIDPOINTS))
        for sample, fraction in enumerate(MIDPOINTS):
            column = piece * len(MIDPOINTS) + sample
            cx.issue('add', times.cols(column), left, cx.binary('scale', width, fraction))
            cx.issue('copy', portion.cols(column), part)
        left = stop
    centers = []
    for start, speed in axes:
        center = _expand(cx, speed, samples)
        cx.issue('mul', center, center, times)
        origin = _expand(cx, start, samples)
        cx.issue('add', center, origin, center)
        cx.release(origin)
        centers.append(center)
    cx.release(times)
    squared = _expand(cx, repeat(cx.binary('mul', radius)), samples)
    sizes = cx.select(active, fields['volume'], 0.)
    weights = []
    for particle in range(active.shape[1]):
        allowed = cx.binary('fill', power, 0.)
        for material in range(fields['material_mask'].shape[1]):
            match = curve._op(cx, 'equal_scalar', fields['material'].cols(particle), material)
            size = cx.select(match, sizes.cols(particle), 0.)
            permitted = cx.select(fields['material_mask'].cols(material), _expand(cx, size, power.shape), 0.)
            cx.issue('add', allowed, allowed, permitted)
        distance = cx.binary('fill', squared, 0.)
        for axis, center in enumerate(centers):
            point = cx.select(active.cols(particle), fields['position'].rows(particle, 1).cols(axis), 0.)
            delta = _expand(cx, point, samples)
            cx.issue('sub', delta, delta, center)
            cx.issue('mul', delta, delta)
            cx.issue('add', distance, distance, delta)
            cx.release(delta)
        cx.issue('sub', distance, squared, distance)
        zero = cx.binary('fill', distance, 0.)
        support = curve._op(cx, 'maximum', distance, zero)
        cx.release(distance)
        cx.release(zero)
        size = _expand(cx, repeat(allowed), samples)
        cx.issue('mul', support, support, size)
        cx.release(size)
        weights.append(support)
    for tile in (*centers, squared):
        cx.release(tile)
    total = _accumulate(cx, weights)
    hit = _positive(cx, total)
    fields['unabsorbed_heat'] = _sum(cx, cx.select(hit, cx.binary('fill', portion, 0.), portion))
    deposits = cx.temp(rows, len(weights))
    inverse = curve._divide(cx, cx.binary('fill', total, 1.), cx.select(hit, total, 1.))
    for particle, weight in enumerate(weights):
        cx.issue('mul', weight, weight, inverse)
        cx.issue('mul', weight, weight, portion)
        cx.issue('sum_cols', deposits.cols(particle), weight)
        cx.release(weight)
    for tile in (inverse, total, portion, hit):
        cx.release(tile)
    fields['source_particle_heat'] = deposits
    return deposits


def _stencil(cx, active, nodes):
    fields = cx.fields
    weight = fields['weight']
    keep = cx.select(fields['neighbor_valid'], _positive(cx, weight), 0.)
    positive = cx.select(keep, weight, 0.)
    total = _sum(cx, positive)
    share = curve._divide(cx, positive, _expand(cx, cx.select(_positive(cx, total), total, 1.), weight.shape))
    fractions = cx.temp(nodes, active.shape[1])
    imposed = cx.binary('fill', active, 0.)
    full = cx.select(active, _row(cx, _positive(cx, total)), 0.)
    targets = _expand(cx, cx.select(fields['fixed'], fields['fixed_temperature'], 0.), fractions.shape)
    for node in range(nodes):
        match = curve._op(cx, 'equal_scalar', fields['node_index'], node)
        amount = _row(cx, _sum(cx, cx.select(match, share, 0.)))
        cx.issue('mul', fractions.rows(node, 1), amount, active)
        cx.issue('copy_if', imposed, targets.rows(node, 1), _positive(cx, amount))
    for node in range(nodes):
        equal = curve._op(cx, 'equal', imposed, targets.rows(node, 1))
        pinned = cx.select(_expand(cx, fields['fixed'].rows(node, 1), active.shape), equal, 0.)
        cx.issue('mul', full, full, cx.select(_positive(cx, fractions.rows(node, 1)), pinned, 1.))
    return fractions, targets, full, imposed


def _thermal(cx, active, targets):
    fields = cx.fields
    mass = cx.select(active, fields['mass'], 1.)
    knots, specific, ref, base = (fields[key] for key in curve.BINDING.reads[-4:])
    table, enthalpies = curve._tables(cx, knots, specific, ref, base)
    selected = curve._gather(cx, fields['material'], [item for knot in table for item in knot] + [ref, base])
    particles = [curve._Anchor(*selected[4 * col:4 * col + 4]) for col in range(len(table))]
    reference, baseline = selected[-2:]
    baseline = cx.binary('mul', baseline, mass)
    source, first = curve._locate(cx, particles, reference)
    partial, local = curve._integrate(cx, first, reference)
    expanded = [curve._Anchor(*(_expand(cx, item, targets.shape) for item in knot)) for knot in particles]
    goal_index, anchor = curve._locate(cx, expanded, targets)
    area, _ = curve._integrate(cx, anchor, targets)
    levels = curve._gather(cx, fields['material'], [enthalpies.cols(col) for col in range(len(table))])
    energy = _expand(cx, levels[0], targets.shape)
    for col, level in enumerate(levels[1:], 1):
        cx.issue('copy_if', energy, _expand(cx, level, targets.shape), curve._op(cx, 'equal_scalar', goal_index, col))
    goal = cx.binary('mul', cx.binary('add', energy, area), _expand(cx, mass, targets.shape))

    def invert(state, capacity=False):
        heat = cx.binary('sub', state, baseline)
        increment = curve._divide(cx, heat, mass)
        relative = cx.binary('add', partial, increment)
        index, target = curve._locate(cx, particles, relative, first.cumulative)
        offset = cx.binary('sub', relative, cx.binary('sub', target.cumulative, first.cumulative))
        same = curve._op(cx, 'equal', source, index)
        final = curve._invert(cx, target, same, reference, local, increment, offset)
        temperature = cx.select(active, cx.select(curve._op(cx, 'equal_scalar', heat, 0.), reference, final), 0.)
        if not capacity:
            return temperature
        _, specific = curve._integrate(cx, target, temperature)
        return temperature, cx.select(active, cx.binary('mul', specific, mass), 0.)

    return goal, invert


def emit(cx, shape):
    fields = cx.fields
    mass, times = fields['mass'], fields['substep_dt']
    rounds, nodes = times.shape[1], prod(shape)
    particles, sources = mass.shape[1], fields['power'].shape[0]
    active = cx.select(fields['valid'], _positive(cx, mass), 0.)
    cx.issue('mul', active, active, _positive(cx, fields['volume']))
    stops = [times.cols(0)]
    for step in range(1, rounds):
        stops.append(cx.binary('add', stops[-1], times.cols(step)))
    deposits = _path(cx, stops, shape, active)
    fractions, targets, full, imposed = _stencil(cx, active, nodes)
    goal, invert = _thermal(cx, active, targets)
    occupied = _positive(cx, _sum(cx, fractions))
    pinned = cx.select(fields['fixed'], occupied, 0.)
    clamp = _expand(cx, pinned, fractions.shape)
    imposed_energy = cx.binary('fill', mass, 0.)
    for node in range(nodes):
        cx.issue('copy_if', imposed_energy, goal.rows(node, 1), _positive(cx, fractions.rows(node, 1)))
    initial = cx.select(active, fields['enthalpy'], 0.)
    state = initial
    grids, flows, reactions = (cx.temp(rounds * nodes, 1) for _ in range(3))
    energies, temperatures = cx.temp(rounds, particles), cx.temp(rounds, particles)
    for step in range(rounds):
        absorbed = _accumulate(cx, (deposits.rows(step * sources + source, 1) for source in range(sources)))
        state = cx.binary('add', state, absorbed)
        temp, capacity = invert(state, True)
        amount = cx.binary('mul_rows', fractions, capacity)
        total = _sum(cx, amount)
        safe = cx.select(occupied, total, 1.)
        grid = grids.rows(step * nodes, nodes)
        mean = curve._divide(cx, _sum(cx, cx.binary('mul_rows', amount, temp)), safe)
        cx.issue('copy', grid, mean)
        cx.issue('copy_if', grid, fields['fixed_temperature'], pinned)
        internal = flows.rows(step * nodes, nodes)
        fields.update(dt=times.cols(step), conduction_heat=internal)
        _conduct(cx, shape, grid, occupied)
        free = curve._divide(cx, amount, _expand(cx, safe, fractions.shape))
        cx.issue('mul', free, free, _expand(cx, internal, fractions.shape))
        difference = cx.binary('sub', goal, _expand(cx, state, fractions.shape))
        fixed = cx.select(clamp, cx.binary('mul', fractions, difference), 0.)
        reaction = cx.binary('sub', _sum(cx, fixed), internal)
        cx.issue('copy', reactions.rows(step * nodes, nodes), cx.select(pinned, reaction, 0.))
        received = cx.select(clamp, fixed, free)
        change = _accumulate(cx, (received.rows(node, 1) for node in range(nodes)))
        state = cx.select(full, imposed_energy, cx.binary('add', state, change))
        final = cx.select(full, imposed, invert(state))
        cx.issue('copy', energies.rows(step, 1), cx.select(active, state, fields['enthalpy']))
        cx.issue('copy', temperatures.rows(step, 1), final)
    fields.update(particle_enthalpy=cx.binary('copy', energies.rows(rounds - 1, 1)), particle_temperature=final,
                  input_heat=_sum(cx, _row(cx, _sum(cx, deposits))), fixed_heat=_sum(cx, _row(cx, reactions)),
                  enthalpy_change=_sum(cx, cx.binary('sub', state, initial)), grid_temperature=grids,
                  conduction_heat=flows, step_fixed_heat=reactions, step_enthalpy=energies,
                  step_temperature=temperatures)


def build(m, G=1):
    shape = m.grid_shape
    sizes = m.nparticle, m.nneighbor, m.nmaterial, m.nknot, m.nsource, m.nstep
    nparticle, nneighbor, nmaterial, nknot, nsource, nstep = sizes
    if len(shape) != 3 or min(*shape, *sizes) < 1 or nknot < 2:
        raise ValueError('expected positive capacities and at least two knots')
    particle, slot, source, node = (1, nparticle), (nparticle, nneighbor), (nsource, 1), (prod(shape), 1)
    tails = ((nparticle, 3), *(particle,) * 5, *(slot,) * 3, *((nmaterial, nknot),) * 2, *((nmaterial, 1),) * 2,
             (1, 3), (1, nstep), (nsource, 3), (nsource, 3), source, source, (nsource, nmaterial),
             source, source, source, (1, 3), (1, 3), node, node)
    cx = _conv.Context(G)
    for name, tail in zip(_READS, tails, strict=True):
        cx.fields[name] = cx.temp(*tail, nl.int32 if name in _INTS else nl.float32)
    emit(cx, shape)
    indices = tuple(cx.fields[key].slot for key in BINDING.writes)
    shapes, types, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    cx.instructions['DMA'] = len(_READS) + len(indices)
    if cx.slot_bytes > _conv.CAPACITY:
        raise _conv.CapacityError(f'{cx.slot_bytes} bytes/partition')

    @nki.jit
    def kernel(position, mass, volume, material, valid, enthalpy, node_index, weight, neighbor_valid,
               knot_temperature, specific_heat, reference_temperature, reference_enthalpy, conductance,
               substep_dt, start, end, radius, power, material_mask, on_time, off_time, enabled,
               origin, spacing, fixed, fixed_temperature):
        inputs = (position, mass, volume, material, valid, enthalpy, node_index, weight, neighbor_valid,
                  knot_temperature, specific_heat, reference_temperature, reference_enthalpy, conductance,
                  substep_dt, start, end, radius, power, material_mask, on_time, off_time, enabled,
                  origin, spacing, fixed, fixed_temperature)
        slots = [nl.ndarray(shape, types[index], buffer=nl.sbuf) for index, shape in enumerate(shapes)]
        for index, value in enumerate(inputs):
            nisa.dma_copy(dst=slots[index], src=value)
        _execute(slots, ops)
        outputs = []
        for index in indices:
            output = nl.ndarray(shapes[index], nl.float32, buffer=nl.shared_hbm)
            nisa.dma_copy(dst=output, src=slots[index])
            outputs.append(output)
        return tuple(outputs)

    dtypes = tuple(np.int32 if name in _INTS else np.float32 for name in _READS)
    return _conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions, cx.slot_bytes,
                        kernel, shapes[:len(_READS)], dtypes, input_names=_READS)


def prepare(position, mass, volume, material, valid, enthalpy, node_index, weight, neighbor_valid,
            knot_temperature, specific_heat, reference_temperature, reference_enthalpy, grid_shape,
            conductance, substep_dt, start, end, radius, power, material_mask, *, on_time=0, off_time=None,
            enabled=True, origin=0, spacing=1, fixed=None, fixed_temperature=None):
    nenv, particles = mass.shape
    materials, knots = knot_temperature.shape
    if np.shape(grid_shape) != (3,) or np.asarray(grid_shape).dtype.kind not in 'iu' or min(grid_shape) < 1:
        raise ValueError('expected three positive grid dimensions')
    shape = tuple(map(int, grid_shape))
    sources, nodes = power.shape[1], prod(shape)
    times = np.asarray(substep_dt, np.float32)
    if (times.ndim not in (1, 2) or not times.shape[-1] or not np.isfinite(times).all()
            or (times < 0).any() or not (times > 0).any(axis=-1).all()):
        raise ValueError('invalid time schedule')
    rounds = times.shape[-1]
    tables = knot_temperature, specific_heat, reference_temperature, reference_enthalpy
    if any(value.dtype != np.float32 for value in (position, mass, volume, enthalpy, weight, start, end,
                                                   radius, power, *tables)):
        raise TypeError('expected float32 fields')
    if (fixed is None) != (fixed_temperature is None):
        raise ValueError('expected paired node constraints')
    if fixed is None:
        fixed = np.zeros((nenv, nodes), bool)
        fixed_temperature = np.zeros((nenv, nodes), np.float32)
    if (fixed.shape != (nenv, nodes) or fixed_temperature.shape != fixed.shape
            or position.shape != (*mass.shape, 3) or weight.ndim != 3 or weight.shape[:2] != mass.shape
            or not node_index.shape == weight.shape == neighbor_valid.shape
            or any(value.shape != mass.shape for value in (volume, material, valid, enthalpy))
            or power.shape != (nenv, sources) or radius.shape != power.shape or start.shape != (*power.shape, 3)
            or end.shape != start.shape or material_mask.shape != (*power.shape, materials)):
        raise ValueError('inconsistent particle, source or grid shapes')
    if (any(np.asarray(mask).dtype != np.bool_ for mask in (fixed, valid, neighbor_valid, enabled, material_mask))
            or node_index.dtype.kind not in 'iu' or material.dtype.kind not in 'iu'):
        raise TypeError('expected boolean masks and integer indices')
    if (specific_heat.shape != knot_temperature.shape or reference_temperature.shape != (materials,)
            or reference_enthalpy.shape != (materials,) or not all(np.isfinite(value).all() for value in tables)
            or (specific_heat <= 0).any() or (knot_temperature[:, 1:] <= knot_temperature[:, :-1]).any()):
        raise ValueError('invalid calorimetry tables')
    active = valid & (mass > 0) & (volume > 0)
    slots = active[..., None] & neighbor_valid
    if not all(np.isfinite(value[active]).all() for value in (position, mass, volume, enthalpy)) or not np.isfinite(
            weight[slots]).all():
        raise ValueError('nonfinite particle or slot')
    if (active & ((material < 0) | (material >= materials))).any():
        raise IndexError('material outside table')
    if (slots & (weight > 0) & ((node_index < 0) | (node_index >= nodes))).any():
        raise IndexError('active slot outside grid')
    if not weight.shape[2]:
        node_index = np.zeros((*mass.shape, 1), np.int32)
        weight = np.zeros(node_index.shape, np.float32)
        neighbor_valid = np.zeros(node_index.shape, bool)
    if not sources:
        start = end = np.zeros((nenv, 1, 3), np.float32)
        radius = power = np.zeros((nenv, 1), np.float32)
        material_mask = np.zeros((nenv, 1, materials), bool)
        on_time, off_time, enabled = 0, 0, False
    model = Model(shape, particles, weight.shape[2], materials, knots, power.shape[1], rounds)
    shared = [np.broadcast_to(value, (nenv, *value.shape)) for value in tables]
    geometry = [np.broadcast_to(np.asarray(value, np.float32), (nenv, 3)) for value in (conductance, origin, spacing)]
    windows = [np.broadcast_to(np.asarray(value, np.float32), power.shape) for value in
               (on_time, np.finfo(np.float32).max if off_time is None else off_time)]
    windows.append(np.broadcast_to(enabled, power.shape))
    if not np.isfinite(geometry).all() or (geometry[0] < 0).any() or (geometry[2] <= 0).any():
        raise ValueError('invalid grid geometry or conductance')
    on, off, live = windows
    if (not all(np.isfinite(value[live]).all() for value in (start, end, radius, power, on, off))
            or ((radius <= 0) & live).any() or ((on > off) & live).any()):
        raise ValueError('invalid source or window')
    source = rounds, power.shape[1]
    tails = ((particles,), (particles,), (), (), (), source, source, (*source, particles),
             *((rounds, nodes),) * 3, *((rounds, particles),) * 2)
    outputs = [np.empty((nenv, *tail), np.float32) for tail in tails]
    data = _Data(nenv, np.float32, position, mass, volume, material, valid, enthalpy, node_index, weight,
                 neighbor_valid, *shared, np.broadcast_to(grid_shape, (nenv, 3)), geometry[0],
                 np.broadcast_to(times, (nenv, rounds)),
                 start, end, radius, power, material_mask, *windows, *geometry[1:], fixed, fixed_temperature, *outputs)
    return model, data


def run(position, mass, volume, material, valid, enthalpy, node_index, weight, neighbor_valid,
        knot_temperature, specific_heat, reference_temperature, reference_enthalpy, grid_shape,
        conductance, substep_dt, start, end, radius, power, material_mask, *, on_time=0, off_time=None,
        enabled=True, origin=0, spacing=1, fixed=None, fixed_temperature=None):
    model, data = prepare(**locals())
    result, _ = _conv.run_segment(model, data, BINDING.segment)
    values = [getattr(result, name) for name in BINDING.writes]
    if not power.shape[1]:
        values[5:8] = [value[:, :, :0] for value in values[5:8]]
    return SourceBoundaryPath(*values)
