"""Conservative thermal remeshing on runtime particle IDs and material curves."""

from typing import NamedTuple

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.runtime import conv as _conv
from neuron_sim.mpm.thermal.mpm_heat_capacity_curve import kernel as curve
from neuron_sim.mpm.domain.mpm_thermal_remesh.static import BINDING
from neuron_sim.types import make_data_class

Result = NamedTuple('Result', [(name, np.ndarray) for name in BINDING.writes])
_Data = make_data_class(BINDING.reads + BINDING.writes)
_INTEGER = {'source_id', 'source_material', 'target_id', 'target_material', 'from_id', 'to_id'}
_EPS = 2.**-23


def _execute(slots, ops):
    for instruction in ops:
        kind, dest, left, right = instruction
        if kind in ('id_xor', 'spread'):
            dst = _conv._view(slots, dest)
            source = _conv._view(slots, left)
            column = _conv._view(slots, right).broadcast(3, dst.shape[3])
            nisa.tensor_tensor(dst=dst, data1=source, data2=column,
                               op=nl.bitwise_xor if kind == 'id_xor' else nl.multiply, engine=nisa.vector_engine)
        else:
            curve._execute(slots, (instruction,))


def _match(cx, labels, key):
    bits = cx.temp(*labels.shape, nl.int32)
    cx.ops.append(('id_xor', bits.ref(), labels.ref(), key.ref()))
    cx.instructions['Vector'] += 1
    hit = curve._op(cx, 'equal_scalar', bits, 0)
    cx.release(bits)
    return hit


def _sum(cx, values):
    total = cx.temp(1, 1)
    cx.issue('sum_cols', total, values)
    return total


def _accumulate(cx, target, mask, value):
    contribution = curve._op(cx, 'spread', mask, value)
    cx.issue('add', target, target, contribution)
    cx.release(contribution)


def _material(cx, material, knots, extra):
    fields = [field for knot in knots for field in knot]
    selected = curve._gather(cx, material, fields + extra)
    anchors = [curve._Anchor(*selected[start:start + 4]) for start in range(0, len(fields), 4)]
    return anchors, selected[len(fields):]


def _source(cx, knots, table):
    fields = cx.fields
    mass = fields['source_mass']
    active = cx.binary('greater', mass, cx.binary('fill', mass, 0.))
    temperature = cx.select(active, fields['source_temperature'], 0.)
    extra = [fields['reference_enthalpy'], *(table.cols(index) for index in range(len(knots)))]
    anchors, values = _material(cx, fields['source_material'], knots, extra)
    index, anchor = curve._locate(cx, anchors, temperature)
    partial, _ = curve._integrate(cx, anchor, temperature)
    base = values[1]
    for col, value in enumerate(values[2:], 1):
        cx.issue('copy_if', base, value, curve._op(cx, 'equal_scalar', index, float(col)))
    relative = cx.select(active, cx.binary('add', base, partial), 0.)
    specific = cx.select(active, cx.binary('add', relative, values[0]), 0.)
    return relative, specific, temperature


def _temperature(cx, knots, mass, heat, donors, donor_temp):
    anchors, (reference,) = _material(cx, cx.fields['target_material'], knots, [cx.fields['reference_temperature']])
    occupied = cx.binary('greater', mass, cx.binary('fill', mass, 0.))
    origin, first = curve._locate(cx, anchors, reference)
    partial, local = curve._integrate(cx, first, reference)
    increment = curve._divide(cx, heat, cx.select(occupied, mass, 1.))
    relative = cx.binary('add', partial, increment)
    index, target = curve._locate(cx, anchors, relative, first.cumulative)
    offset = cx.binary('sub', relative, cx.binary('sub', target.cumulative, first.cumulative))
    same = curve._op(cx, 'equal', origin, index)
    final = curve._invert(cx, target, same, reference, local, increment, offset)
    cx.issue('copy_if', final, reference, curve._op(cx, 'equal_scalar', heat, 0.))
    cx.issue('copy_if', final, donor_temp, curve._op(cx, 'equal_scalar', donors, 1.))
    return cx.select(occupied, final, 0.)


def emit(cx):
    fields = cx.fields
    mass, expected, fraction = (fields[key] for key in ('source_mass', 'target_mass', 'fraction'))
    zero = cx.binary('fill', fields['reference_enthalpy'], 0.)
    knots, table = curve._tables(cx, fields['knot_temperature'], fields['specific_heat'],
                                 fields['reference_temperature'], zero)
    relative, specific, temperature = _source(cx, knots, table)
    used = cx.binary('fill', mass, 0.)
    received, enthalpy, heat, donors, donor_temp = [cx.binary('fill', expected, 0.) for _ in range(5)]
    weights, energies = cx.temp(*fraction.shape), cx.temp(*fraction.shape)
    source_zero = cx.binary('fill', mass, 0.)
    for edge in range(fraction.shape[1]):
        src = _match(cx, fields['source_id'], fields['from_id'].cols(edge))
        dst = _match(cx, fields['target_id'], fields['to_id'].cols(edge))
        share = curve._op(cx, 'spread', src, fraction.cols(edge))
        cx.issue('add', used, used, share)
        weighted = cx.binary('mul', mass, share)
        weight, energy = weights.cols(edge), energies.cols(edge)
        cx.issue('sum_cols', weight, weighted)
        _accumulate(cx, received, dst, weight)
        thermal = cx.temp(1, 1)
        for target, value, amount in ((enthalpy, specific, energy), (heat, relative, thermal)):
            product = cx.binary('mul', weighted, value)
            cx.issue('sum_cols', amount, product)
            _accumulate(cx, target, dst, amount)
            cx.release(product)
        cx.release(thermal)
        positive = cx.binary('greater', weighted, source_zero)
        count = _sum(cx, positive)
        hit = curve._op(cx, 'spread', dst, count)
        cx.issue('add', donors, donors, hit)
        selected = cx.select(positive, temperature, 0.)
        donor = _sum(cx, selected)
        cx.ops.append(('material_copy', donor_temp.ref(), donor.ref(), hit.ref()))
        cx.instructions['Vector'] += 1
        for tile in (src, dst, share, weighted, positive, count, hit, selected, donor):
            cx.release(tile)

    final = _temperature(cx, knots, received, heat, donors, donor_temp)
    unused = cx.binary('sub', cx.binary('fill', used, 1.), used)
    remaining = cx.binary('mul', mass, cx.select(cx.binary('ge', unused, 0.), unused, 0.))
    valid = cx.binary('le', used, 1. + _EPS)
    scale = cx.select(cx.binary('ge', donors, 1.), donors, 1.)
    bound = cx.binary('mul', cx.binary('scale', scale, _EPS), expected)
    error = cx.binary('mask_bits', cx.binary('sub', received, expected), 0x7fffffff)
    agrees = curve._op(cx, 'at_least', bound, error)
    fields.update(remaining_mass=cx.select(valid, remaining, -1.),
                  remaining_enthalpy=cx.binary('mul', remaining, specific),
                  received_mass=cx.select(agrees, received, -1.), target_enthalpy=enthalpy, target_temperature=final,
                  transfer_mass=weights, transfer_enthalpy=energies, moved_mass=_sum(cx, weights),
                  moved_enthalpy=_sum(cx, energies))


def build(m=None, G=1, *, nsource, ntarget, nedge, nmaterial, nknot):
    sizes = nsource, ntarget, nedge, nmaterial, nknot
    if any(type(size) is not int or size < 1 for size in sizes) or nknot < 2:
        raise ValueError('expected positive physical dimensions and at least two knots')
    if m is not None:
        return m.cache((__name__, G, *sizes), lambda: build(G=G, nsource=nsource, ntarget=ntarget, nedge=nedge,
                                                           nmaterial=nmaterial, nknot=nknot))
    cx = _conv.Context(G)
    tails = [(1, nsource)] * 4 + [(1, ntarget)] * 3 + [(1, nedge)] * 3 + [(nmaterial, nknot)] * 2 + [(nmaterial, 1)] * 2
    dtypes = tuple(np.int32 if name in _INTEGER else np.float32 for name in BINDING.reads)
    for name, tail, dtype in zip(BINDING.reads, tails, dtypes, strict=True):
        cx.fields[name] = cx.temp(*tail, nl.int32 if dtype == np.int32 else nl.float32)
    emit(cx)
    shapes, types, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    outputs = tuple(cx.fields[name].slot for name in BINDING.writes)
    cx.instructions['DMA'] += len(tails) + len(outputs)
    if cx.slot_bytes > _conv.CAPACITY:
        raise _conv.CapacityError('thermal remesh exceeds static SBUF capacity')

    @nki.jit
    def kernel(source_id, source_material, source_mass, source_temperature, target_id, target_material, target_mass,
               from_id, to_id, fraction, knot_temperature, specific_heat, reference_temperature, reference_enthalpy):
        slots = [nl.ndarray(shape, types[index], buffer=nl.sbuf) for index, shape in enumerate(shapes)]
        inputs = (source_id, source_material, source_mass, source_temperature, target_id, target_material, target_mass,
                  from_id, to_id, fraction, knot_temperature, specific_heat, reference_temperature, reference_enthalpy)
        for index, source in enumerate(inputs):
            nisa.dma_copy(dst=slots[index], src=source)
        _execute(slots, ops)
        results = []
        for index in outputs:
            output = nl.ndarray(shapes[index], types[index], buffer=nl.shared_hbm)
            nisa.dma_copy(dst=output, src=slots[index])
            results.append(output)
        return tuple(results)

    return _conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions, cx.slot_bytes,
                        kernel, shapes[:len(tails)], dtypes)


def _check_plan(source_id, source_material, target_id, target_material, from_id, to_id, fraction):
    for env in range(len(fraction)):
        maps = []
        for labels, materials in ((source_id, source_material), (target_id, target_material)):
            entries = [(key, value) for key, value in zip(labels[env], materials[env], strict=True) if key >= 0]
            mapping = dict(entries)
            if len(mapping) != len(entries) or (labels[env] < -1).any():
                raise ValueError('expected unique nonnegative particle IDs or -1 padding')
            maps.append(mapping)
        seen = set()
        for edge in np.flatnonzero(fraction[env]):
            source, target = from_id[env, edge], to_id[env, edge]
            if (source, target) in seen or source not in maps[0] or target not in maps[1]:
                raise ValueError('duplicate or unknown transfer edge')
            if maps[0][source] != maps[1][target]:
                raise ValueError('incompatible materials')
            seen.add((source, target))


def run(source_id, source_material, source_mass, source_temperature, target_id, target_material, target_mass,
        from_id, to_id, fraction, knot_temperature, specific_heat, reference_temperature, reference_enthalpy):
    """Validate the prescribed graph, launch physical batches and trim empty axes."""
    particles = (source_id, source_material, source_mass, source_temperature, target_id, target_material, target_mass,
                 from_id, to_id, fraction)
    tables = knot_temperature, specific_heat, reference_temperature, reference_enthalpy
    for name, field in zip(BINDING.reads, (*particles, *tables), strict=True):
        if name in _INTEGER:
            if field.dtype.kind != 'i':
                raise TypeError('expected signed integer IDs and materials')
            if field.size and (field.min() < -2147483648 or field.max() > 2147483647):
                raise ValueError('labels must fit int32 ports')
        elif field.dtype != np.float32:
            raise TypeError('expected float32 inputs')
    for base, group in ((source_mass, particles[:4]), (target_mass, particles[4:7]), (fraction, particles[7:])):
        if base.ndim != 2 or len(base) != len(source_mass) or any(item.shape != base.shape for item in group):
            raise ValueError('expected matching batched fields')
    if knot_temperature.ndim != 2 or knot_temperature.shape != specific_heat.shape:
        raise ValueError('expected matching material curves')
    materials, knots = knot_temperature.shape
    if any(item.shape != (materials,) for item in tables[2:]) or not all(np.isfinite(item).all() for item in tables):
        raise ValueError('expected finite material data and one reference per material')
    if (knot_temperature[:, 1:] <= knot_temperature[:, :-1]).any() or (specific_heat <= 0).any():
        raise ValueError('expected strictly increasing knots and positive specific heat')
    for labels, mass in ((source_id, source_mass), (target_id, target_mass)):
        if not np.isfinite(mass).all() or (mass < 0).any() or (mass[labels == -1] != 0).any():
            raise ValueError('expected finite nonnegative mass and zero padding')
    if not np.isfinite(fraction).all() or ((fraction < 0) | (fraction > 1)).any():
        raise ValueError('invalid transfer fraction')
    active = source_mass > 0
    if not np.isfinite(source_temperature[active]).all():
        raise ValueError('expected finite particle state')
    if ((source_material[active] < 0) | (source_material[active] >= materials)).any():
        raise ValueError('material index out of range')
    _check_plan(source_id, source_material, target_id, target_material, from_id, to_id, fraction)
    nenv = len(source_mass)
    widths = source_mass.shape[1], target_mass.shape[1], fraction.shape[1]
    sources, targets, edges = (max(1, width) for width in widths)
    kernel = build(nsource=sources, ntarget=targets, nedge=edges, nmaterial=materials, nknot=knots)
    padded = [item if item.shape[1] else np.full((nenv, 1), -1 if item.dtype.kind == 'i' else 0, item.dtype)
              for item in particles]
    shared = [np.broadcast_to(item, (nenv, *item.shape)) for item in tables]
    sizes = [sources] * 2 + [targets] * 3 + [edges] * 2
    outputs = [np.empty((nenv, width), np.float32) for width in sizes] + [np.empty(nenv, np.float32) for _ in range(2)]
    result = kernel.simulate(_Data(nenv, np.float32, *padded, *shared, *outputs))
    if (result.remaining_mass < 0).any():
        raise ValueError('source mass consumed more than once')
    if (result.received_mass < 0).any():
        raise ValueError('target mass disagrees with transfers')
    logical = [widths[0]] * 2 + [widths[1]] * 3 + [widths[2]] * 2
    trimmed = [getattr(result, name)[:, :width] for name, width in zip(BINDING.writes[:7], logical, strict=True)]
    return Result(*trimmed, result.moved_mass, result.moved_enthalpy)
