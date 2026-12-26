"""MPM return projection in the moving frame of each dynamic material."""

from collections import namedtuple
from math import isfinite
from types import SimpleNamespace

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.runtime import conv as _conv
from neuron_sim.primitives.prim_recip import emit_recip_or
from neuron_sim.primitives.prim_rsqrt import emit_rsqrt
from neuron_sim.types import Binding

BINDING = Binding('mpm_return_energy_limit', ('velocity', 'mass', 'material', 'updated', 'budget'),
                  ('velocity', 'center_velocity', 'internal_before', 'internal_after', 'energy_before',
                   'energy_after', 'removed_energy', 'scale', 'limited'))
ReturnEnergyLimit = namedtuple('ReturnEnergyLimit', BINDING.writes)


def _sum(cx, values):
    total = cx.binary('copy', values.rows(0, 1))
    for index in range(1, values.shape[0]):
        cx.issue('add', total, total, values.rows(index, 1))
    return total


def _xyz(cx, scalar):
    vector = cx.temp(scalar.shape[0], 3)
    for axis in range(3):
        cx.issue('copy', vector.cols(axis), scalar)
    return vector


def _energy(cx, velocity, half_mass, dest):
    square = cx.binary('mul', velocity, velocity)
    norm = cx.binary('add', square.cols(0), square.cols(1))
    cx.issue('add', norm, norm, square.cols(2))
    cx.release(square)
    cx.issue('mul', norm, norm, half_mass)
    total = _sum(cx, norm)
    cx.issue('copy', dest, total)
    cx.release(total)
    cx.release(norm)


def _decompose(cx, member, weight, inverse, half_mass, energy, internal, center=None):
    values = cx.select(member, cx.fields['velocity'], 0.)
    _energy(cx, values, half_mass, energy)
    anchor = cx.temp(1, 3)
    cx.issue('fill', anchor, anchor, 0.)
    for index in reversed(range(values.shape[0])):
        cx.issue('copy_if', anchor, values.rows(index, 1), member.rows(index, 1))
    shift = cx.binary('mul_rows', member, anchor)
    cx.issue('sub', values, values, shift)
    cx.release(shift)
    weighted = cx.binary('mul', values, weight)
    mean = _sum(cx, weighted)
    cx.release(weighted)
    cx.issue('mul', mean, mean, inverse)
    if center is not None:
        cx.issue('add', center, anchor, mean)
    cx.release(anchor)
    shift = cx.binary('mul_rows', member, mean)
    cx.release(mean)
    cx.issue('sub', values, values, shift)
    cx.release(shift)
    _energy(cx, values, half_mass, internal)
    return values


def _limit(cx, before, budget, scale, limited):
    change = cx.binary('greater', before, budget)
    cx.issue('copy', limited, change)
    ratio = emit_recip_or(cx, before, change, 0.)
    cx.issue('mul', ratio, ratio, budget)
    zero = cx.binary('fill', ratio, 0.)
    positive = cx.binary('greater', ratio, zero)
    cx.release(zero)
    safe = cx.select(positive, ratio, 1.)
    cx.release(positive)
    inverse = emit_rsqrt(cx, safe)
    cx.release(safe)
    cx.issue('mul', ratio, ratio, inverse)
    cx.release(inverse)
    cx.issue('fill', scale, scale, 1.)
    cx.issue('copy_if', scale, ratio, change)
    cx.release(ratio)
    return change


def emit(cx):
    fields = cx.fields
    mass, material = fields['mass'], fields['material']
    responding = cx.select(fields['updated'], mass, 0.)
    zero = cx.binary('fill', mass, 0.)
    active = cx.binary('greater', responding, zero)
    for phase in range(fields['budget'].shape[0]):
        def group(name, index=phase):
            return fields[name].rows(index, 1)

        mask = cx.binary('ge', material, phase)
        upper = cx.binary('le', material, phase)
        cx.issue('mul', mask, mask, upper)
        cx.release(upper)
        cx.issue('mul', mask, mask, active)
        member = _xyz(cx, mask)
        amount = cx.select(mask, responding, 0.)
        cx.release(mask)
        total = _sum(cx, amount)
        occupied = cx.binary('greater', total, zero.rows(0, 1))
        reciprocal = emit_recip_or(cx, total, occupied, 0.)
        inverse = _xyz(cx, reciprocal)
        weight = _xyz(cx, amount)
        for tile in (total, occupied, reciprocal):
            cx.release(tile)
        cx.issue('scale', amount, amount, .5)
        center, before, after = group('center_velocity'), group('internal_before'), group('internal_after')
        relative = _decompose(cx, member, weight, inverse, amount, group('energy_before'), before, center)
        scale = group('scale')
        change = _limit(cx, before, group('budget'), scale, group('limited'))
        factor = _xyz(cx, scale)
        cx.issue('mul_rows', relative, relative, factor)
        cx.release(factor)
        translation = cx.binary('mul_rows', member, center)
        cx.issue('add', relative, relative, translation)
        cx.release(translation)
        changed = _xyz(cx, change)
        cx.release(change)
        commit = cx.binary('mul_rows', member, changed)
        cx.release(changed)
        cx.issue('copy_if', fields['velocity'], relative, commit)
        cx.release(commit)
        cx.release(relative)
        remaining = _decompose(cx, member, weight, inverse, amount, group('energy_after'), after)
        cx.issue('sub', group('removed_energy'), before, after)
        for tile in (remaining, member, weight, inverse, amount):
            cx.release(tile)
    for tile in (active, zero, responding):
        cx.release(tile)


def build(m=None, G=1, *, nparticle=None, nmaterial=None):
    if m is not None:
        nparticle = m.nparticle if nparticle is None else nparticle
        nmaterial = m.nmaterial if nmaterial is None else nmaterial
        return m.cache((__name__, G, nparticle, nmaterial),
                       lambda: build(G=G, nparticle=nparticle, nmaterial=nmaterial))
    if any(type(size) is not int or size < 1 for size in (nparticle, nmaterial)):
        raise ValueError('physical dimensions must be positive')
    cx = _conv.Context(G)
    for name in dict.fromkeys(BINDING.reads + BINDING.writes):
        rows = nparticle if name in BINDING.reads[:4] else nmaterial
        width = 3 if name in ('velocity', 'center_velocity') else 1
        dtype = nl.int32 if name in ('material', 'updated', 'limited') else nl.float32
        cx.fields[name] = cx.temp(rows, width, dtype)
    emit(cx)
    if cx.slot_bytes > _conv.CAPACITY:
        raise _conv.CapacityError('return projection exceeds partition capacity')
    shapes, dtypes, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    results = tuple(cx.fields[name].slot for name in BINDING.writes)
    cx.instructions['DMA'] = len(BINDING.reads) + len(results)
    execute_ops = _conv.execute_ops

    @nki.jit
    def kernel(velocity, mass, material, updated, budget):
        slots = [nl.ndarray(shape, dtype=dtypes[index], buffer=nl.sbuf) for index, shape in enumerate(shapes)]
        for index, source in enumerate((velocity, mass, material, updated, budget)):
            nisa.dma_copy(dst=slots[index], src=source)
        execute_ops(slots, ops)
        outputs = []
        for index in results:
            target = nl.ndarray(shapes[index], dtype=dtypes[index], buffer=nl.shared_hbm)
            nisa.dma_copy(dst=target, src=slots[index])
            outputs.append(target)
        return tuple(outputs)

    types = (np.float32, np.float32, np.int32, np.int32, np.float32)
    return _conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions, cx.slot_bytes,
                        kernel, shapes[:len(types)], types)


def run(velocity, mass, material, updated, budget, *, G=1):
    """Validate return-energy-limit arrays and launch the float32 simulator."""
    if any(array.dtype != np.float32 for array in (velocity, mass, budget)):
        raise TypeError('expected shared float32 precision')
    if material.dtype.kind not in 'iu' or updated.dtype != np.bool_:
        raise TypeError('expected integer material and boolean updated')
    if (mass.ndim != 2 or velocity.shape != (*mass.shape, 3) or material.shape != mass.shape
            or updated.shape != mass.shape or budget.ndim != 2 or len(budget) != len(mass)):
        raise ValueError('inconsistent particle or group shapes')
    if any(not isfinite(value) or value < 0 for value in budget.flat):
        raise ValueError('expected finite nonnegative budgets')
    nenv, count = mass.shape
    diverged = np.zeros(nenv, bool)
    for index, responds in enumerate(updated.flat):
        if not responds:
            continue
        amount = mass.flat[index]
        if not isfinite(amount) or amount < 0:
            raise ValueError('expected finite nonnegative responding masses')
        if amount > 0:
            if not 0 <= material.flat[index] < budget.shape[1]:
                raise IndexError('responding material outside budget table')
            if not all(isfinite(velocity.flat[3 * index + axis]) for axis in range(3)):
                diverged[index // count] = True
    # An environment with a non-finite responding velocity is left out whole, as in the reference: no particle
    # of it responds, so it keeps its velocities, unit scale and zero energies.
    if diverged.any():
        updated = updated & ~diverged[:, None]
    groups = budget.shape[1]
    data = SimpleNamespace(nenv=nenv, velocity=velocity, mass=mass, material=material, updated=updated, budget=budget)
    for name in BINDING.reads:
        array = getattr(data, name)
        if not array.shape[1]:
            setattr(data, name, np.zeros((nenv, 1, *array.shape[2:]), array.dtype))
    program = build(G=G, nparticle=max(1, count), nmaterial=max(1, groups))
    batches = [program.simulate_batch(*args) for args in program.batches(data)]
    outputs = []
    for index, name in enumerate(program.writes):
        rows = count if name == 'velocity' else groups
        tail = (rows, 3) if name in ('velocity', 'center_velocity') else (rows,)
        dtype = bool if name == 'limited' else np.float32
        if not nenv or not rows:
            outputs.append(np.empty((nenv, *tail), dtype))
        else:
            values = np.concatenate([batch[index] for batch in batches]).reshape(-1, *tail)
            outputs.append(values[:nenv].astype(dtype, copy=False))
    return ReturnEnergyLimit(*outputs)
