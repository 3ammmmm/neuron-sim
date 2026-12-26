"""Flux-state winding step with runtime knot counts and signed saturation curves."""

from typing import NamedTuple

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.runtime import conv as _conv
from neuron_sim.primitives.prim_recip import emit_div
from neuron_sim.types import Binding, make_data_class


class FluxCurveResult(NamedTuple):
    flux: np.ndarray
    current: np.ndarray
    incremental_inductance: np.ndarray
    magnetic_energy: np.ndarray
    actuator_force: np.ndarray
    qfrc_actuator: np.ndarray
    bad_env: np.ndarray
    old_segment: np.ndarray
    segment: np.ndarray


BINDING = Binding('drive_flux_curve', (
    'actuator_moment', 'qvel', 'flux', 'voltage', 'resistance', 'current_table', 'flux_table',
    'timestep', 'emf_constant', 'torque_constant', 'valid_length'), FluxCurveResult._fields)
_Data = make_data_class((*BINDING.reads, *BINDING.writes[1:]))


def _finite(cx, value):
    exponent = cx.binary('mask_bits', value, 0x7f800000)
    cx.issue('lt', exponent, exponent, float('inf'))
    return exponent


def _prepare(cx, amps, links, lengths):
    drives, knots = amps.shape
    valid = cx.binary('ge', lengths, 2)
    fits = cx.binary('le', lengths, knots)
    cx.issue('mul', valid, valid, fits)
    cx.release(fits)
    present = cx.temp(drives, knots)
    for index in range(knots):
        cx.issue('ge', present.cols(index), lengths, index + 1)
    active = present.cols(1, knots - 1)
    cleaned = []
    deltas = []
    for table in (amps, links):
        finite = _finite(cx, table)
        usable = cx.binary('mul', present, finite)
        clean = cx.select(usable, table, 0.)
        cx.release(usable)
        cleaned.append(clean)
        delta = cx.binary('sub', clean.cols(1, knots - 1), clean.cols(0, knots - 1))
        positive = cx.binary('greater', clean.cols(1, knots - 1), clean.cols(0, knots - 1))
        cx.issue('mul', positive, positive, finite.cols(0, knots - 1))
        cx.issue('mul', positive, positive, finite.cols(1, knots - 1))
        checked = cx.select(active, positive, 1.)
        cx.release(positive)
        cx.release(finite)
        good = cx.temp(drives, 1)
        cx.issue('min_cols', good, checked)
        cx.issue('mul', valid, valid, good)
        cx.release(good)
        cx.issue('mul', checked, checked, active)
        deltas.append(cx.select(checked, delta, 1.))
        cx.release(checked)
        cx.release(delta)
    slope = emit_div(cx, deltas[1], deltas[0])
    for delta in deltas:
        cx.release(delta)
    finite = _finite(cx, slope)
    positive = cx.binary('le', slope, 0.)
    cx.issue('lt', positive, positive, 1.)
    cx.issue('mul', finite, finite, positive)
    cx.release(positive)
    good = cx.temp(drives, 1)
    cx.issue('min_cols', good, finite)
    cx.issue('mul', valid, valid, good)
    cx.release(good)
    safe = cx.select(finite, slope, 1.)
    cx.release(finite)
    cx.release(slope)
    return *cleaned, present, safe, valid


def _inverse(cx, flux, amps, links, slopes, active):
    sources = (amps, amps, links, links, slopes)
    offsets = (0, 1, 0, 1, 0)
    picked = [cx.binary('copy', table.cols(offset)) for table, offset in zip(sources, offsets, strict=True)]
    segment = cx.temp(*flux.shape, nl.int32)
    cx.issue('fill', segment, segment, 0)
    candidate = cx.temp(*flux.shape, nl.int32)
    for index in range(1, slopes.shape[1]):
        take = cx.binary('greater', links.cols(index), flux)
        cx.issue('lt', take, take, 1.)
        cx.issue('mul', take, take, active.cols(index))
        for target, table, offset in zip(picked, sources, offsets, strict=True):
            cx.issue('copy_if', target, table.cols(index + offset), take)
        cx.issue('fill', candidate, candidate, index)
        cx.issue('copy_if', segment, candidate, take)
        cx.release(take)
    cx.release(candidate)
    left, right, lower, upper, slope = picked
    cx.issue('sub', lower, flux, lower)
    cx.issue('sub', upper, flux, upper)
    distance = cx.binary('abs', lower)
    other = cx.binary('abs', upper)
    nearer = cx.binary('greater', distance, other)
    cx.issue('copy_if', lower, upper, nearer)
    cx.issue('copy_if', left, right, nearer)
    for tile in (distance, other, nearer, upper, right):
        cx.release(tile)
    current = emit_div(cx, lower, slope)
    cx.issue('add', current, left, current)
    cx.release(lower)
    cx.release(left)
    return current, slope, segment


def _energy(cx, current, amps, slopes, active):
    """Clip both integration endpoints to each extended interval before summing i dψ."""
    terms = cx.temp(*slopes.shape)
    start, end = cx.temp(*current.shape), cx.temp(*current.shape)
    mask = cx.temp(*current.shape)
    for index in range(slopes.shape[1]):
        cx.issue('fill', start, start, 0.)
        cx.issue('copy', end, current)
        for point in (start, end):
            if index:
                cx.issue('greater', mask, amps.cols(index), point)
                cx.issue('copy_if', point, amps.cols(index), mask)
            if index + 1 < slopes.shape[1]:
                cx.issue('greater', mask, point, amps.cols(index + 1))
                cx.issue('mul', mask, mask, active.cols(index + 1))
                cx.issue('copy_if', point, amps.cols(index + 1), mask)
        term = terms.cols(index)
        cx.issue('scale', term, slopes.cols(index), .5)
        cx.issue('sub', mask, end, start)
        cx.issue('mul', term, term, mask)
        cx.issue('add', mask, end, start)
        cx.issue('mul', term, term, mask)
    for tile in (start, end, mask):
        cx.release(tile)
    selected = cx.select(active, terms, 0.)
    energy = cx.temp(*current.shape)
    cx.issue('sum_cols', energy, selected)
    cx.release(terms)
    cx.release(selected)
    return energy


def emit(cx):
    moment, speed, flux, voltage, resistance, amps, links, dt, emf, torque, lengths = (
        cx.fields[name] for name in BINDING.reads)
    drives, dofs = moment.shape
    amps, links, present, slopes, valid = _prepare(cx, amps, links, lengths)
    active = present.cols(1, slopes.shape[1])
    old, previous, old_segment = _inverse(cx, flux, amps, links, slopes, active)
    cx.release(previous)
    products = cx.binary('mul_rows', moment, speed)
    updated = cx.temp(drives, 1)
    cx.issue('sum_cols', updated, products)
    cx.release(products)
    cx.issue('mul', updated, updated, emf)
    cx.issue('sub', updated, voltage, updated)
    cx.issue('mul', old, resistance, old)
    cx.issue('sub', updated, updated, old)
    cx.release(old)
    cx.issue('mul', updated, updated, dt)
    cx.issue('add', updated, flux, updated)
    current, slope, segment = _inverse(cx, updated, amps, links, slopes, active)
    energy = _energy(cx, current, amps, slopes, active)
    cx.release(amps)
    cx.release(links)
    cx.release(present)
    cx.release(slopes)
    force = cx.binary('mul', torque, current)
    good = cx.binary('copy', valid.rows(0, 1))
    for drive in range(1, drives):
        cx.issue('mul', good, good, valid.rows(drive, 1))
    cx.release(valid)
    bad = cx.temp(1, 1, nl.int32)
    cx.issue('lt', bad, good, 1.)
    cx.release(good)
    zero = cx.temp(1, 1)
    cx.issue('fill', zero, zero, 0.)
    index_zero = cx.temp(1, 1, nl.int32)
    cx.issue('fill', index_zero, index_zero, 0)
    for drive in range(drives):
        for value in (updated, current, slope, energy, force):
            cx.issue('copy_if', value.rows(drive, 1), zero, bad)
        for value in (old_segment, segment):
            cx.issue('copy_if', value.rows(drive, 1), index_zero, bad)
    cx.release(index_zero)
    generalized = cx.temp(1, dofs)
    for axis in range(dofs):
        terms = cx.binary('mul', moment.cols(axis), force)
        total = generalized.cols(axis)
        cx.issue('copy', total, terms.rows(0, 1))
        for drive in range(1, drives):
            cx.issue('add', total, total, terms.rows(drive, 1))
        cx.issue('copy_if', total, zero, bad)
        cx.release(terms)
    cx.release(zero)
    outputs = updated, current, slope, energy, force, generalized, bad, old_segment, segment
    cx.fields.update(zip(BINDING.writes, outputs, strict=True))


def build(drives, dofs, knots, G=1):
    if any(type(size) is not int or size < 1 for size in (drives, dofs, knots)) or knots < 2:
        raise ValueError('expected positive drive and dof counts and at least two knots')
    cx = _conv.Context(G)
    dimensions = dict(actuator_moment=(drives, dofs), qvel=(1, dofs), current_table=(drives, knots),
                      flux_table=(drives, knots))
    for name in BINDING.reads:
        dtype = nl.int32 if name == 'valid_length' else nl.float32
        cx.fields[name] = cx.temp(*dimensions.get(name, (drives, 1)), dtype)
    emit(cx)
    shapes, types, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    outputs = tuple(cx.fields[name].slot for name in BINDING.writes)
    cx.instructions['DMA'] += len(BINDING.reads) + len(outputs)
    if cx.slot_bytes > _conv.CAPACITY:
        raise _conv.CapacityError('flux curve slots exceed SBUF capacity')

    @nki.jit
    def kernel(moment, speed, flux, voltage, resistance, amps, links, dt, emf, torque, lengths):
        slots = [nl.ndarray(shape, types[index], buffer=nl.sbuf) for index, shape in enumerate(shapes)]
        inputs = (moment, speed, flux, voltage, resistance, amps, links, dt, emf, torque, lengths)
        for index, source in enumerate(inputs):
            nisa.dma_copy(dst=slots[index], src=source)
        _conv.execute_ops(slots, ops)
        results = []
        for index in outputs:
            result = nl.ndarray(shapes[index], types[index], buffer=nl.shared_hbm)
            nisa.dma_copy(dst=result, src=slots[index])
            results.append(result)
        return tuple(results)

    return _conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions, cx.slot_bytes,
                        kernel, shapes[:len(BINDING.reads)], (np.float32,) * 10 + (np.int32,))


def bind(actuator_moment, qvel, flux, voltage, resistance, current_table, flux_table,
         timestep, emf_constant, torque_constant, valid_length=None):
    """Pack broadcast inputs; valid_length counts knots per winding, including both endpoints."""
    moment, speed, flux = map(np.asarray, (actuator_moment, qvel, flux))
    if not (moment.dtype == speed.dtype == flux.dtype == np.float32):
        raise ValueError('expected float32 state')
    if (flux.ndim != 2 or moment.ndim != 3 or moment.shape[:2] != flux.shape
            or speed.shape != (flux.shape[0], moment.shape[2])):
        raise ValueError('inconsistent state shapes')
    shape = flux.shape
    knots = np.shape(current_table)[-1:]
    if not knots or knots[0] < 2 or np.shape(flux_table)[-1:] != knots:
        raise ValueError('expected matching tables with at least two knots')
    lengths = np.asarray(knots[0] if valid_length is None else valid_length)
    if lengths.dtype.kind not in 'iu' or any(not -2**31 <= int(value) < 2**31 for value in lengths.flat):
        raise ValueError('expected int32 knot counts')
    dt = np.asarray(timestep, np.float32)
    resistance = np.asarray(resistance, np.float32)
    if dt.ndim or not 0 <= dt < float('inf') or any(not 0 <= value < float('inf') for value in resistance.flat):
        raise ValueError('expected finite nonnegative scalar timestep and nonnegative finite resistance')

    def expand(value, tail=()):
        return np.broadcast_to(np.asarray(value, np.float32), shape + tail)

    return _Data(shape[0], flux.dtype, moment, speed, flux, expand(voltage), expand(resistance),
                 expand(current_table, knots), expand(flux_table, knots), expand(dt), expand(emf_constant),
                 expand(torque_constant), np.broadcast_to(lengths.astype(np.int32), shape),
                 *(np.empty_like(flux) for _ in range(4)), np.empty_like(speed), np.empty(shape[0], bool),
                 np.empty(shape, np.int32), np.empty(shape, np.int32))


def run(*args, **kwargs):
    """Simulate a step and return the reference fields plus zero-based old and new segment indices."""
    data = bind(*args, **kwargs)
    result = build(data.flux.shape[1], data.qvel.shape[1], data.current_table.shape[2]).simulate(data)
    return FluxCurveResult(*(getattr(result, name) for name in BINDING.writes))
