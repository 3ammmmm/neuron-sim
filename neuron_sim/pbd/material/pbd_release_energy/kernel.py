"""Ordered, one-shot energy release on resident distance-frame tiles."""

from types import SimpleNamespace
from typing import NamedTuple

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.runtime import conv
from neuron_sim.pbd.core.pbd_distance.kernel import _normalize
from neuron_sim.pbd.scheduling.pbd_frame_history.kernel import FrameHistory, _scratch
from neuron_sim.primitives.prim_recip import emit_div
from neuron_sim.primitives.prim_rsqrt import emit_rsqrt
from neuron_sim.types import Binding

BINDING = Binding('pbd_release_energy',
                  ('velocity', 'position', 'inv_mass', 'valid', 'constraint_valid', 'rest_length', 'compliance',
                   'history_valid', 'multiplier', 'release', 'return_fraction', 'released', 'reset'),
                  ('velocity', 'stored', 'returned', 'dissipated', 'impulse', 'released', 'constraint_valid',
                   'history_valid', 'multiplier'))
_MASKS = ('valid', 'constraint_valid', 'history_valid', 'release', 'released', 'reset')


class ReleaseEnergy(NamedTuple):
    velocity: np.ndarray
    stored: np.ndarray
    returned: np.ndarray
    dissipated: np.ndarray
    impulse: np.ndarray
    released: np.ndarray
    constraint_valid: np.ndarray
    history: FrameHistory


def _impulse(cx, speed, weight, work, solve, zero):
    twice = cx.binary('scale', work, 2.)
    square = cx.binary('add', cx.binary('mul', speed, speed), cx.binary('mul', weight, twice))
    safe = cx.select(solve, square, 1.)
    final = cx.binary('mul', safe, emit_rsqrt(cx, safe))
    separating = cx.binary('greater', speed, zero)
    numerator = cx.select(separating, twice, cx.binary('sub', final, speed))
    denominator = cx.select(separating, cx.binary('add', final, speed), weight)
    return cx.select(solve, emit_div(cx, numerator, cx.select(solve, denominator, 1.)), 0.)


def _settle(cx, slot, left, right):
    fields = cx.fields

    def edge(name):
        return fields[name].rows(slot, 1)

    zero = cx.binary('fill', edge('multiplier'), 0.)
    one = cx.binary('fill', zero, 1.)
    prior = cx.select(fields['reset'], zero, cx.select(edge('released'), one, 0.))
    enabled = cx.select(edge('constraint_valid'), one, 0.)
    event = cx.select(edge('release'), enabled, 0.)
    for node in (left, right):
        event = cx.select(fields['valid'].rows(node, 1), event, 0.)
    cx.issue('copy_if', event, zero, prior)
    consumed = cx.binary('add', prior, event)
    cx.issue('copy', edge('released'), consumed)
    cx.issue('copy_if', enabled, zero, consumed)
    cx.issue('copy', edge('constraint_valid'), enabled)
    keep = cx.select(edge('history_valid'), one, 0.)
    cx.issue('copy_if', keep, zero, fields['reset'])
    cx.issue('copy_if', keep, zero, consumed)
    cx.issue('copy', edge('history_valid'), keep)
    cx.issue('copy', edge('multiplier'), cx.select(keep, edge('multiplier'), 0.))

    axis = cx.temp(1, 3)
    for col in range(3):
        coord = fields['position'].cols(col)
        delta = cx.binary('sub', coord.rows(right, 1), coord.rows(left, 1))
        cx.issue('copy', axis.cols(col), cx.select(event, delta, 0.))
    length = _normalize(cx, axis)
    stretch = cx.binary('sub', length, cx.select(event, edge('rest_length'), 0.))
    cx.issue('copy_if', stretch, zero, cx.binary('le', stretch, 0.))
    energy = emit_div(cx, cx.binary('mul', cx.binary('scale', stretch, .5), stretch),
                      cx.select(event, edge('compliance'), 1.))
    cx.issue('copy', edge('stored'), energy)
    work = cx.binary('mul', energy, cx.select(event, edge('return_fraction'), 0.))
    masses = [cx.select(event, fields['inv_mass'].rows(node, 1), 0.) for node in (left, right)]
    weight = cx.binary('add', *masses)
    solve = cx.binary('mul', cx.binary('greater', weight, zero), cx.binary('greater', work, zero))
    cx.issue('copy', edge('returned'), cx.select(solve, work, 0.))
    cx.issue('sub', edge('dissipated'), energy, edge('returned'))

    velocities = [fields['velocity'].rows(node, 1) for node in (left, right)]
    moving = [cx.select(solve, cx.binary('greater', mass, zero), 0.) for mass in masses]
    speed = zero
    for col in range(3):
        first, second = [cx.select(mask, vector.cols(col), 0.)
                         for mask, vector in zip(moving, velocities, strict=True)]
        component = cx.binary('mul', cx.binary('sub', second, first), axis.cols(col))
        speed = cx.binary('add', speed, component)
    magnitude = _impulse(cx, speed, weight, work, solve, zero)
    cx.issue('copy', edge('impulse'), magnitude)
    for op, vector, mass, mask in zip(('sub', 'add'), velocities, masses, moving, strict=True):
        change = cx.binary('mul', mass, magnitude)
        for col in range(3):
            coord = vector.cols(col)
            updated = cx.binary(op, coord, cx.binary('mul', change, axis.cols(col)))
            cx.issue('copy_if', coord, updated, mask)


def emit(cx, model, constants):
    for slot, (left, right) in enumerate(model[1]):
        with _scratch(cx):
            _settle(cx, slot, int(left), int(right))


def build(m, G=1):
    """Specialize the particle count and ordered endpoint pairs only."""
    particles, pairs = m
    if (pairs.ndim != 2 or pairs.shape[1] != 2 or pairs.dtype.kind not in 'iu'
            or (pairs < 0).any() or (pairs >= particles).any()):
        raise ValueError('expected in-range integer endpoint pairs')
    reads = BINDING.reads if len(pairs) else ('velocity',)
    writes = BINDING.writes if len(pairs) else ('velocity',)
    cx = conv.Context(G)
    for name in dict.fromkeys((*reads, *writes)):
        vector = name in ('velocity', 'position')
        rows = particles if vector or name in ('inv_mass', 'valid') else len(pairs)
        cx.fields[name] = cx.temp(1 if name == 'reset' else rows, 3 if vector else 1,
                                  nl.int32 if name in _MASKS else nl.float32)
    emit(cx, m, ())
    shapes, dtypes, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    inputs = len(reads)
    outputs = tuple(cx.fields[name].slot for name in writes)
    cx.instructions['DMA'] += inputs + len(outputs)

    @nki.jit
    def release_kernel(velocity, position=None, inv_mass=None, valid=None, constraint_valid=None, rest_length=None,
                       compliance=None, history_valid=None, multiplier=None, release=None, return_fraction=None,
                       released=None, reset=None):
        args = (velocity, position, inv_mass, valid, constraint_valid, rest_length, compliance, history_valid,
                multiplier, release, return_fraction, released, reset)
        slots = [nl.ndarray(shapes[index], dtype=dtypes[index], buffer=nl.sbuf) for index in range(len(shapes))]
        for index in range(inputs):
            nisa.dma_copy(dst=slots[index], src=args[index])
        conv.execute_ops(slots, ops)
        result = [nl.ndarray(shapes[index], dtype=dtypes[index], buffer=nl.shared_hbm) for index in outputs]
        for index, slot in enumerate(outputs):
            nisa.dma_copy(dst=result[index], src=slots[slot])
        if inputs == 1:
            return result[0]
        return result[0], result[1], result[2], result[3], result[4], result[5], result[6], result[7], result[8]

    host_types = tuple(np.int32 if name in _MASKS else np.float32 for name in reads)
    return conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions, cx.slot_bytes,
                       release_kernel, shapes[:inputs], host_types, reads, writes)


def pbd_release_energy(position, velocity, inv_mass, valid, constraint_valid, history, release, return_fraction,
                       *, released=None, reset=None):
    """Validate and pack a float32 frame, preserving immutable history metadata."""
    if position.ndim != 3 or position.shape[-1] != 3 or velocity.shape != position.shape:
        raise ValueError('expected matching (E,P,3) vectors')
    if inv_mass.shape != position.shape[:2] or valid.shape != inv_mass.shape or valid.dtype != np.bool_:
        raise ValueError('expected (E,P) weights and boolean validity')
    count, particles = valid.shape
    pairs = history.endpoints
    program = build((particles, pairs))
    shape = (count, len(pairs))
    if reset is None:
        reset = np.zeros(count, bool)
    if released is None:
        released = np.zeros(shape, bool)
    if reset.shape != (count,) or reset.dtype != np.bool_:
        raise ValueError('expected (E,) boolean reset')
    masks = (constraint_valid, history.valid, release, released)
    if any(mask.shape != shape or mask.dtype != np.bool_ for mask in masks):
        raise ValueError('expected (E,C) boolean masks')
    materials = (history.rest_length, history.compliance, history.multiplier, return_fraction)
    if any(field.shape != shape for field in materials):
        raise ValueError('expected per-slot material and history')
    if any(field.dtype != np.float32 for field in (position, velocity, inv_mass, *materials)):
        raise TypeError('expected float32 arrays')
    if not (np.isfinite(inv_mass[valid]) & (inv_mass[valid] >= 0)).all():
        raise ValueError('invalid inverse mass')
    ids = history.constraint_id
    if ids.shape != shape or ids.dtype.kind not in 'iu':
        raise ValueError('expected (E,C) integer IDs')
    active = constraint_valid & valid[:, pairs].all(axis=-1)
    for keys, mask in zip(ids, active, strict=True):
        if len(set(keys[mask])) != mask.sum():
            raise ValueError('duplicate active constraint ID')
    check = active & release & (~released | reset[:, None])
    rest, soft, fraction = history.rest_length[check], history.compliance[check], return_fraction[check]
    if not ((np.isfinite(rest) & (rest >= 0)).all() and (np.isfinite(soft) & (soft > 0)).all()
            and ((fraction >= 0) & (fraction <= 1)).all()):
        raise ValueError('invalid release parameters')
    frame = SimpleNamespace(nenv=count, position=position, velocity=velocity, inv_mass=inv_mass, valid=valid,
                            constraint_valid=constraint_valid, rest_length=history.rest_length,
                            compliance=history.compliance, history_valid=history.valid, multiplier=history.multiplier,
                            release=release, return_fraction=return_fraction, released=released, reset=reset)
    chunks = {name: [] for name in BINDING.writes}
    if particles:
        for args in program.batches(frame):
            outputs = program.simulate_batch(*args)
            for name, tile in zip(program.output_names, outputs if len(pairs) else (outputs,), strict=True):
                chunks[name].append(tile)
    result = {}
    for name, parts in chunks.items():
        size = velocity.shape if name == 'velocity' else shape
        dtype = bool if name in _MASKS else np.float32
        result[name] = (np.concatenate(parts)[:count].reshape(size).astype(dtype, copy=False)
                        if parts else np.empty(size, dtype))
    snapshot = history._replace(valid=result.pop('history_valid'), multiplier=result.pop('multiplier'))
    return ReleaseEnergy(**result, history=snapshot)
