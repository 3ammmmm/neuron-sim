"""Resident plastic distance step with ordered XPBD projections."""

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.runtime import conv
from neuron_sim.pbd.core.pbd_distance.kernel import _normalize
from neuron_sim.pbd.core.pbd_velocity_recovery.kernel import emit as recover
from neuron_sim.primitives.prim_recip import emit_div, emit_recip
from neuron_sim.types import Binding

_MASKS = ('valid', 'constraint_valid', 'reset', 'tension_only')
BINDING = Binding('pbd_distance_plastic',
                  ('timestep', 'position', 'predicted_position', 'inv_mass', 'valid', 'original_length', 'rest_length',
                   'compression', 'stretch', 'flow_rate', 'min_ratio', 'max_ratio', 'compliance', *_MASKS[1:]),
                  ('rest_length', 'position', 'velocity', 'multiplier', 'bad_env'))


class _Scratch:
    """Release a group of expression temporaries together at the end of a stage."""

    def __init__(self, cx):
        self.cx = cx
        self.tiles = []

    def keep(self, tile):
        self.tiles.append(tile)
        return tile

    def __call__(self, op, left, right=None):
        return self.keep(self.cx.binary(op, left, right))

    def select(self, mask, yes, no):
        return self.keep(self.cx.select(mask, yes, no))

    def finite(self, value):
        return self('lt', self('mask_bits', value, 0x7fffffff), float('inf'))

    def all(self, first, *others):
        result = self('copy', first)
        for other in others:
            self.cx.issue('mul', result, result, other)
        return result

    def clear(self):
        for tile in self.tiles:
            self.cx.release(tile)
        self.tiles.clear()


def _require(cx, good, checks):
    for row in range(checks.shape[0]):
        cx.issue('mul', good, good, checks.rows(row, 1))


def _particles(cx, good):
    fields = cx.fields
    tmp = _Scratch(cx)
    mass, valid = fields['inv_mass'], fields['valid']
    dynamic = tmp.select(valid, tmp('greater', mass, tmp('fill', mass, 0.)), 0.)
    ok = tmp.all(tmp.finite(mass), tmp('ge', mass, 0.))
    points = fields['projected_position']
    cx.issue('fill', points, points, 0.)
    for axis in range(3):
        start = fields['original_position'].cols(axis)
        cx.issue('copy_if', points.cols(axis), start, valid)
        cx.issue('copy_if', points.cols(axis), fields['predicted_position'].cols(axis), dynamic)
        cx.issue('mul', ok, ok, tmp.finite(start))
        cx.issue('mul', ok, ok, tmp.finite(points.cols(axis)))
    _require(cx, good, tmp.select(valid, ok, 1.))
    zero = tmp('fill', mass, 0.)
    invalid = tmp('lt', ok, 1.)
    for axis in range(3):
        cx.issue('copy_if', points.cols(axis), zero, invalid)
    tmp.clear()


def _flow(cx, pairs, good):
    fields = cx.fields
    tmp = _Scratch(cx)
    original, reference = fields['original_length'], fields['rest_length']
    cx.issue('copy', reference, fields['history'])
    cx.issue('copy_if', reference, original, fields['reset'])
    zero = tmp('fill', reference, 0.)
    one = tmp('fill', reference, 1.)
    step = tmp('mul_rows', one, fields['timestep'].cols(0))
    alpha = emit_div(cx, fields['compliance'], tmp('mul', step, step))
    lower = tmp('mul', original, fields['min_ratio'])
    upper = tmp('mul', original, fields['max_ratio'])
    original_ok = tmp.all(tmp.finite(original), tmp('greater', original, zero))
    _require(cx, good, tmp.select(fields['reset'], original_ok, 1.))
    compression, stretch, rate = fields['compression'], fields['stretch'], fields['flow_rate']
    ok = tmp.all(original_ok, tmp('greater', lower, zero), tmp('le', fields['min_ratio'], 1.),
                 tmp('ge', fields['max_ratio'], 1.), tmp.finite(upper), tmp.finite(reference),
                 tmp('ge', tmp('sub', reference, lower), 0.), tmp('ge', tmp('sub', upper, reference), 0.),
                 tmp('ge', compression, 0.), tmp('le', compression, 1.), tmp('ge', stretch, 0.),
                 tmp.finite(stretch), tmp('ge', rate, 0.), tmp.finite(rate), tmp('ge', fields['compliance'], 0.),
                 tmp.finite(alpha))
    left, right = pairs.T

    def gather(name, indices):
        return tmp.keep(conv.gather_static(cx, fields[name], indices))

    enabled = tmp.select(fields['constraint_valid'], tmp('mul', gather('valid', left), gather('valid', right)), 0.)
    _require(cx, good, tmp.select(enabled, ok, 1.))
    weight = tmp('add', gather('inv_mass', left), gather('inv_mass', right))
    active = cx.binary('mul', enabled, tmp('greater', weight, zero))
    delta = tmp('sub', gather('projected_position', left), gather('projected_position', right))
    length = tmp.keep(_normalize(cx, delta))
    low = tmp('mul', reference, tmp('sub', one, compression))
    high = tmp('mul', reference, tmp('add', one, stretch))
    excess = tmp.select(tmp('greater', low, length), tmp('sub', length, low), 0.)
    cx.issue('copy_if', excess, tmp('sub', length, high), tmp('greater', length, high))
    factor = tmp('mul', step, rate)
    cx.issue('copy_if', factor, one, tmp('greater', factor, one))
    trial = tmp('add', reference, tmp('mul', factor, excess))
    cx.issue('copy_if', trial, lower, tmp('greater', lower, trial))
    cx.issue('copy_if', trial, upper, tmp('greater', trial, upper))
    flow = tmp.all(active, tmp('greater', length, zero), tmp('greater', rate, zero),
                   tmp.select(fields['tension_only'], tmp('greater', excess, zero), 1.))
    cx.issue('copy_if', reference, trial, flow)
    _require(cx, good, tmp.select(active, tmp.all(tmp.finite(weight), tmp.finite(length), tmp.finite(reference)), 1.))
    denominator = tmp.select(active, tmp('add', weight, alpha), 1.)
    inverse = emit_recip(cx, denominator)
    tmp.clear()
    return active, alpha, inverse


def _project(cx, edge, first, second, active, alpha, inverse):
    fields = cx.fields
    tmp = _Scratch(cx)
    points = fields['projected_position']
    delta = tmp('sub', points.rows(first, 1), points.rows(second, 1))
    length = tmp.keep(_normalize(cx, delta))
    old = fields['multiplier'].rows(edge, 1)
    residual = tmp('sub', fields['rest_length'].rows(edge, 1), length)
    cx.issue('sub', residual, residual, tmp('mul', alpha.rows(edge, 1), old))
    change = tmp('mul', residual, inverse.rows(edge, 1))
    limit = tmp('neg', old)
    cable = fields['tension_only'].rows(edge, 1)
    cx.issue('copy_if', change, limit, tmp.select(cable, tmp('greater', change, limit), 0.))
    zero = tmp('fill', length, 0.)
    solve = tmp('mul', active.rows(edge, 1), tmp('greater', length, zero))
    change = tmp.select(solve, change, 0.)
    cx.issue('add', old, old, change)
    moving = tmp('greater', tmp('abs', change), zero)
    for axis in range(3):
        correction = tmp('mul', delta.cols(axis), change)
        for particle, op in ((first, 'add'), (second, 'sub')):
            point = points.rows(particle, 1).cols(axis)
            mass = fields['inv_mass'].rows(particle, 1)
            updated = tmp(op, point, tmp('mul', mass, correction))
            cx.issue('copy_if', point, updated, moving)
    tmp.clear()


def emit(cx, model, constants):
    pairs, iterations = model
    fields = cx.fields
    points, velocity = fields['projected_position'], fields['velocity']
    good = cx.binary('fill', fields['bad_env'], 1.)
    _particles(cx, good)
    if len(pairs):
        multiplier = fields['multiplier']
        cx.issue('fill', multiplier, multiplier, 0.)
        state = _flow(cx, pairs, good)
        for _ in range(iterations):
            for edge, (first, second) in enumerate(pairs):
                _project(cx, edge, int(first), int(second), *state)
        for tile in state:
            cx.release(tile)
    recover(cx, points.shape[0], constants)
    tmp = _Scratch(cx)
    if len(pairs):
        _require(cx, good, tmp.finite(multiplier))
    for tile in (points, velocity):
        finite = tmp.finite(tile)
        _require(cx, good, tmp.all(*(finite.cols(axis) for axis in range(3))))
    bad = tmp('lt', good, 1.)
    cx.issue('copy', fields['bad_env'], bad)
    particles = tmp('fill', fields['inv_mass'], 1.)
    bad_particles = tmp('mul_rows', particles, bad)
    fixed = tmp.select(fields['valid'], tmp('le', fields['inv_mass'], 0.), 0.)
    zero = tmp('fill', particles, 0.)
    for axis in range(3):
        cx.issue('copy_if', points.cols(axis), fields['original_position'].cols(axis), fixed)
        for tile in (points, velocity):
            cx.issue('copy_if', tile.cols(axis), zero, bad_particles)
    if len(pairs):
        edges = tmp('fill', multiplier, 1.)
        bad_edges = tmp('mul_rows', edges, bad)
        cx.issue('copy_if', multiplier, tmp('fill', edges, 0.), bad_edges)
        cx.issue('copy_if', fields['rest_length'], fields['history'], bad_edges)
    tmp.clear()
    cx.release(good)


def build(endpoints, nparticle, iterations, G=1):
    """Specialize only topology, solver rounds and tile width. Supply dt as [E,3] replicated lanes."""
    pairs = np.asarray(endpoints)
    if (pairs.ndim != 2 or pairs.shape[1] != 2 or pairs.dtype.kind not in 'iu'
            or any(not 0 <= endpoint < nparticle for endpoint in pairs.flat)):
        raise ValueError('expected in-range integer endpoint pairs')
    if not isinstance(iterations, (int, np.integer)) or isinstance(iterations, bool) or iterations < 0:
        raise ValueError('expected nonnegative integer iterations')
    cx = conv.Context(G)
    inputs = {'position': 'original_position', 'rest_length': 'history'}
    outputs = {'position': 'projected_position'}
    vectors = ('position', 'predicted_position', 'velocity')
    reads = BINDING.reads if len(pairs) else BINDING.reads[:5]
    results = BINDING.writes if len(pairs) else ('position', 'velocity', 'bad_env')
    for names, aliases in ((reads, inputs), (results, outputs)):
        for name in names:
            rows = nparticle if name in (*vectors, 'inv_mass', 'valid') else len(pairs)
            width = 3 if name in (*vectors, 'timestep') else 1
            dtype = nl.int32 if name in (*_MASKS, 'bad_env') else nl.float32
            cx.fields[aliases.get(name, name)] = cx.temp(1 if name in ('timestep', 'bad_env') else rows, width, dtype)
    emit(cx, (pairs, iterations), ())
    shapes, dtypes, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    writes = tuple(cx.fields[outputs.get(name, name)].slot for name in results)
    count = len(reads)
    cx.instructions['DMA'] += count + len(writes)

    @nki.jit
    def plastic_kernel(timestep, position, predicted_position, inv_mass, valid, original_length=None, rest_length=None,
                       compression=None, stretch=None, flow_rate=None, min_ratio=None, max_ratio=None, compliance=None,
                       constraint_valid=None, reset=None, tension_only=None):
        slots = [nl.ndarray(shapes[index], dtype=dtypes[index], buffer=nl.sbuf) for index in range(len(shapes))]
        args = (timestep, position, predicted_position, inv_mass, valid, original_length, rest_length, compression,
                stretch, flow_rate, min_ratio, max_ratio, compliance, constraint_valid, reset, tension_only)
        for index in range(count):
            nisa.dma_copy(dst=slots[index], src=args[index])
        conv.execute_ops(slots, ops)
        result = [nl.ndarray(shapes[index], dtype=dtypes[index], buffer=nl.shared_hbm) for index in writes]
        for index, slot in enumerate(writes):
            nisa.dma_copy(dst=result[index], src=slots[slot])
        if len(writes) == 3:
            return result[0], result[1], result[2]
        return result[0], result[1], result[2], result[3], result[4]

    types = tuple(np.int32 if name in _MASKS else np.float32 for name in reads)
    return conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions, cx.slot_bytes,
                       plastic_kernel, shapes[:count], types, input_names=reads, output_names=results)
