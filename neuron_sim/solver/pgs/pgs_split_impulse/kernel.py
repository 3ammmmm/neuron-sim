"""Fixed-sweep split impulses on independent free-body tensor ports."""

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.runtime import conv as _conv
from neuron_sim.primitives.vector_math import kernel as _math
from neuron_sim.primitives.prim_recip import emit_div
from neuron_sim.types import Binding

BINDING = Binding('pgs_split_impulse', ('efc_J', 'response', 'penetration', 'slop', 'efc_active', 'qpos', 'qvel'),
                  ('bias', 'impulse', 'pseudo_velocity', 'qpos', 'qvel'))


class _SplitKernel(_conv.Kernel):
    def batches(self, data):
        if 'slop' in self.input_names and np.shape(data.slop) != data.penetration.shape:
            data = data.replace(slop=np.broadcast_to(data.slop, data.penetration.shape))
        return super().batches(data)


def _expand(cx, column, width):
    result = cx.temp(column.shape[0], width)
    cx.issue('copy', result.cols(0), column)
    filled = 1
    while filled < width:
        count = min(filled, width - filled)
        cx.issue('copy', result.cols(filled, count), result.cols(0, count))
        filled += count
    return result


def _dot(cx, left, right):
    product = cx.binary('mul', left, right)
    result = cx.temp(left.shape[0], 1)
    cx.issue('sum_cols', result, product)
    cx.release(product)
    return result


def _seed(cx, value):
    return cx.binary('recip_exact', value)


def _scan(cx, normal, response, bias, live, diagonal, iterations):
    rows, width = normal.shape
    impulse = cx.binary('fill', bias, 0.)
    pseudo = cx.binary('fill', normal.rows(0, 1), 0.)
    zero = cx.binary('fill', bias.rows(0, 1), 0.)
    for _ in range(iterations):
        for row in range(rows):
            speed = _dot(cx, normal.rows(row, 1), pseudo)
            cx.issue('sub', speed, bias.rows(row, 1), speed)
            candidate = emit_div(cx, speed, diagonal.rows(row, 1), seed=_seed, steps=0)
            cx.release(speed)
            old = impulse.rows(row, 1)
            cx.issue('add', candidate, old, candidate)
            negative = cx.binary('lt', candidate, 0.)
            cx.issue('copy_if', candidate, zero, negative)
            cx.release(negative)
            new = cx.select(live.rows(row, 1), candidate, 0.)
            cx.issue('sub', candidate, new, old)
            cx.issue('copy', old, new)
            cx.release(new)
            delta = _expand(cx, candidate, width)
            cx.release(candidate)
            cx.issue('mul', delta, delta, response.rows(row, 1))
            cx.issue('add', pseudo, pseudo, delta)
            cx.release(delta)
    cx.release(zero)
    return impulse, pseudo


def _commit(cx, qpos, pseudo, dt):
    corrected = cx.binary('copy', qpos)
    shift = cx.binary('scale', pseudo.cols(0, 3), dt)
    cx.issue('add', corrected.cols(0, 3), qpos.cols(0, 3), shift)
    cx.release(shift)
    angular = pseudo.cols(3, 3)
    step = cx.binary('fill', angular.cols(0), dt)
    rotated = _math.emit_quat_integrate(cx, qpos.cols(3, 4), angular, step)
    cx.release(step)
    magnitude = cx.binary('abs', angular)
    total = cx.temp(qpos.shape[0], 1)
    cx.issue('sum_cols', total, magnitude)
    cx.release(magnitude)
    moving = _expand(cx, total, 4)
    cx.issue('copy_if', corrected.cols(3, 4), rotated, moving)
    for tile in (total, moving, rotated):
        cx.release(tile)
    return corrected


def emit(cx, efc_J, response, penetration, slop, efc_active, qpos, qvel, *, dt, beta, max_speed, iterations):
    """Borrow row-major [R,6B], [R,1] and body-major [B,7/6] tiles."""
    depth = cx.binary('sub', penetration, slop)
    zero = cx.binary('fill', depth, 0.)
    inside = cx.binary('greater', depth, zero)
    enabled = cx.select(efc_active, inside, 0.)
    cx.release(inside)
    mask = _expand(cx, enabled, efc_J.shape[1])
    cx.release(enabled)
    normal = cx.select(mask, efc_J, 0.)
    mass = cx.select(mask, response, 0.)
    cx.release(mask)
    diagonal = _dot(cx, normal, mass)
    live = cx.binary('greater', diagonal, zero)
    cx.release(zero)
    safe = cx.select(live, diagonal, 1.)
    cx.release(diagonal)
    cx.issue('scale', depth, depth, beta)
    step = cx.binary('fill', depth, dt)
    target = emit_div(cx, depth, step, seed=_seed, steps=0)
    cx.release(depth)
    cx.release(step)
    cap = cx.binary('fill', target, max_speed)
    clipped = cx.binary('greater', target, cap)
    cx.issue('copy_if', target, cap, clipped)
    bias = cx.select(live, target, 0.)
    for tile in (cap, clipped, target):
        cx.release(tile)
    impulse, flat = _scan(cx, normal, mass, bias, live, safe, iterations)
    for tile in (normal, mass, live, safe):
        cx.release(tile)
    pseudo = cx.temp(*qvel.shape)
    for body in range(qvel.shape[0]):
        cx.issue('copy', pseudo.rows(body, 1), flat.cols(6 * body, 6))
    cx.release(flat)
    return bias, impulse, pseudo, _commit(cx, qpos, pseudo, dt), qvel


def build(m=None, G=1, *, rows, bodies, dt, beta, max_speed, iterations):
    """Specialize dimensions, scalar controls and the fixed iteration budget."""
    if rows < 0 or bodies < 1 or iterations < 0 or dt <= 0 or beta < 0 or max_speed < 0:
        raise ValueError('expected positive bodies and dt, nonnegative rows, iterations, beta and max_speed')
    controls = dict(dt=float(dt), beta=float(beta), max_speed=float(max_speed), iterations=iterations)
    if m is not None:
        key = (__name__, G, rows, bodies, *controls.values())
        return m.cache(key, lambda: build(G=G, rows=rows, bodies=bodies, **controls))
    cx = _conv.Context(G)
    inputs = ()
    if rows:
        inputs = (cx.temp(rows, bodies * 6), cx.temp(rows, bodies * 6), cx.temp(rows, 1),
                  cx.temp(rows, 1), cx.temp(rows, 1, nl.int32))
    pose, velocity = cx.temp(bodies, 7), cx.temp(bodies, 6)
    inputs += (pose, velocity)
    if rows:
        outputs = emit(cx, *inputs, **controls)
    else:
        outputs = (cx.binary('fill', velocity, 0.), pose, velocity)
    indices = tuple(tile.slot for tile in outputs)
    if cx.slot_bytes > _conv.CAPACITY:
        raise _conv.CapacityError(f'{cx.slot_bytes} bytes/partition exceeds {_conv.CAPACITY}')
    shapes, dtypes, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    cx.instructions['DMA'] += len(inputs) + len(outputs)

    def launch(sources):
        slots = [nl.ndarray(shape, dtypes[index], buffer=nl.sbuf) for index, shape in enumerate(shapes)]
        for index, source in enumerate(sources):
            nisa.dma_copy(dst=slots[index], src=source)
        _conv.execute_ops(slots, ops)
        results = []
        for index in indices:
            out = nl.ndarray(shapes[index], nl.float32, buffer=nl.shared_hbm)
            nisa.dma_copy(dst=out, src=slots[index])
            results.append(out)
        return tuple(results)

    @nki.jit
    def kernel(efc_J, response, penetration, slop, efc_active, qpos, qvel):
        return launch((efc_J, response, penetration, slop, efc_active, qpos, qvel))

    @nki.jit
    def empty(qpos, qvel):
        return launch((qpos, qvel))

    return _SplitKernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions, cx.slot_bytes,
                        kernel if rows else empty, shapes[:len(inputs)],
                        (np.float32,) * 4 + (np.int32, np.float32, np.float32) if rows else (np.float32,) * 2,
                        BINDING.reads[-len(inputs):], BINDING.writes[-len(outputs):])
