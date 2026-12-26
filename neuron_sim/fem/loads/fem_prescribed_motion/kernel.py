"""Runtime per-axis motion constraints and support wrenches for lumped FEM nodes."""

from dataclasses import dataclass
from types import SimpleNamespace
from typing import NamedTuple

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.runtime.conv import Context, Kernel, execute_ops
from neuron_sim.primitives.vector_math.kernel import emit_cross
from neuron_sim.primitives.prim_recip import emit_recip
from neuron_sim.types import Binding


class FemPrescribedMotion(NamedTuple):
    position: np.ndarray
    velocity: np.ndarray
    constraint_impulse: np.ndarray
    reaction: np.ndarray
    support_force: np.ndarray
    support_moment: np.ndarray


BINDING = Binding('fem_prescribed_motion', (
    'mass', 'position', 'velocity', 'internal_force', 'external_force', 'constrained', 'target_position',
    'support_id', 'dt',
), FemPrescribedMotion._fields)


def _inverse(cx, value):
    return emit_recip(cx, value, seed=lambda ctx, source: ctx.binary('recip_exact', source), steps=0)


def _supports(cx, position, reaction, constrained, support_id, nsupport):
    force = cx.binary('neg', reaction)
    moment = emit_cross(cx, position, force)
    flags = cx.binary('ge', constrained, 1)
    active = cx.temp(flags.shape[0], 1)
    cx.issue('sum_cols', active, flags)
    cx.release(flags)
    totals = (cx.temp(nsupport, 3), cx.temp(nsupport, 3))
    for total in totals:
        cx.issue('fill', total, total, 0.)
    for support in range(nsupport):
        match = cx.binary('ge', support_id, support)
        upper = cx.binary('le', support_id, support)
        cx.issue('mul', match, match, upper)
        cx.issue('mul', match, match, active)
        cx.release(upper)
        for total, values in zip(totals, (force, moment), strict=True):
            selected = cx.temp(*values.shape)
            cx.issue('fill', selected, selected, 0.)
            for axis in range(3):
                cx.issue('copy_if', selected.cols(axis), values.cols(axis), match)
            row = total.rows(support, 1)
            for node in range(values.shape[0]):
                cx.issue('add', row, row, selected.rows(node, 1))
            cx.release(selected)
        cx.release(match)
    cx.release(force)
    cx.release(moment)
    cx.release(active)
    return totals


def emit(cx, mass, position, velocity, internal_force, external_force, constrained, target_position, support_id,
         dt, nsupport):
    """Borrow frame inputs; return four node and two support tiles."""
    inv_mass, inv_dt = _inverse(cx, mass), _inverse(cx, dt)
    next_position, next_velocity, impulse, reaction = (cx.temp(*position.shape) for _ in range(4))
    cx.issue('fill', impulse, impulse, 0.)
    for axis in range(3):
        start, old = position.cols(axis), velocity.cols(axis)
        target, mask = target_position.cols(axis), constrained.cols(axis)
        end, new = next_position.cols(axis), next_velocity.cols(axis)
        load = cx.binary('add', internal_force.cols(axis), external_force.cols(axis))
        cx.issue('mul_rows', load, load, dt)
        cx.issue('mul', new, load, inv_mass)
        cx.issue('add', new, new, old)
        cx.issue('mul_rows', end, new, dt)
        cx.issue('add', end, end, start)
        cx.issue('copy_if', end, target, mask)
        correction = cx.binary('sub', target, start)
        cx.issue('mul_rows', correction, correction, inv_dt)
        cx.issue('copy_if', new, correction, mask)
        cx.issue('sub', correction, correction, old)
        cx.issue('mul', correction, correction, mass)
        cx.issue('sub', correction, correction, load)
        cx.issue('copy_if', impulse.cols(axis), correction, mask)
        cx.issue('mul_rows', reaction.cols(axis), impulse.cols(axis), inv_dt)
        cx.release(correction)
        cx.release(load)
    cx.release(inv_mass)
    cx.release(inv_dt)
    totals = _supports(cx, position, reaction, constrained, support_id, nsupport)
    return next_position, next_velocity, impulse, reaction, *totals


@dataclass(kw_only=True)
class MotionKernel(Kernel):
    nsupport: int

    def run(self, mass, position, velocity, internal_force, external_force, constrained, target_position,
            support_id, dt):
        vectors = position, velocity, internal_force, external_force
        if position.ndim != 3 or any(vec.shape != (len(position), *self.shapes[1][2:]) for vec in vectors):
            raise ValueError('expected matching states and forces (env, node, 3)')
        if any(vec.dtype != np.float32 for vec in vectors):
            raise TypeError('expected float32 states and forces')
        nenv, nnode = position.shape[:2]
        mass = np.broadcast_to(np.asarray(mass, np.float32), (nenv, nnode))
        dt = np.broadcast_to(np.asarray(dt, np.float32), (nenv,))
        if not all((np.isfinite(field) & (field > 0)).all() for field in (mass, dt)):
            raise ValueError('mass and dt must be finite and positive')
        constrained = np.broadcast_to(constrained, position.shape)
        target_position = np.broadcast_to(np.asarray(target_position, np.float32), position.shape)
        support_id = np.broadcast_to(support_id, (nenv, nnode))
        if constrained.dtype != np.bool_ or support_id.dtype.kind not in 'iu':
            raise TypeError('expected boolean constraints and integer support IDs')
        active = support_id[constrained.any(axis=-1)]
        if not ((active >= 0) & (active < self.nsupport)).all():
            raise IndexError('constrained node support ID out of bounds')
        inputs = mass, *vectors, constrained, target_position, support_id, dt
        frame = SimpleNamespace(nenv=nenv, **dict(zip(self.reads, inputs, strict=True)))
        outputs = FemPrescribedMotion(*(np.empty((nenv, rows, 3), np.float32)
                                        for rows in (nnode,) * 4 + (self.nsupport,) * 2))
        width = 128 * self.G
        for batch, args in enumerate(self.batches(frame)):
            for dest, result in zip(outputs, self.simulate_batch(*args), strict=True):
                chunk = dest[batch * width:(batch + 1) * width]
                chunk[:] = result.reshape(width, -1, 3)[:len(chunk), :dest.shape[1]]
        return outputs


def build(nnode, nsupport, G=1):
    """Specialize only to sizes; even mass and step length are frame inputs."""
    if nnode < 1 or nsupport < 0:
        raise ValueError('expected positive node count and nonnegative support count')
    cx = Context(G)
    inputs = (cx.temp(nnode, 1), *(cx.temp(nnode, 3) for _ in range(4)), cx.temp(nnode, 3, nl.int32),
              cx.temp(nnode, 3), cx.temp(nnode, 1, nl.int32), cx.temp(1, 1))
    outputs = tuple(tile.slot for tile in emit(cx, *inputs, max(1, nsupport)))
    shapes, dtypes, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    cx.instructions['DMA'] = len(inputs) + len(outputs)

    @nki.jit
    def kernel(mass, position, velocity, internal_force, external_force, constrained, target_position, support_id, dt):
        slots = [nl.ndarray(shape, dtype=dtypes[index], buffer=nl.sbuf) for index, shape in enumerate(shapes)]
        args = mass, position, velocity, internal_force, external_force, constrained, target_position, support_id, dt
        for index, arg in enumerate(args):
            nisa.dma_copy(dst=slots[index], src=arg)
        execute_ops(slots, ops)
        results = []
        for index in outputs:
            result = nl.ndarray(shapes[index], dtype=nl.float32, buffer=nl.shared_hbm)
            nisa.dma_copy(dst=result, src=slots[index])
            results.append(result)
        return tuple(results)

    return MotionKernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions, cx.slot_bytes,
                        kernel, shapes[:len(inputs)], tuple(np.dtype(dtype) for dtype in dtypes[:len(inputs)]),
                        nsupport=nsupport)


def fem_prescribed_motion(mass, position, velocity, internal_force, external_force, constrained, target_position,
                          support_id, nsupport, dt, *, G=1):
    return build(position.shape[1], nsupport, G).run(
        mass, position, velocity, internal_force, external_force, constrained, target_position, support_id, dt)
