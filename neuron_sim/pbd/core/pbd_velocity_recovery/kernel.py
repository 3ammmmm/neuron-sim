"""Standalone float32 PBD velocity recovery from two position fields."""

from types import SimpleNamespace

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.runtime import conv
from neuron_sim.primitives.prim_recip import emit_div
from neuron_sim.types import Binding

BINDING = Binding('pbd_velocity_recovery',
                  ('timestep', 'original_position', 'projected_position', 'inv_mass', 'valid'), ('velocity',))


def emit(cx, model, constants):
    fields = cx.fields
    mass = fields['inv_mass']
    zero = cx.binary('fill', mass, 0.)
    positive = cx.binary('greater', mass, zero)
    cx.release(zero)
    dynamic = cx.select(fields['valid'], positive, 0.)
    cx.release(positive)

    velocity = fields['velocity']
    original = cx.binary('fill', velocity, 0.)
    cx.issue('fill', velocity, velocity, 0.)
    for axis in range(3):
        cx.issue('copy_if', original.cols(axis), fields['original_position'].cols(axis), dynamic)
        cx.issue('copy_if', velocity.cols(axis), fields['projected_position'].cols(axis), dynamic)
    cx.release(dynamic)
    cx.issue('sub', velocity, velocity, original)
    cx.release(original)
    step = cx.binary('fill', velocity, 1.)
    cx.issue('mul_rows', step, step, fields['timestep'])
    result = emit_div(cx, velocity, step, exact=True)
    cx.issue('copy', velocity, result)
    cx.release(result)
    cx.release(step)


def build(m, G=1):
    """Build for a static particle count, independent of frame and batch count."""
    cx = conv.Context(G)
    for name in (*BINDING.reads, *BINDING.writes):
        rows = 1 if name == 'timestep' else m
        width = 1 if name in ('inv_mass', 'valid') else 3
        cx.fields[name] = cx.temp(rows, width, nl.int32 if name == 'valid' else nl.float32)
    emit(cx, m, ())
    shapes, dtypes, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    inputs = len(BINDING.reads)
    output = cx.fields['velocity'].slot
    cx.instructions['DMA'] += inputs + 1

    @nki.jit
    def recover_kernel(timestep, original_position, projected_position, inv_mass, valid):
        slots = [nl.ndarray(shapes[index], dtype=dtypes[index], buffer=nl.sbuf) for index in range(len(shapes))]
        for index, field in enumerate((timestep, original_position, projected_position, inv_mass, valid)):
            nisa.dma_copy(dst=slots[index], src=field)
        conv.execute_ops(slots, ops)
        velocity = nl.ndarray(shapes[output], dtype=nl.float32, buffer=nl.shared_hbm)
        nisa.dma_copy(dst=velocity, src=slots[output])
        return velocity

    return conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions, cx.slot_bytes,
                       recover_kernel, shapes[:inputs], (np.float32,) * 4 + (np.int32,))


def pbd_velocity_recovery(timestep, original_position, projected_position, inv_mass, valid) -> np.ndarray:
    """Validate the inputs and simulate one physical batch per 128 environments."""
    shape = original_position.shape
    if len(shape) != 3 or shape[-1] != 3 or projected_position.shape != shape:
        raise ValueError('expected matching (nenv, nparticle, 3) positions')
    if inv_mass.shape != shape[:2] or valid.shape != shape[:2] or valid.dtype != np.bool_:
        raise ValueError('expected per-particle inverse mass and boolean validity')
    if any(array.dtype != np.float32 for array in (original_position, projected_position, inv_mass)):
        raise TypeError('kernel simulation requires float32 particle arrays')
    step = np.asarray(timestep, dtype=np.float32)
    if step.ndim or not np.isfinite(step) or step <= 0:
        raise ValueError('expected a finite positive scalar timestep')
    if not (inv_mass[valid] >= 0).all():
        raise ValueError('valid particles require nonnegative inverse mass')
    nenv, particles = valid.shape
    if not nenv or not particles:
        return np.empty_like(original_position)
    kernel = build(particles)
    data = SimpleNamespace(nenv=nenv, timestep=np.broadcast_to(step, (nenv, 3)), original_position=original_position,
                           projected_position=projected_position, inv_mass=inv_mass, valid=valid)
    batches = [kernel.simulate_batch(*args) for args in kernel.batches(data)]
    return np.concatenate(batches).reshape(-1, particles, 3)[:nenv]
