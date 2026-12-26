"""Standalone float32 PBD prediction, before constraint projection."""

from types import SimpleNamespace
from typing import NamedTuple

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.runtime import conv
from neuron_sim.types import Binding


class Prediction(NamedTuple):
    original_position: np.ndarray
    predicted_velocity: np.ndarray
    predicted_position: np.ndarray
    dynamic: np.ndarray
    fixed: np.ndarray


BINDING = Binding('pbd_predict', ('timestep', 'position', 'velocity', 'inv_mass', 'force', 'gravity', 'valid'),
                  Prediction._fields)


def emit(cx, model, constants):
    fields = cx.fields
    inv_mass = fields['inv_mass']
    valid, dynamic, fixed = fields['valid'], fields['dynamic'], fields['fixed']
    speed, target = fields['predicted_velocity'], fields['predicted_position']
    cx.issue('copy', fields['original_position'], fields['position'])
    active_mass = cx.temp(*inv_mass.shape)
    cx.issue('fill', active_mass, active_mass, 0.)
    positive = cx.binary('greater', inv_mass, active_mass)
    cx.issue('fill', dynamic, dynamic, 0)
    cx.issue('copy_if', dynamic, valid, positive)
    cx.issue('sub', fixed, valid, dynamic)
    cx.release(positive)
    cx.issue('copy_if', active_mass, inv_mass, dynamic)

    work = cx.temp(*speed.shape)
    cx.issue('fill', work, work, 0.)
    cx.issue('fill', speed, speed, 0.)
    cx.issue('fill', target, target, 0.)
    for axis in range(3):
        cx.issue('copy_if', work.cols(axis), fields['force'].cols(axis), dynamic)
        cx.issue('mul', work.cols(axis), work.cols(axis), active_mass)
        cx.issue('copy_if', speed.cols(axis), fields['velocity'].cols(axis), dynamic)
        cx.issue('copy_if', target.cols(axis), fields['position'].cols(axis), valid)
    cx.release(active_mass)
    gravity = cx.temp(*speed.shape)
    cx.issue('fill', gravity, gravity, 1.)
    cx.issue('mul_rows', gravity, gravity, fields['gravity'])
    cx.issue('add', work, work, gravity)
    cx.release(gravity)
    cx.issue('mul_rows', work, work, fields['timestep'])
    cx.issue('add', work, speed, work)
    for axis in range(3):
        cx.issue('copy_if', speed.cols(axis), work.cols(axis), dynamic)
    cx.issue('mul_rows', work, speed, fields['timestep'])
    cx.issue('add', work, target, work)
    for axis in range(3):
        cx.issue('copy_if', target.cols(axis), work.cols(axis), dynamic)
    cx.release(work)


def build(m, G=1):
    """The standalone particle model is its static particle count."""
    cx = conv.Context(G)
    for name in (*BINDING.reads, *BINDING.writes):
        rows = 1 if name in ('timestep', 'gravity') else m
        mask = name in ('valid', 'dynamic', 'fixed')
        width = 1 if mask or name == 'inv_mass' else 3
        cx.fields[name] = cx.temp(rows, width, nl.int32 if mask else nl.float32)
    emit(cx, m, ())
    shapes, dtypes, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    inputs = len(BINDING.reads)
    outputs = tuple(cx.fields[name].slot for name in BINDING.writes)
    cx.instructions['DMA'] += inputs + len(outputs)

    @nki.jit
    def predict_kernel(timestep, position, velocity, inv_mass, force, gravity, valid):
        slots = [nl.ndarray(shapes[index], dtype=dtypes[index], buffer=nl.sbuf) for index in range(len(shapes))]
        for index, field in enumerate((timestep, position, velocity, inv_mass, force, gravity, valid)):
            nisa.dma_copy(dst=slots[index], src=field)
        conv.execute_ops(slots, ops)
        result = []
        for index in outputs:
            out = nl.ndarray(shapes[index], dtype=dtypes[index], buffer=nl.shared_hbm)
            nisa.dma_copy(dst=out, src=slots[index])
            result.append(out)
        return tuple(result)

    return conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions, cx.slot_bytes,
                       predict_kernel, shapes[:inputs], (np.float32,) * 6 + (np.int32,))


def pbd_predict(timestep, position, velocity, inv_mass, force, gravity, valid) -> Prediction:
    """Pack shared step parameters and simulate one launch per 128 environments."""
    if (position.ndim != 3 or position.shape[-1] != 3
            or velocity.shape != position.shape or force.shape != position.shape):
        raise ValueError('expected matching (nenv, nparticle, 3) particle vectors')
    if inv_mass.shape != position.shape[:2] or valid.shape != inv_mass.shape or valid.dtype != np.bool_:
        raise ValueError('expected per-particle inverse mass and boolean validity')
    if any(array.dtype != np.float32 for array in (position, velocity, force, inv_mass)):
        raise TypeError('kernel simulation requires float32 particle arrays')
    timestep, gravity = np.asarray(timestep, np.float32), np.asarray(gravity, np.float32)
    if timestep.ndim or gravity.shape != (3,):
        raise ValueError('expected scalar timestep and xyz gravity')
    if not (inv_mass[valid] >= 0).all():
        raise ValueError('valid particles require nonnegative inverse mass')
    nenv, particles = valid.shape
    if not nenv or not particles:
        return Prediction(position.copy(), velocity.copy(), position.copy(), valid.copy(), valid.copy())
    kernel = build(particles)
    data = SimpleNamespace(nenv=nenv, timestep=np.broadcast_to(timestep, (nenv, 3)), position=position,
                           velocity=velocity, inv_mass=inv_mass, force=force,
                           gravity=np.broadcast_to(gravity, (nenv, 3)), valid=valid)
    batches = [kernel.simulate_batch(*args) for args in kernel.batches(data)]
    arrays = [np.concatenate(parts).reshape(-1, *parts[0].shape[2:])[:nenv] for parts in zip(*batches, strict=True)]
    return Prediction(*arrays[:3], *(mask[..., 0].astype(bool) for mask in arrays[3:]))
