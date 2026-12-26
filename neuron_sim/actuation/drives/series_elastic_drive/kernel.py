"""Implicit series-elastic drive with per-environment state commits."""

from typing import NamedTuple

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.runtime import conv as _conv
from neuron_sim.primitives.prim_recip import emit_recip
from neuron_sim.types import Binding, make_data_class


class SeriesElasticResult(NamedTuple):
    rotor_velocity: np.ndarray
    deflection: np.ndarray
    qvel: np.ndarray
    motor_torque: np.ndarray
    actuator_force: np.ndarray
    qfrc_actuator: np.ndarray


BINDING = Binding(
    'series_elastic_drive',
    ('rotor_velocity', 'deflection', 'qvel', 'ctrl', 'qfrc_applied', 'load_invweight', 'timestep',
     'gear', 'rotor_inertia', 'stiffness', 'damping', 'ctrlrange', 'reset', 'selected'),
    SeriesElasticResult._fields,
)
_Data = make_data_class(BINDING.reads + BINDING.writes[3:])


def _vector_seed(cx, value):
    return cx.binary('recip_exact', value)


def emit(cx, model=None, constants=()):
    """Replace the six output bindings, retaining caller ownership of all inputs."""
    (rotor, stretch, load, ctrl, applied, mobility, dt, gear, inertia, stiffness, damping,
     limits, reset, selected) = (cx.fields[name] for name in BINDING.reads)
    keep = cx.binary('lt', reset, 1.)
    start_rotor, start_stretch, start_load = (cx.select(keep, field, 0.) for field in (rotor, stretch, load))
    cx.release(keep)
    low, high = limits.cols(0), limits.cols(1)
    clip = cx.binary('greater', low, ctrl)
    motor = cx.select(clip, low, ctrl)
    cx.issue('greater', clip, ctrl, high)
    cx.issue('copy_if', motor, high, clip)
    cx.release(clip)

    rotor_step = emit_recip(cx, inertia, seed=_vector_seed, steps=0)
    cx.issue('mul', rotor_step, dt, rotor_step)
    load_step = cx.binary('mul', dt, mobility)
    free_rotor = cx.binary('mul', rotor_step, motor)
    cx.issue('add', free_rotor, start_rotor, free_rotor)
    free_load = cx.binary('mul', load_step, applied)
    cx.issue('add', free_load, start_load, free_load)
    feedback = cx.binary('mul', dt, stiffness)
    cx.issue('add', feedback, damping, feedback)
    denominator = cx.binary('mul', gear, gear)
    cx.issue('mul', denominator, denominator, load_step)
    cx.issue('add', denominator, rotor_step, denominator)
    cx.issue('mul', denominator, feedback, denominator)
    cx.issue('offset', denominator, denominator, 1.)
    inverse = emit_recip(cx, denominator, seed=_vector_seed, steps=0)
    cx.release(denominator)

    force = cx.binary('mul', gear, free_load)
    cx.issue('sub', force, free_rotor, force)
    cx.issue('mul', force, feedback, force)
    cx.issue('mul', feedback, stiffness, start_stretch)
    cx.issue('add', force, feedback, force)
    cx.release(feedback)
    cx.issue('mul', force, force, inverse)
    cx.release(inverse)
    transmitted = cx.binary('mul', gear, force)

    moving = cx.binary('mask_bits', load_step, 0x7fffffff)
    cx.issue('mul', load_step, load_step, transmitted)
    cx.issue('add', free_load, free_load, load_step)
    cx.release(load_step)
    cx.issue('copy_if', start_load, free_load, moving)
    cx.release(free_load)
    cx.issue('mask_bits', moving, dt, 0x7fffffff)
    cx.issue('mul', rotor_step, rotor_step, force)
    cx.issue('sub', free_rotor, free_rotor, rotor_step)
    cx.release(rotor_step)
    cx.issue('copy_if', start_rotor, free_rotor, moving)
    cx.release(free_rotor)
    delta = cx.binary('mul', gear, start_load)
    cx.issue('sub', delta, start_rotor, delta)
    cx.issue('mul', delta, dt, delta)
    cx.issue('add', delta, start_stretch, delta)
    cx.issue('copy_if', start_stretch, delta, moving)
    cx.release(delta)
    cx.release(moving)

    candidates = (start_rotor, start_stretch, start_load, motor, force, transmitted)
    for name, value, previous in zip(BINDING.writes, candidates, (rotor, stretch, load, 0., 0., 0.), strict=True):
        cx.fields[name] = cx.select(selected, value, previous)
        cx.release(value)


def build(m=None, G=1, *, nu=1):
    """Specialize the number of independent pairs, keeping all coefficients live."""
    if m is not None:
        return m.cache((__name__, G), lambda: build(G=G, nu=m.nu))
    if type(nu) is not int or nu < 1:
        raise ValueError('expected positive nu')
    cx = _conv.Context(G)
    for name in BINDING.reads:
        dtype = nl.int32 if name in ('reset', 'selected') else nl.float32
        cx.fields[name] = cx.temp(nu, 2 if name == 'ctrlrange' else 1, dtype)
    emit(cx)
    shapes, dtypes, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    outputs = tuple(cx.fields[name].slot for name in BINDING.writes)
    cx.instructions['DMA'] = len(BINDING.reads) + len(outputs)

    @nki.jit
    def kernel(rotor_velocity, deflection, qvel, ctrl, qfrc_applied, load_invweight, timestep,
               gear, rotor_inertia, stiffness, damping, ctrlrange, reset, selected):
        inputs = (rotor_velocity, deflection, qvel, ctrl, qfrc_applied, load_invweight, timestep,
                  gear, rotor_inertia, stiffness, damping, ctrlrange, reset, selected)
        slots = [nl.ndarray(shape, dtypes[index], buffer=nl.sbuf) for index, shape in enumerate(shapes)]
        for index, source in enumerate(inputs):
            nisa.dma_copy(dst=slots[index], src=source)
        _conv.execute_ops(slots, ops)
        results = []
        for index in outputs:
            result = nl.ndarray(shapes[index], nl.float32, buffer=nl.shared_hbm)
            nisa.dma_copy(dst=result, src=slots[index])
            results.append(result)
        return tuple(results)

    return _conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions, cx.slot_bytes,
                        kernel, shapes[:len(BINDING.reads)], (np.float32,) * 12 + (np.int32,) * 2)


def bind(rotor_velocity, deflection, qvel, ctrl, qfrc_applied, load_invweight, timestep,
         gear, rotor_inertia, stiffness, damping, ctrlrange, *, reset=False, selected=True):
    """Pack inputs; coefficients may also have an environment axis."""
    state = (rotor_velocity, deflection, qvel, ctrl, qfrc_applied, load_invweight)
    if qvel.ndim != 2 or any(field.shape != qvel.shape or field.dtype != np.float32 for field in state):
        raise ValueError('expected matching (nenv, nu) float32 fields')
    nenv, nu = qvel.shape
    params = (gear, rotor_inertia, stiffness, damping, ctrlrange)
    for field, tail in zip(params, ((nu,),) * 4 + ((nu, 2),), strict=True):
        if field.shape not in (tail, (nenv, *tail)) or field.dtype != np.float32 or not np.isfinite(field).all():
            raise ValueError('expected finite float32 drive parameters')
    dt = np.asarray(timestep, np.float32)
    if (dt.ndim or not np.isfinite(dt) or dt < 0 or (rotor_inertia <= 0).any() or (stiffness < 0).any()
            or (damping < 0).any() or not np.isfinite(load_invweight).all() or (load_invweight < 0).any()
            or (ctrlrange[..., 0] > ctrlrange[..., 1]).any()):
        raise ValueError('invalid timestep, inertia, elasticity or motor limits')
    masks = [np.broadcast_to(value, (nenv,))[:, None] for value in (reset, selected)]
    if any(mask.dtype != np.bool_ for mask in masks):
        raise ValueError('expected boolean reset and selected')
    fields = [np.broadcast_to(value, qvel.shape) for value in (dt, gear, rotor_inertia, stiffness, damping)]
    limits = np.broadcast_to(ctrlrange, (nenv, nu, 2))
    return _Data(nenv, np.float32, *state, *fields, limits, *(np.broadcast_to(mask, qvel.shape) for mask in masks),
                 *(np.empty_like(qvel) for _ in range(3)))


def step(*args, **kwargs):
    """Simulate one step. Unselected pairs retain state and emit zero torques."""
    data = bind(*args, **kwargs)
    result = build(nu=data.qvel.shape[1]).simulate(data)
    return SeriesElasticResult(*(getattr(result, name) for name in BINDING.writes))
