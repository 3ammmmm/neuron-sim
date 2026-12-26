"""Resident generalized Maxwell branches with prescribed endpoint motion."""

from types import SimpleNamespace
from typing import NamedTuple

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.runtime import conv as _conv
from neuron_sim.primitives.prim_recip import emit_div
from neuron_sim.primitives.prim_trig import emit_exp
from neuron_sim.types import Binding


class ViscoLinkResult(NamedTuple):
    branch_strain: np.ndarray
    drive_force: np.ndarray
    load_force: np.ndarray
    stored_energy: np.ndarray
    dissipated_energy: np.ndarray


BINDING = Binding('drive_visco_link', ('drive_position', 'load_position', 'drive_velocity', 'load_velocity',
                                      'stiffness', 'branch_stiffness', 'relaxation_time', 'timestep',
                                      'branch_strain', 'enabled', 'reset'), ViscoLinkResult._fields)


def _polynomial(cx, value, coefficients):
    result = cx.binary('scale', value, coefficients[0])
    for index, coefficient in enumerate(coefficients[1:]):
        if index:
            cx.issue('mul', result, result, value)
        cx.issue('offset', result, result, coefficient)
    return result


def _decay(cx, ratio):
    """Return exp(-r), 1-exp(-r), tanh(r/2), loss weight and cubic residual."""
    negative = cx.binary('neg', ratio)
    decay = emit_exp(cx, negative)
    cx.release(negative)
    small = cx.binary('le', ratio, 1.)
    reduced = cx.select(small, ratio, 0.)
    series = _polynomial(cx, reduced, (-1/3628800, 1/362880, -1/40320, 1/5040, -1/720, 1/120, -1/24, 1/6, -.5, 1.))
    cx.issue('mul', series, series, reduced)
    gain = cx.binary('neg', decay)
    cx.issue('offset', gain, gain, 1.)
    cx.issue('copy_if', gain, series, small)
    cx.issue('neg', series, series)
    cx.issue('offset', series, series, 1.)
    cx.issue('copy_if', decay, series, small)
    cx.release(series)
    denominator = cx.binary('offset', decay, 1.)
    half = emit_div(cx, gain, denominator)
    weight = cx.binary('mul', gain, denominator)
    cx.release(denominator)
    cx.issue('scale', weight, weight, .5)
    residual = cx.binary('scale', half, -2.)
    cx.issue('add', residual, residual, ratio)
    cx.issue('lt', small, ratio, .5)
    square = cx.binary('mul', reduced)
    series = _polynomial(cx, square, (-31/362880, 17/20160, -1/120, 1/12))
    cx.issue('mul', series, series, square)
    cx.issue('mul', series, series, reduced)
    cx.issue('copy_if', residual, series, small)
    for tile in (small, reduced, square, series):
        cx.release(tile)
    return decay, gain, half, weight, residual


def emit(cx, drive_position, load_position, drive_velocity, load_velocity, stiffness, branch_stiffness,
         relaxation_time, timestep, branch_strain, enabled, reset):
    """Advance all [128,G,nu,nbranch] lanes and reduce only the branch axis."""
    nu, width = branch_strain.shape

    def expand(field):
        result = cx.temp(nu, width)
        for column in range(width):
            cx.issue('copy', result.cols(column), field)
        return result

    def total(field):
        result = cx.temp(nu, 1)
        cx.issue('sum_cols', result, field)
        cx.release(field)
        return result

    stretch = cx.binary('sub', drive_position, load_position)
    speed = cx.binary('sub', drive_velocity, load_velocity)
    extension = cx.binary('mul', timestep, speed)
    cx.issue('add', extension, extension, stretch)
    state = expand(stretch)
    cx.release(stretch)
    state0 = cx.select(reset, state, branch_strain)
    cx.release(state)
    modulus = cx.select(enabled, branch_stiffness, 0.)
    zero = cx.binary('fill', modulus, 0.)
    active = cx.binary('greater', modulus, zero)
    tau = cx.select(active, relaxation_time, 1.)
    dt = expand(timestep)
    advance = cx.binary('greater', dt, zero)
    cx.release(zero)
    cx.issue('mul', advance, advance, active)
    ratio = emit_div(cx, dt, tau)
    cx.release(dt)
    expanded = expand(speed)
    cx.release(speed)
    target = cx.select(active, expanded, 0.)
    cx.release(expanded)
    cx.issue('mul', target, target, tau)
    cx.release(tau)
    initial = cx.select(active, state0, 0.)
    cx.release(active)
    decay, gain, half, weight, residual = _decay(cx, ratio)
    cx.release(ratio)
    end = cx.binary('mul', initial, decay)
    cx.release(decay)
    cx.issue('mul', gain, gain, target)
    cx.issue('add', end, end, gain)
    cx.release(gain)
    cx.issue('copy_if', state0, end, advance)
    cx.release(advance)

    cx.issue('mul', half, half, target)
    cx.issue('add', half, half, initial)
    cx.release(initial)
    cx.issue('mul', half, half)
    cx.issue('mul', weight, weight, half)
    cx.release(half)
    cx.issue('mul', target, target)
    cx.issue('mul', residual, residual, target)
    cx.release(target)
    cx.issue('add', weight, weight, residual)
    cx.release(residual)
    cx.issue('mul', weight, weight, modulus)
    dissipated = total(weight)
    force = total(cx.binary('mul', modulus, end))
    cx.issue('mul', end, end)
    cx.issue('mul', end, end, modulus)
    cx.release(modulus)
    stored = total(end)
    spring = cx.binary('mul', stiffness, extension)
    cx.issue('add', force, force, spring)
    cx.release(spring)
    cx.issue('mul', extension, extension)
    cx.issue('mul', extension, extension, stiffness)
    cx.issue('add', stored, stored, extension)
    cx.release(extension)
    cx.issue('scale', stored, stored, .5)
    return state0, cx.binary('neg', force), force, stored, dissipated


def build(nu, nbranch, G=1):
    """Specialize only the independent array dimensions, not the material or motion."""
    if nu < 1 or nbranch < 1:
        raise ValueError('expected positive link and branch counts')
    cx = _conv.Context(G)
    inputs = [cx.temp(nu, width) for width in (1, 1, 1, 1, 1, nbranch, nbranch, 1, nbranch)]
    inputs.extend(cx.temp(nu, nbranch, nl.int32) for _ in range(2))
    outputs = tuple(tile.slot for tile in emit(cx, *inputs))
    shapes, dtypes, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    cx.instructions['DMA'] = len(inputs) + len(outputs)
    if cx.slot_bytes > _conv.CAPACITY:
        raise _conv.CapacityError(f'{cx.slot_bytes} bytes/partition')

    @nki.jit
    def kernel(drive, load, motor_speed, load_speed, spring, branch, tau, dt, history, enabled, reset):
        slots = [nl.ndarray(shape, dtypes[index], buffer=nl.sbuf) for index, shape in enumerate(shapes)]
        fields = (drive, load, motor_speed, load_speed, spring, branch, tau, dt, history, enabled, reset)
        for index, field in enumerate(fields):
            nisa.dma_copy(dst=slots[index], src=field)
        _conv.execute_ops(slots, ops)
        result = []
        for index in outputs:
            output = nl.ndarray(shapes[index], nl.float32, buffer=nl.shared_hbm)
            nisa.dma_copy(dst=output, src=slots[index])
            result.append(output)
        return tuple(result)

    return _conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions, cx.slot_bytes,
                        kernel, shapes[:len(inputs)], (np.float32,) * 9 + (np.int32,) * 2)


def step(drive_position, load_position, drive_velocity, load_velocity, stiffness, branch_stiffness,
         relaxation_time, timestep, branch_strain=None, *, enabled=True, reset=False, G=1, launch=None):
    """Run one float32 step; launch(kernel, *batch) defaults to NKI simulation."""
    motion = drive_position, load_position, drive_velocity, load_velocity
    nenv, nu = drive_position.shape
    if any(field.dtype != np.float32 or field.shape != (nenv, nu) for field in motion):
        raise ValueError('expected matching float32 endpoints')
    branch = np.asarray(branch_stiffness, np.float32)
    if branch.ndim != 2 or branch.shape[0] != nu:
        raise ValueError('expected (nu, nbranch) stiffness')
    shape = (nenv, *branch.shape)
    spring = np.broadcast_to(np.asarray(stiffness, np.float32), (nu,))
    times = np.broadcast_to(np.asarray(relaxation_time, np.float32), branch.shape)
    dt = np.asarray(timestep, np.float32)
    if dt.ndim or dt < 0 or not np.isfinite(dt):
        raise ValueError('expected finite nonnegative scalar timestep')
    if any(not np.isfinite(field).all() or (field < 0).any() for field in (spring, branch)):
        raise ValueError('expected finite nonnegative stiffness')
    enabled = np.broadcast_to(enabled, shape)
    reset = np.broadcast_to(reset, (nenv,))
    if enabled.dtype != np.bool_ or reset.dtype != np.bool_:
        raise ValueError('expected boolean masks')
    if (enabled & (branch > 0) & ((times <= 0) | ~np.isfinite(times))).any():
        raise ValueError('expected finite positive active relaxation times')
    if branch_strain is None:
        branch_strain = np.zeros(shape, np.float32)
        reset = np.ones(nenv, bool)
    if branch_strain.shape != shape or branch_strain.dtype != np.float32:
        raise ValueError('expected matching float32 branch strain')
    if not nenv or not nu:
        return ViscoLinkResult(branch_strain.copy(), *(np.empty_like(drive_position) for _ in range(4)))
    if not branch.shape[1]:
        branch = np.zeros((nu, 1), np.float32)
        times = np.ones_like(branch)
        enabled = branch_strain = np.zeros((nenv, nu, 1), np.float32)
    kernel = build(nu, branch.shape[1], G)
    fields = (*motion, np.broadcast_to(spring, drive_position.shape), np.broadcast_to(branch, enabled.shape),
              np.broadcast_to(times, enabled.shape), np.broadcast_to(dt, drive_position.shape), branch_strain,
              enabled, np.broadcast_to(reset[:, None, None], enabled.shape))
    data = SimpleNamespace(nenv=nenv, **dict(zip(kernel.reads, fields, strict=True)))
    batches = [kernel.simulate_batch(*args) if launch is None else launch(kernel, *args)
               for args in kernel.batches(data)]
    history, *reduced = (np.concatenate(parts) for parts in zip(*batches, strict=True))
    return ViscoLinkResult(history.reshape(-1, nu, branch.shape[1])[:nenv, :, :shape[2]],
                           *(field.reshape(-1, nu)[:nenv] for field in reduced))
