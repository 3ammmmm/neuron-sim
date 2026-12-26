"""Standalone float32 drive history and transmission loads on resident NKI tiles."""

from dataclasses import dataclass, field
from typing import NamedTuple

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.runtime import conv as _conv
from neuron_sim.primitives.prim_recip import emit_div
from neuron_sim.primitives.prim_trig import emit_exp
from neuron_sim.types import Binding, make_data_class

BINDING = Binding('drive_presliding',
                  ('actuator_moment', 'qvel', 'command', 'displacement', 'timestep', 'stiffness',
                   'static_friction', 'dynamic_friction', 'stribeck_velocity', 'viscous', 'enabled', 'reset'),
                  ('displacement', 'actuator_velocity', 'friction_force', 'actuator_force', 'qfrc_actuator'))
_Data = make_data_class(BINDING.reads + BINDING.writes[1:])


@dataclass(frozen=True)
class DriveSpec:
    nu: int
    nv: int
    _kernels: dict = field(default_factory=dict, compare=False, repr=False, init=False)

    def cache(self, key, factory):
        if key not in self._kernels:
            self._kernels[key] = factory()
        return self._kernels[key]


class PreslidingResult(NamedTuple):
    displacement: np.ndarray
    actuator_velocity: np.ndarray
    friction_force: np.ndarray
    actuator_force: np.ndarray
    qfrc_actuator: np.ndarray


def bind(actuator_moment, qvel, command, displacement, timestep, stiffness, static_friction,
         dynamic_friction, stribeck_velocity, viscous, *, enabled=True, reset=False):
    nenv, nu, nv = actuator_moment.shape
    shape = (nenv, nu)
    params = stiffness, static_friction, dynamic_friction, stribeck_velocity, viscous
    if any(array.dtype != np.float32 for array in (actuator_moment, qvel, command, displacement, *params)):
        raise TypeError('expected float32 drive inputs')
    if qvel.shape != (nenv, nv) or command.shape != shape or displacement.shape != shape:
        raise ValueError('inconsistent transmission or drive shapes')
    if any(array.shape != (nu,) or not np.isfinite(array).all() for array in params):
        raise ValueError('expected finite per-axis parameters')
    dt = np.asarray(timestep, np.float32)
    if (dt.ndim or not np.isfinite(dt) or dt < 0 or (stiffness <= 0).any() or (stribeck_velocity <= 0).any()
            or (static_friction < dynamic_friction).any() or (dynamic_friction < 0).any() or (viscous < 0).any()):
        raise ValueError('invalid drive parameters')
    enabled = np.broadcast_to(enabled, shape)
    reset = np.broadcast_to(reset, (nenv,))
    if enabled.dtype != bool or reset.dtype != bool:
        raise TypeError('expected boolean masks')
    fields = (np.broadcast_to(value, shape) for value in (dt, *params))
    data = _Data(nenv, np.float32, actuator_moment, qvel, command, displacement, *fields, enabled,
                 np.broadcast_to(reset[:, None], shape), *(np.empty_like(command) for _ in range(3)),
                 np.empty_like(qvel))
    return DriveSpec(nu, nv), data


def _weight(cx, exponent, decay):
    """Compute -expm1(x) without cancellation near zero, for x <= 0."""
    small = cx.binary('ge', exponent, -0.125)
    arg = cx.select(small, exponent, 0.)
    series = cx.binary('scale', arg, 1 / 120)
    for coefficient in (1 / 24, 1 / 6, 0.5, 1.):
        cx.issue('offset', series, series, coefficient)
        cx.issue('mul', series, series, arg)
    cx.release(arg)
    weight = cx.binary('offset', decay, -1.)
    cx.issue('copy_if', weight, series, small)
    cx.issue('neg', weight, weight)
    cx.release(small)
    cx.release(series)
    return weight


def emit(cx, actuator_moment, qvel, command, displacement, timestep, stiffness, static_friction,
         dynamic_friction, stribeck_velocity, viscous, enabled, reset):
    """Borrow the twelve input tiles and return five owned tiles in binding order."""
    nu, nv = actuator_moment.shape
    moment = cx.binary('fill', actuator_moment, 0.)
    for col in range(nv):
        cx.issue('copy_if', moment.cols(col), actuator_moment.cols(col), enabled)
    products = cx.binary('mul_rows', moment, qvel)
    speed = cx.temp(nu, 1)
    cx.issue('sum_cols', speed, products)
    cx.release(products)
    velocity = cx.select(enabled, speed, 0.)
    cx.release(speed)

    ratio = emit_div(cx, velocity, stribeck_velocity)
    cx.issue('mul', ratio, ratio, ratio)
    cx.issue('neg', ratio, ratio)
    curve = emit_exp(cx, ratio)
    cx.release(ratio)
    limit = cx.binary('sub', static_friction, dynamic_friction)
    cx.issue('mul', limit, limit, curve)
    cx.release(curve)
    cx.issue('add', limit, limit, dynamic_friction)
    distance = emit_div(cx, limit, stiffness)
    cx.release(limit)
    zero = cx.binary('fill', distance, 0.)
    dry = cx.binary('greater', distance, zero)
    safe = cx.select(dry, distance, 1.)
    travel = cx.binary('abs', velocity)
    cx.issue('mul', travel, travel, timestep)
    exponent = emit_div(cx, travel, safe)
    cx.release(safe)
    cx.issue('neg', exponent, exponent)
    decay = emit_exp(cx, exponent)
    weight = _weight(cx, exponent, decay)
    cx.release(exponent)
    negative = cx.binary('lt', velocity, 0.)
    reverse = cx.binary('neg', distance)
    cx.issue('copy_if', distance, reverse, negative)
    cx.release(reverse)
    cx.release(negative)
    cx.issue('mul', weight, weight, distance)
    cx.release(distance)
    state = cx.select(reset, zero, displacement)
    cx.issue('mul', decay, decay, state)
    cx.issue('add', decay, decay, weight)
    cx.release(weight)
    moving = cx.binary('greater', travel, zero)
    cx.release(travel)
    updated = cx.select(moving, decay, state)
    cx.release(moving)
    cx.release(decay)
    active = cx.select(dry, updated, zero)
    cx.release(updated)
    cx.release(dry)
    cx.release(zero)
    cx.issue('copy_if', state, active, enabled)
    cx.release(active)

    resistance = cx.binary('mul', stiffness, state)
    drag = cx.binary('mul', viscous, velocity)
    cx.issue('add', resistance, resistance, drag)
    cx.release(drag)
    friction = cx.select(enabled, resistance, 0.)
    cx.issue('sub', resistance, command, friction)
    force = cx.select(enabled, resistance, 0.)
    cx.release(resistance)
    for col in range(nv):
        cx.issue('mul', moment.cols(col), moment.cols(col), force)
    load = cx.binary('copy', moment.rows(0, 1))
    for axis in range(1, nu):
        cx.issue('add', load, load, moment.rows(axis, 1))
    cx.release(moment)
    return state, velocity, friction, force, load


def build(m=None, G=1, *, nu=1, nv=1):
    if m is not None:
        return m.cache((__name__, G), lambda: build(G=G, nu=m.nu, nv=m.nv))
    if min(nu, nv) < 1:
        raise ValueError('positive drive and velocity dimensions required')
    cx = _conv.Context(G)
    inputs = [cx.temp(nu, nv), cx.temp(1, nv)] + [cx.temp(nu, 1) for _ in range(8)]
    inputs.extend(cx.temp(nu, 1, nl.int32) for _ in range(2))
    outputs = tuple(tile.slot for tile in emit(cx, *inputs))
    shapes, dtypes, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    cx.instructions['DMA'] = len(inputs) + len(outputs)

    @nki.jit
    def kernel(actuator_moment, qvel, command, displacement, timestep, stiffness, static_friction,
               dynamic_friction, stribeck_velocity, viscous, enabled, reset):
        sources = (actuator_moment, qvel, command, displacement, timestep, stiffness, static_friction,
                   dynamic_friction, stribeck_velocity, viscous, enabled, reset)
        slots = [nl.ndarray(shape, dtypes[index], buffer=nl.sbuf) for index, shape in enumerate(shapes)]
        for index, source in enumerate(sources):
            nisa.dma_copy(dst=slots[index], src=source)
        _conv.execute_ops(slots, ops)
        result = []
        for index in outputs:
            target = nl.ndarray(shapes[index], nl.float32, buffer=nl.shared_hbm)
            nisa.dma_copy(dst=target, src=slots[index])
            result.append(target)
        return tuple(result)

    return _conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions, cx.slot_bytes,
                        kernel, shapes[:len(inputs)], (np.float32,) * 10 + (np.int32,) * 2)


def run(*args, **kwargs):
    model, data = bind(*args, **kwargs)
    result = build(model).simulate(data)
    return PreslidingResult(*(getattr(result, name) for name in BINDING.writes))
