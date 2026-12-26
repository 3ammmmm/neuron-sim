"""One float32 brake step with static shaft routing and dynamic HBM ports."""

from dataclasses import dataclass, field
from math import factorial

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.runtime import conv as _conv
from neuron_sim.primitives.prim_recip import emit_div
from neuron_sim.primitives.prim_trig import emit_exp
from neuron_sim.types import Binding, make_data_class

BINDING = Binding('friction_brake_drive',
                  ('actuator_moment', 'shaft_velocity', 'inertia', 'request', 'max_torque', 'temperature', 'dt',
                   'ambient', 'capacity', 'conductance', 'onset', 'cutoff', 'dissipated_energy', 'enabled'),
                  ('available_torque', 'impulse', 'actuator_force', 'qfrc_actuator', 'shaft_velocity', 'heat',
                   'dissipated_energy', 'temperature'))
_FIELDS = tuple(dict.fromkeys(BINDING.reads + BINDING.writes))
_Data = make_data_class(_FIELDS)


@dataclass(frozen=True)
class BrakeSpec:
    shaft_id: tuple[int, ...]
    nshaft: int
    nv: int
    _kernels: dict = field(default_factory=dict, init=False, compare=False, repr=False)

    def __post_init__(self):
        indices = np.asarray(self.shaft_id)
        if (indices.ndim != 1 or not indices.size or indices.dtype.kind not in 'iu' or self.nv < 1
                or any(not 0 <= int(index) < self.nshaft for index in indices)):
            raise ValueError('invalid brake dimensions or shaft indices')
        object.__setattr__(self, 'shaft_id', tuple(map(int, indices)))

    def cache(self, key, factory):
        if key not in self._kernels:
            self._kernels[key] = factory()
        return self._kernels[key]


def bind(actuator_moment, shaft_velocity, inertia, request, max_torque, temperature, dt, ambient, capacity,
         conductance, onset, cutoff, *, dissipated_energy=0, enabled=True):
    """Broadcast inputs; shaft_id belongs to BrakeSpec."""
    if any(array.dtype != np.float32 for array in (actuator_moment, shaft_velocity, request, temperature)):
        raise TypeError('brake state and moments must be float32')
    nenv, nshaft = shaft_velocity.shape
    shape = request.shape
    if (request.ndim != 2 or shape[0] != nenv or temperature.shape != shape
            or actuator_moment.ndim != 3 or actuator_moment.shape[:2] != shape):
        raise ValueError('inconsistent brake shapes')
    enabled = np.broadcast_to(enabled, shape)
    if enabled.dtype != np.bool_ or np.ndim(dt) or not np.isfinite(dt) or dt < 0:
        raise ValueError('expected boolean enabled and finite nonnegative scalar dt')

    def port(value, target=shape):
        return np.broadcast_to(np.asarray(value, np.float32), target)

    return _Data(nenv, np.float32, actuator_moment, shaft_velocity, port(inertia, (nenv, nshaft)), request,
                 port(max_torque), temperature, port(dt), port(ambient), port(capacity), port(conductance),
                 port(onset), port(cutoff), port(dissipated_energy), enabled, np.empty_like(request),
                 np.empty_like(request), np.empty_like(request), np.empty((nenv, actuator_moment.shape[2]), np.float32),
                 np.empty_like(request))


def _minimum(cx, left, right):
    return cx.select(cx.binary('greater', left, right), right, left)


def _positive(cx, value):
    return cx.binary('greater', value, cx.binary('fill', value, 0.))


def _thermal(cx, start, heat):
    """Evaluate (1-exp(-r))/r directly by its series near the removable singularity."""
    ports = cx.fields
    rate = emit_div(cx, cx.binary('mul', ports['conductance'], ports['dt']), ports['capacity'])
    small = cx.binary('le', rate, 1.)
    negative = cx.binary('neg', rate)
    local = cx.select(small, negative, 0.)
    series = cx.binary('fill', rate, 1 / factorial(11))
    for order in range(10, 0, -1):
        cx.issue('mul', series, series, local)
        cx.issue('offset', series, series, 1 / factorial(order))
    fraction = cx.binary('sub', cx.binary('fill', rate, 1.), emit_exp(cx, negative))
    gain = emit_div(cx, fraction, cx.select(small, cx.binary('fill', rate, 1.), rate))
    cx.issue('copy_if', gain, series, small)
    cx.issue('copy_if', fraction, cx.binary('mul', rate, series), small)
    cooling = cx.binary('mul', cx.binary('sub', ports['ambient'], start), fraction)
    heating = cx.binary('mul', emit_div(cx, heat, ports['capacity']), gain)
    end = cx.binary('add', cx.binary('add', start, cooling), heating)
    advance = cx.select(ports['enabled'], _positive(cx, ports['dt']), 0.)
    cx.issue('copy_if', ports['temperature'], end, advance)
    history = ports['dissipated_energy']
    cx.issue('copy_if', history, cx.binary('add', cx.select(advance, history, 0.), heat), advance)


def _shaft_step(cx, shaft, total):
    ports = cx.fields
    velocity, inertia = ports['shaft_velocity'], ports['inertia']
    speed = cx.binary('abs', velocity)
    stop = cx.binary('mul', speed, inertia)
    requested = cx.binary('mul_rows', total, ports['dt'].rows(0, 1))
    budget = _minimum(cx, requested, stop)
    rest = cx.binary('sub', speed, emit_div(cx, budget, inertia))
    moving = cx.binary('mul', cx.binary('greater', stop, budget), _positive(cx, rest))
    remaining = cx.select(moving, rest, 0.)
    negative = cx.binary('lt', velocity, 0.)
    signed = cx.select(negative, cx.binary('neg', remaining), remaining)
    cx.issue('copy_if', velocity, cx.select(moving, signed, 0.), _positive(cx, budget))
    mean = cx.binary('scale', cx.binary('add', speed, remaining), 0.5)
    safe = cx.select(_positive(cx, total), total, 1.)
    share = emit_div(cx, ports['available_torque'], _conv.gather_static(cx, safe, shaft))
    magnitude = cx.binary('mul', share, _conv.gather_static(cx, budget, shaft))
    cx.issue('mul', ports['heat'], magnitude, _conv.gather_static(cx, mean, shaft))
    opposed = cx.select(_conv.gather_static(cx, negative, shaft), magnitude, cx.binary('neg', magnitude))
    cx.issue('copy', ports['impulse'], cx.select(_positive(cx, magnitude), opposed, 0.))


def emit(cx, model):
    ports = cx.fields
    enabled, cutoff = ports['enabled'], ports['cutoff']
    start = cx.select(enabled, ports['temperature'], ports['ambient'])
    fade = emit_div(cx, cx.binary('sub', cutoff, start), cx.binary('sub', cutoff, ports['onset']))
    fade = cx.select(cx.binary('greater', cutoff, start), fade, 0.)
    fade = cx.select(cx.binary('greater', start, ports['onset']), fade, 1.)
    limit = cx.binary('mul', ports['max_torque'], fade)
    available = ports['available_torque']
    cx.issue('copy', available, _minimum(cx, cx.select(enabled, ports['request'], 0.), limit))
    total = cx.binary('fill', ports['shaft_velocity'], 0.)
    _conv.scatter_add_static(cx, total, model.shaft_id, available)
    _shaft_step(cx, model.shaft_id, total)
    duration = cx.select(_positive(cx, ports['dt']), ports['dt'], 1.)
    force = ports['actuator_force']
    cx.issue('copy', force, emit_div(cx, ports['impulse'], duration))
    load = ports['qfrc_actuator']
    cx.issue('fill', load, load, 0.)
    for column in range(model.nv):
        moment = cx.select(enabled, ports['actuator_moment'].cols(column, 1), 0.)
        terms = cx.binary('mul', moment, force)
        component = load.cols(column, 1)
        for row in range(len(model.shaft_id)):
            cx.issue('add', component, component, terms.rows(row, 1))
        cx.release(moment)
        cx.release(terms)
    _thermal(cx, start, ports['heat'])


def build(m: BrakeSpec, G=1) -> _conv.Kernel:
    return m.cache((__name__, G), lambda: _build(m, G))


def _build(model, group):
    cx = _conv.Context(group)
    count = len(model.shaft_id)
    sizes = {'shaft_velocity': (model.nshaft, 1), 'inertia': (model.nshaft, 1),
             'actuator_moment': (count, model.nv), 'qfrc_actuator': (1, model.nv)}
    for name in _FIELDS:
        cx.fields[name] = cx.temp(*sizes.get(name, (count, 1)), nl.int32 if name == 'enabled' else nl.float32)
    emit(cx, model)
    shapes, dtypes, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    outputs = tuple(cx.fields[name].slot for name in BINDING.writes)
    cx.instructions['DMA'] = len(BINDING.reads) + len(outputs)

    @nki.jit
    def kernel(actuator_moment, shaft_velocity, inertia, request, max_torque, temperature, dt, ambient,
               capacity, conductance, onset, cutoff, dissipated_energy, enabled):
        inputs = (actuator_moment, shaft_velocity, inertia, request, max_torque, temperature, dt, ambient,
                  capacity, conductance, onset, cutoff, dissipated_energy, enabled)
        slots = [nl.ndarray(shapes[index], dtypes[index], buffer=nl.sbuf) for index in range(len(shapes))]
        for index in range(len(inputs)):
            nisa.dma_copy(dst=slots[index], src=inputs[index])
        _conv.execute_ops(slots, ops)
        results = []
        for index in outputs:
            result = nl.ndarray(shapes[index], nl.float32, buffer=nl.shared_hbm)
            nisa.dma_copy(dst=result, src=slots[index])
            results.append(result)
        return tuple(results)

    types = tuple(np.int32 if name == 'enabled' else np.float32 for name in BINDING.reads)
    return _conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, group, cx.instructions, cx.peak,
                        kernel, shapes[:len(types)], input_dtypes=types)
