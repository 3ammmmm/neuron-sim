"""Independent float32 clutch pairs, with free shaft speeds supplied by the caller."""

from collections import namedtuple

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.runtime import conv as _conv
from neuron_sim.primitives.prim_recip import emit_recip
from neuron_sim.types import Binding, Model, Option, make_data_class

BINDING = Binding('drive_clutch_sync',
                  ('rotor_velocity', 'qvel', 'previous', 'ctrl', 'timestep', 'rotor_inertia',
                   'load_inertia', 'torque_limit', 'rise', 'fall'),
                  ('rotor_velocity', 'qvel', 'pressure', 'sync_impulse', 'impulse', 'actuator_force',
                   'dissipated_work', 'released', 'sliding', 'locked', 'history'))
_MODES = ('released', 'sliding', 'locked')
_Data = make_data_class(BINDING.reads + BINDING.writes[2:])
ClutchSyncResult = namedtuple('ClutchSyncResult', BINDING.writes)


def bind(rotor_velocity, qvel, previous, ctrl, timestep, rotor_inertia, load_inertia, torque_limit, rise, fall):
    """Broadcast only the independent binding's parameters, never computed state."""
    states = rotor_velocity, qvel, previous, ctrl
    shape = qvel.shape
    if len(shape) != 2 or any(value.shape != shape or value.dtype != np.float32 or not np.isfinite(value).all()
                              for value in states):
        raise ValueError('expected matching finite float32 (nenv, nu) arrays')
    if (previous < 0).any() or (previous > 1).any() or np.ndim(timestep):
        raise ValueError('expected pressure in [0, 1] and scalar timestep')
    params = []
    for index, value in enumerate((timestep, rotor_inertia, load_inertia, torque_limit, rise, fall)):
        array = np.asarray(value, np.float32)
        if not np.isfinite(array).all() or (array <= 0 if index < 3 else array < 0).any():
            raise ValueError(f'invalid {BINDING.reads[index + 4]}')
        params.append(np.broadcast_to(array, shape))
    outputs = [np.empty(shape, bool if name in _MODES else np.float32) for name in BINDING.writes[2:]]
    model = Model(Option(), {'nu': shape[1]}, {}, {}, np.float32)
    return model, _Data(shape[0], np.float32, *states, *params, *outputs)


def _clip(cx, dst, value, low, high):
    mask = cx.binary('greater', low, value)
    cx.issue('copy', dst, value)
    cx.issue('copy_if', dst, low, mask)
    cx.issue('greater', mask, value, high)
    cx.issue('copy_if', dst, high, mask)
    cx.release(mask)


def emit(cx, model, constants=None):
    fields = cx.fields
    rotor, load, old, target, dt, inertia, mass, limit, rise, fall = (fields[key] for key in BINDING.reads)
    pressure, sync, impulse = fields['pressure'], fields['sync_impulse'], fields['impulse']
    low = cx.binary('mul', fall, dt)
    high = cx.binary('mul', rise, dt)
    cx.issue('sub', low, old, low)
    cx.issue('add', high, old, high)
    advanced = cx.temp(*target.shape)
    _clip(cx, advanced, target, low, high)
    cx.issue('fill', low, low, 0.)
    cx.issue('fill', high, high, 1.)
    _clip(cx, pressure, advanced, low, high)
    cx.issue('copy', fields['history'], pressure)
    cx.release(advanced)
    cx.release(low)
    cx.release(high)

    budget = cx.binary('mul', dt, limit)
    cx.issue('mul', budget, budget, pressure)
    slip = cx.binary('sub', rotor, load)
    inv_rotor = emit_recip(cx, inertia)
    inv_load = emit_recip(cx, mass)
    inverse_sum = cx.binary('add', inv_rotor, inv_load)
    reduced = emit_recip(cx, inverse_sum)
    cx.issue('mul', sync, slip, reduced)
    cx.release(inverse_sum)
    cx.release(reduced)

    magnitude = cx.binary('abs', sync)
    over = cx.binary('greater', magnitude, budget)
    cx.release(magnitude)
    released = cx.binary('le', budget, 0.)
    engaged = cx.binary('lt', released, 1.)
    sliding = cx.binary('mul', engaged, over)
    locked = cx.binary('sub', engaged, sliding)
    for name, mask in zip(_MODES, (released, sliding, locked), strict=True):
        cx.issue('copy', fields[name], mask)
    for tile in (engaged, released, sliding, over):
        cx.release(tile)
    negative = cx.binary('neg', budget)
    _clip(cx, impulse, sync, negative, budget)
    cx.release(negative)
    cx.release(budget)

    cx.issue('mul', inv_rotor, impulse, inv_rotor)
    cx.issue('mul', inv_load, impulse, inv_load)
    cx.issue('sub', rotor, rotor, inv_rotor)
    cx.issue('add', load, load, inv_load)
    cx.release(inv_rotor)
    cx.release(inv_load)
    heavier_load = cx.binary('greater', mass, inertia)
    common = cx.select(heavier_load, load, rotor)
    cx.issue('copy_if', rotor, common, locked)
    cx.issue('copy_if', load, common, locked)
    for tile in (heavier_load, common, locked):
        cx.release(tile)
    work = fields['dissipated_work']
    cx.issue('sub', work, rotor, load)
    cx.issue('add', work, slip, work)
    cx.issue('scale', slip, impulse, .5)
    cx.issue('mul', work, slip, work)
    cx.release(slip)
    inv_dt = emit_recip(cx, dt)
    cx.issue('mul', fields['actuator_force'], impulse, inv_dt)
    cx.release(inv_dt)


def build(m: Model, G=1) -> _conv.Kernel:
    return m.cache((__name__, G), lambda: _build(m, G))


def _build(model, group):
    cx = _conv.Context(group)
    for name in BINDING.reads + BINDING.writes[2:]:
        cx.fields[name] = cx.temp(1, model.nu, nl.int32 if name in _MODES else nl.float32)
    emit(cx, model)
    outputs = tuple(cx.fields[name].slot for name in BINDING.writes)
    shapes, dtypes, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    count = len(BINDING.reads)
    cx.instructions['DMA'] = count + len(outputs)

    @nki.jit
    def kernel(rotor_velocity, qvel, previous, ctrl, timestep, rotor_inertia, load_inertia, torque_limit, rise, fall):
        args = (rotor_velocity, qvel, previous, ctrl, timestep, rotor_inertia, load_inertia, torque_limit, rise, fall)
        slots = [nl.ndarray(shapes[idx], dtypes[idx], buffer=nl.sbuf) for idx in range(len(shapes))]
        for idx in range(count):
            nisa.dma_copy(dst=slots[idx], src=args[idx])
        _conv.execute_ops(slots, ops)
        result = []
        for idx in outputs:
            out = nl.ndarray(shapes[idx], dtypes[idx], buffer=nl.shared_hbm)
            nisa.dma_copy(dst=out, src=slots[idx])
            result.append(out)
        return tuple(result)

    return _conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, group, cx.instructions, cx.peak,
                        kernel, shapes[:count])


def run(*args, **kwargs):
    model, data = bind(*args, **kwargs)
    if model.nu:
        data = build(model).simulate(data)
    return ClutchSyncResult(*(getattr(data, name) for name in BINDING.writes))
