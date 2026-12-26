"""Pre-integration actuator power and signed work on environment-partitioned tiles."""

from dataclasses import dataclass
from typing import NamedTuple

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.runtime import conv as _conv
from neuron_sim.types import Binding, make_data_class


class Ledger(NamedTuple):
    net: np.ndarray
    positive: np.ndarray
    negative: np.ndarray


class ActuatorWorkView(NamedTuple):
    actuator_velocity: np.ndarray
    actuator_power: Ledger
    group_power: Ledger
    episode_work: Ledger
    final_valid: np.ndarray
    final_work: Ledger
    next_work: Ledger


BINDING = Binding('actuator_work_view', ('actuator_moment', 'qvel', 'actuator_force', 'dt', 'old_work', 'reset'),
                  ActuatorWorkView._fields)
_Frame = make_data_class(BINDING.reads + BINDING.writes)


@dataclass(kw_only=True)
class WorkKernel(_conv.Kernel):
    nout: int
    nv: int
    ngroup: int

    def bind(self, actuator_moment, qvel, actuator_force, dt, old_work=None, *, reset=None):
        moment = np.asarray(actuator_moment)
        if moment.shape[1:] != (self.nout, self.nv):
            raise ValueError('moment does not match the compiled transmission')
        return _bind(moment, qvel, actuator_force, self.ngroup, dt, old_work, reset=reset)

    def unpack(self, data):
        def ledger(values, size):
            return Ledger(*(values[:, part, :size] for part in range(3)))

        return ActuatorWorkView(data.actuator_velocity[:, :self.nout], ledger(data.actuator_power, self.nout),
                                ledger(data.group_power, self.ngroup), ledger(data.episode_work, self.ngroup),
                                data.final_valid, ledger(data.final_work, self.ngroup),
                                ledger(data.next_work, self.ngroup))

    def run(self, actuator_moment, qvel, actuator_force, dt, old_work=None, *, reset=None):
        frame = self.bind(actuator_moment, qvel, actuator_force, dt, old_work, reset=reset)
        return self.unpack(self.simulate(frame))


def emit(cx, group_ids, ngroup):
    fields = cx.fields
    moment, qvel, force, dt, old, reset = (fields[name] for name in BINDING.reads)
    products = cx.binary('mul_rows', moment, qvel)
    count = moment.shape[0]
    velocity = cx.temp(count, 1)
    cx.issue('sum_cols', velocity, products)
    cx.release(products)

    channels = cx.temp(3 * count, 1)
    net, positive, negative = (channels.rows(part * count, count) for part in range(3))
    cx.issue('mul', net, velocity, force)
    zero = cx.binary('fill', net, 0.)
    mask = cx.binary('lt', net, 0.)
    cx.issue('copy', positive, net)
    cx.issue('copy_if', positive, zero, mask)
    cx.issue('greater', mask, net, zero)
    cx.issue('copy', negative, net)
    cx.issue('copy_if', negative, zero, mask)
    cx.release(zero)
    cx.release(mask)

    grouped = cx.binary('fill', old, 0.)
    for part in range(3):
        _conv.scatter_add_static(cx, grouped.rows(part * ngroup, ngroup), group_ids,
                                 channels.rows(part * count, count))
    episode = cx.binary('mul_rows', grouped, dt)
    cx.issue('add', episode, old, episode)
    ended = cx.binary('copy', reset)
    predicate = cx.binary('fill', old, 1.)
    cx.issue('mul_rows', predicate, predicate, ended)
    cx.release(ended)
    final = cx.binary('fill', old, 0.)
    following = cx.binary('copy', episode)
    cx.issue('copy_if', following, final, predicate)
    cx.issue('copy_if', final, episode, predicate)
    cx.release(predicate)
    fields.update(actuator_velocity=velocity, actuator_power=channels, group_power=grouped,
                  episode_work=episode, final_valid=reset, final_work=final, next_work=following)


def build(m=None, G=1, *, nv=None, group_ids=None, ngroup=None):
    """Specialize only the DOF count and static output-to-group mapping."""
    ids = np.asarray(m.actuator_group if group_ids is None and m is not None else group_ids)
    if ids.ndim != 1 or (ids.size and ids.dtype.kind not in 'iu') or (ids < 0).any():
        raise ValueError('expected nonnegative integer group IDs')
    groups = tuple(map(int, ids))
    if ngroup is None:
        ngroup = max(groups, default=-1) + 1
    if (isinstance(ngroup, bool) or not isinstance(ngroup, (int, np.integer))
            or ngroup <= max(groups, default=-1)):
        raise ValueError('invalid group count')
    if m is not None:
        if len(groups) != m.nout:
            raise ValueError('expected one group per actuator output')
        return m.cache((__name__, G, groups, ngroup), lambda: build(G=G, nv=m.nv, group_ids=groups, ngroup=ngroup))
    if isinstance(nv, bool) or not isinstance(nv, (int, np.integer)) or nv < 0:
        raise ValueError('invalid DOF count')
    count, width, size = max(len(groups), 1), max(int(nv), 1), max(int(ngroup), 1)
    cx = _conv.Context(G)
    tails = ((count, width), (1, width), (count, 1), (1, 1), (3 * size, 1), (1, 1))
    for name, tail in zip(BINDING.reads, tails, strict=True):
        cx.fields[name] = cx.temp(*tail, dtype=nl.int32 if name == 'reset' else nl.float32)
    emit(cx, groups, size)
    shapes, dtypes, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    outputs = tuple(cx.fields[name].slot for name in BINDING.writes)
    cx.instructions['DMA'] += len(tails) + len(outputs)

    @nki.jit
    def kernel(actuator_moment, qvel, actuator_force, dt, old_work, reset):
        slots = [nl.ndarray(shape, dtypes[index], buffer=nl.sbuf) for index, shape in enumerate(shapes)]
        for index, source in enumerate((actuator_moment, qvel, actuator_force, dt, old_work, reset)):
            nisa.dma_copy(dst=slots[index], src=source)
        _conv.execute_ops(slots, ops)
        results = []
        for index in outputs:
            result = nl.ndarray(shapes[index], dtypes[index], buffer=nl.shared_hbm)
            nisa.dma_copy(dst=result, src=slots[index])
            results.append(result)
        return tuple(results)

    return WorkKernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions, cx.slot_bytes,
                      kernel, shapes[:len(tails)], (np.float32,) * 5 + (np.int32,),
                      nout=len(groups), nv=int(nv), ngroup=int(ngroup))


def _bind(moment, qvel, actuator_force, ngroup, dt, old_work, *, reset):
    """Pack a frame for a previously built kernel. Empty axes use a single zero lane."""
    speed, force = map(np.asarray, (qvel, actuator_force))
    nenv, count, nv = moment.shape
    if (speed.shape != (nenv, nv) or force.shape != (nenv, count)
            or any(value.dtype != np.float32 for value in (moment, speed, force))):
        raise ValueError('expected matching float32 frame arrays')
    elapsed = np.asarray(dt)
    if elapsed.shape not in ((), (nenv,)) or elapsed.dtype.kind not in 'fiu' or (elapsed < 0).any():
        raise ValueError('invalid timestep')
    elapsed = elapsed.astype(np.float32, copy=False)
    if not np.isfinite(elapsed).all():
        raise ValueError('expected finite timestep')
    elapsed = np.broadcast_to(elapsed, (nenv,))
    ended = np.zeros(nenv, bool) if reset is None else np.asarray(reset)
    if ended.shape != (nenv,) or ended.dtype != np.bool_:
        raise ValueError('expected a boolean reset vector')
    if old_work is None:
        history = np.zeros((nenv, 3, max(1, ngroup)), np.float32)
    else:
        if getattr(old_work, '_fields', None) != Ledger._fields or any(
                value.shape != (nenv, ngroup) or value.dtype != np.float32 for value in old_work):
            raise ValueError('expected a matching float32 ledger')
        history = np.stack(old_work, axis=1) if ngroup else np.zeros((nenv, 3, 1), np.float32)
    if not count or not nv:
        moment = np.zeros((nenv, max(1, count), max(1, nv)), np.float32)
        if not count:
            force = np.zeros((nenv, 1), np.float32)
        if not nv:
            speed = np.zeros((nenv, 1), np.float32)
    return _Frame(nenv, np.float32, moment, speed, force, elapsed, history, ended,
                  np.empty_like(force), np.empty((nenv, 3, force.shape[1]), np.float32),
                  np.empty_like(history), np.empty_like(history), np.empty_like(ended),
                  np.empty_like(history), np.empty_like(history))
