"""Fixed-slot contact motion and pair work, with private history ports."""

from types import SimpleNamespace
from typing import NamedTuple

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.runtime.layout_contact import make_contact_layout
from neuron_sim.contact.slots import contact_sensor_gather as gather
from neuron_sim.runtime import conv as _conv
from neuron_sim.primitives.vector_math import kernel as _math
from neuron_sim.types import Binding

BINDING = Binding('contact_slip_view',
                  ('contact_cand', 'contact_geom', 'contact_pos', 'contact_frame', 'cvel', 'subtree_com',
                   'local_force', 'dt', 'generation', 'reset', 'old_generation', 'old_key', 'old_count', 'old_work'),
                  ('active', 'velocity', 'approach', 'slip', 'spin', 'power', 'present', 'key', 'count',
                   'pair_power', 'work'))
_INT = {'contact_cand', 'contact_geom', 'generation', 'reset', 'old_generation', 'old_key', 'old_count',
        'active', 'present', 'key', 'count'}


class PairWork(NamedTuple):
    generation: np.ndarray
    key: np.ndarray
    count: np.ndarray
    power: np.ndarray
    work: np.ndarray


class ContactSlipView(NamedTuple):
    active: np.ndarray
    velocity: np.ndarray
    approach: np.ndarray
    slip: np.ndarray
    spin: np.ndarray
    power: np.ndarray
    pairs: PairWork


def _equal(cx, left, row):
    result = cx.temp(*left.shape)
    cx.ops.append(('equal_row', result.ref(), left.ref(), row.ref()))
    cx.instructions['Vector'] += 1
    return result


def _lower(tiles, ops):
    for op, dest, left, right in ops:
        if op == 'equal_row':
            source = _conv._view(tiles, left)
            other = _conv._view(tiles, right).broadcast(2, source.shape[2])
            nisa.tensor_tensor(dst=_conv._view(tiles, dest), data1=source, data2=other,
                               op=nl.equal, engine=nisa.vector_engine)
        else:
            _conv.execute_ops(tiles, ((op, dest, left, right),))


def _pairs(cx, fields, active, power):
    size = active.shape[0]
    geom = fields['contact_geom']
    swap = cx.binary('greater', geom.cols(0), geom.cols(1))
    keys = cx.temp(3 * size, 2, nl.int32)
    current = keys.rows(0, size)
    cx.issue('copy', current, geom)
    for col in range(2):
        cx.issue('copy_if', current.cols(col), geom.cols(1 - col), swap)
    cx.release(swap)
    cx.issue('copy', keys.rows(size, 2 * size), fields['old_key'])
    same = _equal(cx, fields['generation'], fields['old_generation'])
    keep = cx.temp(1, 1)
    cx.issue('min_cols', keep, same)
    clean = cx.binary('lt', fields['reset'], 1)
    cx.issue('mul', keep, keep, clean)
    live = cx.binary('ge', fields['old_count'], 1)
    cx.issue('mul_rows', live, live, keep)
    for tile in (same, keep, clean):
        cx.release(tile)

    present, count, total, carried = (cx.temp(3 * size, 1) for _ in range(4))
    for tile in (count, total, carried):
        cx.issue('fill', tile, tile, 0.)
    for index in range(3 * size):
        previous = index >= size
        offset = index - size if previous else index
        valid = (live if previous else active).rows(offset, 1)
        first = cx.binary('lt', count.rows(index, 1), 1.)
        cx.issue('mul', present.rows(index, 1), first, valid)
        cx.release(first)
        row = keys.rows(index, 1)
        match = _equal(cx, keys.cols(0), row.cols(0))
        high = _equal(cx, keys.cols(1), row.cols(1))
        cx.issue('mul', match, match, high)
        cx.release(high)
        cx.issue('mul_rows', match, match, valid)
        if not previous:
            cx.issue('add', count, count, match)
        source = fields['old_work'] if previous else power
        term = cx.binary('mul_rows', match, source.rows(offset, 1))
        target = carried if previous else total
        cx.issue('add', target, target, term)
        cx.release(match)
        cx.release(term)
    work = cx.binary('mul_rows', total, fields['dt'])
    cx.issue('add', work, work, carried)
    cx.release(live)
    cx.release(carried)
    return present, keys, count, total, work


def emit(cx, model, fields, geom_bodyid=None):
    """Borrow packed input tiles; return slot outputs and up to 2S pair rows.

    ``geom_bodyid`` is the body of each geom id that ``contact_geom`` holds (default ``model.geom_bodyid``).
    """
    active = cx.binary('ge', fields['contact_cand'], 0)
    bodies = tuple(map(int, model.geom_bodyid if geom_bodyid is None else geom_bodyid))
    roots = tuple(int(model.body_rootid[body]) for body in bodies)
    motion = _conv.gather_static(cx, fields['cvel'], bodies)
    origin = _conv.gather_static(cx, fields['subtree_com'], roots)
    velocity = cx.temp(active.shape[0], 6)
    twists = []
    for side in range(2):
        twist, center = gather.emit(cx, active, fields['contact_geom'].cols(side), motion, origin)
        twists.append(twist)
        arm = cx.binary('sub', fields['contact_pos'], center)
        rotation = _math.emit_cross(cx, twist.cols(0, 3), arm)
        cx.issue('add', velocity.cols(3 * side, 3), twist.cols(3, 3), rotation)
        for tile in (arm, center, rotation):
            cx.release(tile)
    cx.release(motion)
    cx.release(origin)
    frame = fields['contact_frame']
    relative = cx.binary('sub', velocity.cols(3, 3), velocity.cols(0, 3))
    local = _math.emit_mat_vec(cx, frame, relative)
    approach = cx.binary('neg', local.cols(0))
    difference = cx.binary('sub', twists[1].cols(0, 3), twists[0].cols(0, 3))
    spin = _math.emit_dot3(cx, difference, frame.cols(0, 3))
    tangent = cx.binary('mul', local.cols(1, 2), fields['local_force'].cols(1, 2))
    power = cx.binary('add', tangent.cols(0), tangent.cols(1))
    cx.issue('fill', local.cols(0), local.cols(0), 0.)
    slip = _math.emit_mat_t_vec(cx, frame, local)
    for tile in (*twists, difference, relative, tangent, local):
        cx.release(tile)
    outputs = [active]
    for tile in (velocity, approach, slip, spin, power):
        masked = cx.temp(*tile.shape)
        cx.issue('fill', masked, masked, 0.)
        for col in range(tile.shape[1]):
            cx.issue('copy_if', masked.cols(col), tile.cols(col), active)
        outputs.append(masked)
        cx.release(tile)
    return *outputs, *_pairs(cx, fields, active, outputs[-1])


def build(m, G=1, geom_bodyid=None):
    """Build the kernel for ``m``.

    ``geom_bodyid`` is the body of each geom id that ``contact_geom`` holds; it defaults to ``m.geom_bodyid``.
    """
    if geom_bodyid is None:
        return m.cache((__name__, G), lambda: _build(m, G))
    bodies = tuple(map(int, np.asarray(geom_bodyid).reshape(-1)))
    if any(body < 0 or body >= m.nbody for body in bodies):
        raise ValueError('expected a body per geometry ID')
    return m.cache((__name__, G, bodies), lambda: _build(m, G, bodies))


def _build(model, group, geom_bodyid=None):
    size = max(1, make_contact_layout(model).ncon_max)
    cx = _conv.Context(group)
    dims = ((size, 1), (size, 2), (size, 3), (size, 9), (model.nbody, 6), (model.nbody, 3),
            (size, 6), (1, 1), (1, 4), (1, 1), (1, 4), (2 * size, 2), (2 * size, 1), (2 * size, 1))
    for name, shape in zip(BINDING.reads, dims, strict=True):
        cx.fields[name] = cx.temp(*shape, nl.int32 if name in _INT else nl.float32)
    outputs = []
    for name, tile in zip(BINDING.writes, emit(cx, model, cx.fields, geom_bodyid), strict=True):
        if name in _INT and cx.dtypes[tile.slot] != nl.int32:
            integer = cx.temp(*tile.shape, nl.int32)
            cx.issue('copy', integer, tile)
            tile = integer
        outputs.append(tile.slot)
    if cx.slot_bytes > _conv.CAPACITY:
        raise _conv.CapacityError(f'{cx.slot_bytes} bytes/partition exceeds {_conv.CAPACITY}')
    shapes, types, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    cx.instructions['DMA'] += len(dims) + len(outputs)

    @nki.jit
    def kernel(contact_cand, contact_geom, contact_pos, contact_frame, cvel, subtree_com, local_force,
               dt, generation, reset, old_generation, old_key, old_count, old_work):
        inputs = (contact_cand, contact_geom, contact_pos, contact_frame, cvel, subtree_com, local_force,
                  dt, generation, reset, old_generation, old_key, old_count, old_work)
        tiles = [nl.ndarray(shapes[index], types[index], buffer=nl.sbuf) for index in range(len(shapes))]
        for index in range(len(inputs)):
            nisa.dma_copy(dst=tiles[index], src=inputs[index])
        gather.execute_ops(tiles, ops, _lower)
        result = []
        for index in outputs:
            out = nl.ndarray(shapes[index], types[index], buffer=nl.shared_hbm)
            nisa.dma_copy(dst=out, src=tiles[index])
            result.append(out)
        return tuple(result)

    dtypes = tuple(np.int32 if name in _INT else np.float32 for name in BINDING.reads)
    return _conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, group, cx.instructions,
                        cx.slot_bytes, kernel, shapes[:len(dims)], dtypes)


def _digits(values):
    return ((values.astype(np.uint64)[:, None] >> np.arange(0, 64, 16, dtype=np.uint64)) & 65535).astype(np.int32)


def pack(data, local_force, dt, generation, *, previous=None, reset=None):
    """Serialize valid contact slip view inputs, including closed history rows, without matching pairs."""
    nenv, size = data.contact_cand.shape
    if data.dtype != np.float32 or local_force.dtype != np.float32:
        raise TypeError('expected float32 data and force')
    if local_force.shape != (nenv, size, 6) or np.ndim(dt) or not 0 < np.float32(dt) < np.inf:
        raise ValueError('invalid force shape or timestep')
    generation = np.asarray(generation)
    if generation.shape != (nenv,) or generation.dtype.kind not in 'iu' or (generation < 0).any():
        raise ValueError('expected nonnegative integer generations')
    reset = np.zeros(nenv, bool) if reset is None else np.asarray(reset)
    if reset.shape != (nenv,) or reset.dtype != np.bool_:
        raise ValueError('expected boolean reset mask')
    shape = (nenv, 2 * size)
    old_key = np.zeros((*shape, 2), np.int32)
    old_count = np.zeros(shape, np.int32)
    old_work = np.zeros(shape, np.float32)
    old_generation = generation
    if previous is not None:
        old_generation = previous.generation
        if (old_generation.shape != generation.shape or previous.work.dtype != np.float32
                or (generation < old_generation).any()):
            raise ValueError('incompatible history or stale generation')
        env = previous.key[:, 0]
        rows = np.arange(len(env)) - np.searchsorted(env, env)
        old_key[env, rows] = previous.key[:, 1:]
        old_count[env, rows] = previous.count
        old_work[env, rows] = previous.work
    return SimpleNamespace(nenv=nenv, size=size, epochs=generation.copy(),
                           **{name: getattr(data, name) for name in BINDING.reads[:6]}, local_force=local_force,
                           dt=np.full(nenv, dt, np.float32), generation=_digits(generation), reset=reset,
                           old_generation=_digits(old_generation), old_key=old_key,
                           old_count=old_count, old_work=old_work)


def unpack(fields, batches):
    """Remove environment padding and serialize device-selected rows in the reference key order."""
    nenv, size = fields.nenv, fields.size
    widths = (1, 6, 1, 3, 1, 1, 1, 2, 1, 1, 1)
    arrays = []
    batches = list(batches)
    for index, (name, width) in enumerate(zip(BINDING.writes, widths, strict=True)):
        rows = size if index < 6 else 3 * size
        shape = (rows, width) if width > 1 else (rows,)
        if batches:
            arrays.append(np.concatenate([batch[index].reshape(-1, *shape) for batch in batches])[:nenv])
        else:
            arrays.append(np.empty((nenv, *shape), np.int32 if name in _INT else np.float32))
    active, velocity, approach, slip, spin, power, present, keys, count, total, work = arrays
    env, row = np.nonzero(present)
    key = np.concatenate((env[:, None], keys[env, row]), axis=1)
    order = np.arange(len(env))
    for col in (2, 1, 0):
        order = order[np.argsort(key[order, col], stable=True)]
    selected = env[order], row[order]
    pairs = PairWork(fields.epochs, key[order], count[selected].astype(env.dtype), total[selected], work[selected])
    return ContactSlipView(active.astype(bool), velocity.reshape(nenv, size, 2, 3), approach, slip, spin, power, pairs)


def contact_slip_view(model, data, local_force, dt, generation, *, previous=None, reset=None, geom_bodyid=None):
    fields = pack(data, local_force, dt, generation, previous=previous, reset=reset)
    if not fields.size or not fields.nenv:
        return unpack(fields, [])
    kernel = build(model, geom_bodyid=geom_bodyid)
    return unpack(fields, (kernel.simulate_batch(*args) for args in kernel.batches(fields)))
