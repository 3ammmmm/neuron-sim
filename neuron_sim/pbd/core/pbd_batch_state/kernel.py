"""Migrate shared XPBD bindings and advance the resulting resident batch."""

from types import SimpleNamespace
from typing import NamedTuple

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.runtime import conv
from neuron_sim.pbd.scheduling.pbd_variable_history import kernel as frame
from neuron_sim.types import Binding


class BatchState(NamedTuple):
    binding: object
    position: np.ndarray
    velocity: np.ndarray
    multiplier: np.ndarray
    history_valid: np.ndarray
    timestep: np.ndarray


class BatchStep(NamedTuple):
    state: BatchState
    predicted_position: np.ndarray
    claimed_slot: np.ndarray
    initial_multiplier: np.ndarray
    migrated: BatchState


BINDING = Binding('pbd_batch_state', (
    'old_node_id', 'old_position', 'old_velocity', 'old_constraint_id', 'old_rest_length', 'old_compliance',
    'old_multiplier', 'old_valid', 'old_timestep', 'node_id', 'anchor', 'speed', 'inv_mass', 'constraint_id',
    'rest_length', 'compliance', 'reset', 'commit', 'timestep', 'acceleration', 'constraint_valid'), (
    'position', 'velocity', 'retained', 'retained_valid', 'retained_step', 'predicted_position',
    'claimed_slot', 'initial_multiplier', 'projected_position', 'recovered_velocity', 'multiplier',
    'history_valid', 'next_step', 'invalid_timestep'))


def _same_id(cx, current, previous):
    equal = cx.temp(1, 1)
    cx.issue('fill', equal, equal, 1.)
    for word in range(2):
        bits = frame._compare(cx, 'xor_id', current.cols(word), previous.cols(word))
        for op in ('ge', 'le'):
            test = cx.binary(op, bits, 0)
            cx.issue('mul', equal, equal, test)
            cx.release(test)
        cx.release(bits)
    return equal


def _migrate(cx, previous, pairs):
    """Keep raw node equality independent of motion: anchors still identify edge endpoints."""
    fields = cx.fields
    keep = cx.binary('lt', fields['reset'], 1)
    mass = fields['inv_mass']
    fixed = cx.binary('le', mass, 0.)
    moving = cx.binary('lt', fixed, 1.)
    cx.release(fixed)
    cx.issue('copy', fields['position'], fields['anchor'])
    cx.issue('fill', fields['velocity'], fields['velocity'], 0.)
    for axis in range(3):
        cx.issue('copy_if', fields['velocity'].cols(axis), fields['speed'].cols(axis), moving)
    matches = {}
    for node in range(mass.shape[0]):
        inherit = cx.binary('mul', moving.rows(node, 1), keep)
        for old in range(fields['old_node_id'].shape[0]):
            same = _same_id(cx, fields['node_id'].rows(node, 1), fields['old_node_id'].rows(old, 1))
            matches[node, old] = same
            take = cx.binary('mul', inherit, same)
            for name in ('position', 'velocity'):
                for axis in range(3):
                    cx.issue('copy_if', fields[name].rows(node, 1).cols(axis),
                             fields['old_' + name].rows(old, 1).cols(axis), take)
            cx.release(take)
        cx.release(inherit)
    for name in ('retained', 'retained_valid', 'retained_step'):
        cx.issue('fill', fields[name], fields[name], 0)
    cx.issue('copy_if', fields['retained_step'], fields['old_timestep'], keep)
    for edge, (left, right) in enumerate(pairs):
        mobile = cx.binary('add', moving.rows(left, 1), moving.rows(right, 1))
        eligible = cx.binary('ge', mobile, 1.)
        cx.release(mobile)
        cx.issue('mul', eligible, eligible, keep)
        for old, (first, second) in enumerate(previous):
            match = _same_id(cx, fields['constraint_id'].rows(edge, 1), fields['old_constraint_id'].rows(old, 1))
            direct = cx.binary('mul', matches[left, first], matches[right, second])
            reverse = cx.binary('mul', matches[left, second], matches[right, first])
            cx.issue('add', direct, direct, reverse)
            cx.release(reverse)
            cx.issue('mul', match, match, direct)
            cx.release(direct)
            for name in ('rest_length', 'compliance'):
                same = frame._compare(cx, 'equal', fields[name].rows(edge, 1), fields['old_' + name].rows(old, 1))
                cx.issue('mul', match, match, same)
                cx.release(same)
            valid = fields['old_valid'].rows(old, 1)
            cx.issue('mul', match, match, eligible)
            cx.issue('mul', match, match, valid)
            cx.issue('copy_if', fields['retained_valid'].rows(edge, 1), valid, match)
            cx.issue('copy_if', fields['retained'].rows(edge, 1), fields['old_multiplier'].rows(old, 1), match)
            cx.release(match)
        cx.release(eligible)
    for tile in (*matches.values(), moving, keep):
        cx.release(tile)


def emit(cx, model, constants):
    """After migration each retained edge is already in its current slot, even for parallel edges."""
    previous, pairs, iterations = model
    _migrate(cx, previous, pairs)
    fields = cx.fields
    valid = cx.temp(fields['position'].shape[0], 1, nl.int32)
    cx.issue('fill', valid, valid, 1)
    slots = cx.temp(max(1, len(pairs)), 1, nl.int32)
    for index in range(slots.shape[0]):
        row = slots.rows(index, 1)
        cx.issue('fill', row, row, index)
    old_step = cx.binary('fill', fields['retained_step'], 1.)
    for edge in range(len(pairs)):
        cx.issue('copy_if', old_step, fields['retained_step'], fields['retained_valid'].rows(edge, 1))
    cx.fields = dict(fields, valid=valid, constraint_id=slots, old_constraint_id=slots,
                     old_valid=fields['retained_valid'], old_multiplier=fields['retained'], old_timestep=old_step,
                     old_rest_length=fields['rest_length'], old_compliance=fields['compliance'])
    frame.emit(cx, (pairs, pairs, iterations), constants)
    cx.fields = fields
    for tile in (slots, valid, old_step):
        cx.release(tile)
    hold = cx.binary('lt', fields['commit'], 1)
    for dest, source in (('projected_position', 'position'), ('recovered_velocity', 'velocity'),
                         ('multiplier', 'retained'), ('history_valid', 'retained_valid')):
        for row in range(fields[dest].shape[0]):
            for axis in range(fields[dest].shape[1]):
                cx.issue('copy_if', fields[dest].rows(row, 1).cols(axis), fields[source].rows(row, 1).cols(axis), hold)
    cx.issue('copy', fields['next_step'], fields['timestep'])
    cx.issue('copy_if', fields['next_step'], fields['retained_step'], hold)
    cx.release(hold)


def _layout(binding):
    return len(binding.node_id), tuple(tuple(map(int, pair)) for pair in binding.endpoints)


def build(previous, binding, iterations, G=1):
    """Specialize only on node counts, endpoint slot tables and sweep count."""
    if not isinstance(iterations, (int, np.integer)) or isinstance(iterations, bool) or iterations < 0:
        raise ValueError('expected nonnegative iterations')
    old_nodes, old_pairs = _layout(previous)
    nodes, pairs = _layout(binding)
    if not min(nodes, old_nodes):
        raise ValueError('expected nonempty particle tables')
    cx = conv.Context(G)
    vectors = {'position', 'velocity', 'anchor', 'speed', 'acceleration', 'predicted_position',
               'projected_position', 'recovered_velocity'}
    integers = {'node_id', 'constraint_id', 'valid', 'constraint_valid', 'reset', 'commit', 'retained_valid',
                'history_valid', 'claimed_slot', 'invalid_timestep'}
    for name in (*BINDING.reads, *BINDING.writes):
        base = name.removeprefix('old_')
        old = name.startswith('old_')
        if base in ('timestep', 'reset', 'commit', 'retained_step', 'next_step', 'invalid_timestep'):
            rows = 1
        elif base in vectors or base in ('node_id', 'inv_mass'):
            rows = old_nodes if old else nodes
        else:
            rows = max(1, len(old_pairs if old else pairs))
        width = 3 if base in vectors else 2 if base.endswith('_id') else 1
        cx.fields[name] = cx.temp(rows, width, nl.int32 if base in integers else nl.float32)
    emit(cx, (old_pairs, pairs, iterations), ())
    shapes, dtypes, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    outputs = tuple(cx.fields[name].slot for name in BINDING.writes)
    inputs = len(BINDING.reads)
    cx.instructions['DMA'] += inputs + len(outputs)

    @nki.jit
    def batch_kernel(old_node_id, old_position, old_velocity, old_constraint_id, old_rest_length, old_compliance,
                     old_multiplier, old_valid, old_timestep, node_id, anchor, speed, inv_mass, constraint_id,
                     rest_length, compliance, reset, commit, timestep, acceleration, constraint_valid):
        slots = [nl.ndarray(shapes[index], dtype=dtypes[index], buffer=nl.sbuf) for index in range(len(shapes))]
        for index, field in enumerate((old_node_id, old_position, old_velocity, old_constraint_id, old_rest_length,
                                       old_compliance, old_multiplier, old_valid, old_timestep, node_id, anchor, speed,
                                       inv_mass, constraint_id, rest_length, compliance, reset, commit, timestep,
                                       acceleration, constraint_valid)):
            nisa.dma_copy(dst=slots[index], src=field)
        frame._execute(slots, ops)
        result = [nl.ndarray(shapes[index], dtype=dtypes[index], buffer=nl.shared_hbm) for index in outputs]
        for index, slot in enumerate(outputs):
            nisa.dma_copy(dst=result[index], src=slots[slot])
        return tuple(result)

    types = tuple(np.int32 if name.removeprefix('old_') in integers else np.float32 for name in BINDING.reads)
    kernel = conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions, cx.slot_bytes,
                         batch_kernel, shapes[:inputs], types)
    kernel.layout = (_layout(previous), _layout(binding), iterations)
    return kernel


def advance(state, timestep, acceleration, iterations, *, binding=None, reset=None, commit=None,
            constraint_valid=None, kernel=None, launch=None):
    """Rebind, reset selected environments, then optionally commit their trial steps.

    Diagnostics describe the trial even for uncommitted rows. Pass result.state
    directly to the next call; result.migrated is the pre-prediction snapshot.
    """
    previous = state.binding
    if binding is None:
        binding = previous
    count = len(state.position)
    edges = len(binding.constraint_id)
    if np.ndim(timestep) or not count:
        raise ValueError('expected scalar step and nonempty batch')
    if any(value.dtype != np.float32 for value in (previous.position, binding.position, state.position,
                                                   state.velocity, state.multiplier, state.timestep, acceleration)):
        raise TypeError('expected float32 state and binding')
    if (state.position.shape != (count, len(previous.node_id), 3) or state.velocity.shape != state.position.shape
            or state.multiplier.shape != (count, len(previous.constraint_id)) or state.timestep.shape != (count,)
            or acceleration.shape != (count, len(binding.node_id), 3)):
        raise ValueError('incompatible state or acceleration')
    if kernel is None:
        kernel = build(previous, binding, iterations)
    elif kernel.layout != (_layout(previous), _layout(binding), iterations):
        raise ValueError('incompatible kernel specialization')

    def mask(value, shape, default):
        if value is None:
            return np.full(shape, default, bool)
        if value.dtype != np.bool_ or value.shape != shape:
            raise ValueError(f'expected boolean mask {shape}')
        return value

    def shared(value):
        return np.broadcast_to(value, (count, *value.shape))

    def words(ids):
        return shared(ids.astype(np.int64).view(np.int32).reshape(-1, 2))

    data = SimpleNamespace(nenv=count, old_node_id=words(previous.node_id), old_position=state.position,
                           old_velocity=state.velocity, old_constraint_id=words(previous.constraint_id),
                           old_rest_length=shared(previous.rest_length), old_compliance=shared(previous.compliance),
                           old_multiplier=state.multiplier,
                           old_valid=mask(state.history_valid, state.multiplier.shape, False),
                           old_timestep=state.timestep, node_id=words(binding.node_id), anchor=shared(binding.position),
                           speed=shared(binding.velocity), inv_mass=shared(binding.inv_mass),
                           constraint_id=words(binding.constraint_id), rest_length=shared(binding.rest_length),
                           compliance=shared(binding.compliance), reset=mask(reset, (count,), False),
                           commit=mask(commit, (count,), True), timestep=np.full(count, timestep, np.float32),
                           acceleration=acceleration, constraint_valid=mask(constraint_valid, (count, edges), True))
    for name, value in vars(data).items():
        if isinstance(value, np.ndarray) and value.size == 0:
            setattr(data, name, np.zeros((count, 1, *value.shape[2:]), value.dtype))
    batches = [kernel.simulate_batch(*args) if launch is None else launch(kernel, *args)
               for args in kernel.batches(data)]
    outputs = {name: np.concatenate(parts).reshape(-1, *parts[0].shape[2:])[:count]
               for name, parts in zip(kernel.writes, zip(*batches, strict=True), strict=True)}
    if outputs['invalid_timestep'].any():
        raise ValueError('invalid current or history timestep')

    def edge(name):
        return outputs[name][:, :edges, 0]

    migrated = BatchState(binding, outputs['position'], outputs['velocity'], edge('retained'),
                          edge('retained_valid').astype(bool), outputs['retained_step'][:, 0, 0])
    updated = BatchState(binding, outputs['projected_position'], outputs['recovered_velocity'], edge('multiplier'),
                         edge('history_valid').astype(bool), outputs['next_step'][:, 0, 0])
    return BatchStep(updated, outputs['predicted_position'], edge('claimed_slot').astype(np.int64),
                     edge('initial_multiplier'), migrated)


pbd_batch_state = advance
