"""Atomic per-lane chain edits followed by one slot-ordered XPBD sweep."""

from types import SimpleNamespace
from typing import NamedTuple

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.runtime import conv
from neuron_sim.pbd.core.pbd_distance.kernel import _normalize
from neuron_sim.primitives.prim_recip import emit_recip
from neuron_sim.types import Binding

_CHAIN = ('position', 'velocity', 'acceleration', 'inv_mass', 'valid', 'endpoints', 'edge_id',
          'rest_length', 'compliance', 'constraint_valid')
_REQUEST = ('parent_slot', 'ratio', 'mass_share', 'child_id', 'enabled')
_OLD = ('old_id', 'old_endpoints', 'old_multiplier')
_REFINED = tuple('refined_' + name for name in _CHAIN)
_MASKS = {'valid', 'constraint_valid', 'enabled', 'has_history', 'committed'}
_INDICES = {'endpoints', 'edge_id', 'parent_slot', 'child_id', 'old_id', 'old_endpoints', 'node_slot', 'right_slot',
            'history_id', 'history_endpoints'}
BINDING = Binding('pbd_edge_refine', ('timestep',) + _CHAIN + _REQUEST + _OLD + ('has_history',),
                  ('committed', 'node_slot', 'right_slot') + _REFINED +
                  ('migrated', 'predicted_position', 'state_position', 'state_velocity',
                   'history_id', 'history_endpoints', 'history_multiplier'))


class Model(NamedTuple):
    particles: int
    edges: int
    requests: int


class EdgeHistory(NamedTuple):
    edge_id: np.ndarray
    endpoints: np.ndarray
    multiplier: np.ndarray


class RefineStep(NamedTuple):
    committed: np.ndarray
    node_slot: np.ndarray
    right_slot: np.ndarray
    refined: tuple
    migrated: np.ndarray
    predicted_position: np.ndarray
    state: tuple
    history: EdgeHistory


def _execute(slots, ops):
    for instruction in ops:
        op, dest, left, right = instruction
        if op not in ('xor', 'equal', 'put', 'times', 'bits'):
            conv.execute_ops(slots, (instruction,))
            continue
        dst = conv._view(slots, dest)
        src = conv._view(slots, left)
        other = conv._view(slots, right)
        if op == 'bits':
            nisa.tensor_scalar(dst=dst, data=src, op0=nl.bitwise_or, operand0=0, engine=nisa.vector_engine)
        elif op == 'put':
            nisa.tensor_copy_predicated(dst=dst, src=src, predicate=other.view(nl.uint32).broadcast(3, dst.shape[3]))
        else:
            func = {'xor': nl.bitwise_xor, 'equal': nl.equal, 'times': nl.multiply}[op]
            nisa.tensor_tensor(dst=dst, data1=src, data2=other.broadcast(3, src.shape[3]), op=func,
                               engine=nisa.vector_engine)


def _row(tile, index):
    return tile.rows(index, 1)


class _Sweep:
    def __init__(self, cx, model):
        self.cx = cx
        self.model = model
        self.data = SimpleNamespace(**cx.fields)
        self.zero = cx.binary('fill', self.data.timestep, 0.)
        self.one = cx.binary('fill', self.zero, 1.)
        self.ok = cx.binary('copy', self.one)
        self.indices = [cx.binary('fill', self.zero, float(index)) for index in range(max(model))]

    def op(self, name, left, right, dst=None):
        if dst is None:
            dst = self.cx.temp(*left.shape, nl.int32 if name == 'xor' else nl.float32)
        self.cx.ops.append((name, dst.ref(), left.ref(), right.ref()))
        self.cx.instructions['Vector'] += 1
        return dst

    def put(self, dst, src, mask):
        if self.cx.dtypes[dst.slot] != self.cx.dtypes[src.slot]:
            converted = self.cx.temp(*src.shape, self.cx.dtypes[dst.slot])
            self.cx.issue('copy', converted, src)
            src = converted
        self.op('put', src, mask, dst)

    def same_id(self, left, right):
        return self.op('equal', self.op('xor', left, right), self.zero)

    def add(self, left, right):
        return self.cx.binary('add', left, right)

    def sub(self, left, right):
        return self.cx.binary('sub', left, right)

    def scale(self, value, factor):
        return self.op('times', value, factor)

    def both(self, *values):
        result = values[0]
        for value in values[1:]:
            result = self.cx.binary('mul', result, value)
        return result

    def positive(self, value):
        return self.cx.binary('greater', value, self.zero)

    def reject(self, mask):
        self.cx.issue('copy_if', self.ok, self.zero, mask)

    def matches(self, index, count):
        return [self.op('equal', index, slot) for slot in self.indices[:count]]

    def gather(self, source, matches):
        value = self.cx.temp(1, source.shape[1])
        self.cx.issue('fill', value, value, 0.)
        for index, mask in enumerate(matches):
            self.put(value, _row(source, index), mask)
        return value

    def claim(self, free, enabled):
        waiting = enabled
        chosen = self.cx.binary('fill', self.zero, -1.)
        for index, available in enumerate(free):
            take = self.both(waiting, available)
            self.put(chosen, self.indices[index], take)
            free[index] = self.sub(available, take)
            waiting = self.sub(waiting, take)
        self.reject(waiting)
        return chosen

    def migrate(self):
        data = self.data
        cx = self.cx
        cx.issue('fill', data.migrated, data.migrated, 0.)
        for edge in range(self.model.edges):
            for old in range(self.model.edges):
                same = self.same_id(_row(data.edge_id, edge), _row(data.old_id, old))
                pairs = [self.same_id(_row(data.endpoints, edge).cols(side), _row(data.old_endpoints, old).cols(side))
                         for side in range(2)]
                mask = self.both(_row(data.constraint_valid, edge), same, *pairs)
                self.put(_row(data.migrated, edge), _row(data.old_multiplier, old), mask)

    def plan(self):
        data, cx = self.data, self.cx
        particles, edges, requests = self.model
        nodes, slots = ([self.sub(self.one, _row(field, index)) for index in range(count)]
                        for field, count in ((data.valid, particles), (data.constraint_valid, edges)))
        spent = [self.zero] * particles
        identities = [(_row(data.edge_id, edge), _row(data.constraint_valid, edge)) for edge in range(edges)]
        plans = []
        for edit in range(requests):
            enabled = _row(data.enabled, edit)
            parent = _row(data.parent_slot, edit)
            match = self.matches(parent, edges)
            ratio = _row(data.ratio, edit)
            legal = [self.gather(data.constraint_valid, match), self.positive(ratio), cx.binary('lt', ratio, 1.)]
            for prior in range(edit):
                duplicate = self.op('equal', parent, _row(data.parent_slot, prior))
                self.reject(self.both(enabled, _row(data.enabled, prior), duplicate))
            pair = self.gather(data.endpoints, match)
            donors = []
            shares = _row(data.mass_share, edit)
            legal.append(self.positive(self.add(shares.cols(0), shares.cols(1))))
            for side in range(2):
                identity = _row(data.child_id, edit).cols(side)
                legal.append(cx.binary('ge', identity, 0))
                for key, active in identities:
                    self.reject(self.both(enabled, active, self.same_id(identity, key)))
                identities.append((identity, enabled))
                share = shares.cols(side)
                masks = self.matches(pair.cols(side), particles)
                weight = self.gather(data.inv_mass, masks)
                movable = self.positive(weight)
                legal.extend((cx.binary('ge', share, 0.), cx.binary('lt', share, 1.),
                              cx.select(movable, self.one, cx.binary('le', share, 0.))))
                for index, mask in enumerate(masks):
                    spent[index] = self.add(spent[index], cx.select(self.both(enabled, mask), share, 0.))
                donors.append((masks, self.both(share, emit_recip(cx, cx.select(movable, weight, 1.)))))
            self.reject(self.both(enabled, self.sub(self.one, self.both(*legal))))
            plans.append((match, pair, donors, self.claim(nodes, enabled), self.claim(slots, enabled)))
        for total in spent:
            self.reject(cx.binary('ge', total, 1.))
        cx.issue('copy', data.committed, self.ok)
        return plans, spent

    def refine(self, plans, spent):
        data, cx = self.data, self.cx
        for name in _CHAIN:
            src, dst = cx.fields[name], cx.fields['refined_' + name]
            if name in ('edge_id', 'endpoints'):
                self.op('bits', src, src, dst)
            else:
                cx.issue('copy', dst, src)
        for index, total in enumerate(spent):
            donor = self.both(self.ok, self.positive(total))
            inverse = emit_recip(cx, cx.select(donor, self.sub(self.one, total), 1.))
            self.put(_row(data.refined_inv_mass, index), self.both(_row(data.inv_mass, index), inverse), donor)
        for edit, (parents, pair, donors, node, right) in enumerate(plans):
            active = self.both(self.ok, _row(data.enabled, edit))
            ratio = _row(data.ratio, edit)
            remaining = self.sub(self.one, ratio)
            for dst, slot in ((data.node_slot, node), (data.right_slot, right)):
                cx.issue('copy', _row(dst, edit), cx.select(active, slot, -1.))
            mass = self.add(donors[0][1], donors[1][1])
            inverse = emit_recip(cx, cx.select(active, mass, 1.))
            values = []
            for field in (data.position, data.velocity, data.acceleration):
                factors = [portion for _, portion in donors] if field is data.velocity else [remaining, ratio]
                parts = [self.scale(self.gather(field, masks), factor)
                         for (masks, _), factor in zip(donors, factors, strict=True)]
                value = self.add(*parts)
                values.append(self.scale(value, inverse) if field is data.velocity else value)
            for index, mask in enumerate(self.matches(node, self.model.particles)):
                take = self.both(active, mask)
                for name, value in zip(_REFINED[:5], (*values, inverse, self.one), strict=True):
                    self.put(_row(cx.fields[name], index), value, take)
            inherited = self.gather(data.migrated, parents)
            rest, compliance = (self.gather(field, parents) for field in (data.rest_length, data.compliance))
            children = _row(data.child_id, edit)
            reference = [(self.both(rest, part), self.both(compliance, part)) for part in (ratio, remaining)]
            for edge, free in enumerate(self.matches(right, self.model.edges)):
                left_mask, right_mask = self.both(active, parents[edge]), self.both(active, free)
                endpoints = _row(data.refined_endpoints, edge)
                self.put(endpoints.cols(1), node, left_mask)
                self.put(endpoints.cols(0), node, right_mask)
                self.put(endpoints.cols(1), pair.cols(1), right_mask)
                self.put(_row(data.refined_constraint_valid, edge), self.one, right_mask)
                self.put(_row(data.migrated, edge), inherited, right_mask)
                for side, mask in enumerate((left_mask, right_mask)):
                    self.put(_row(data.refined_edge_id, edge), children.cols(side), mask)
                    self.put(_row(data.refined_rest_length, edge), reference[side][0], mask)
                    self.put(_row(data.refined_compliance, edge), reference[side][1], mask)

    def advance(self):
        data, cx = self.data, self.cx
        dt = data.timestep
        moving = []
        cx.issue('copy', data.predicted_position, data.refined_position)
        for index in range(self.model.particles):
            valid = _row(data.refined_valid, index)
            dynamic = self.both(self.ok, valid, self.positive(_row(data.refined_inv_mass, index)))
            moving.append(dynamic)
            increment = self.scale(_row(data.refined_acceleration, index), dt)
            velocity = self.add(_row(data.refined_velocity, index), increment)
            predicted = _row(data.predicted_position, index)
            self.put(predicted, self.add(predicted, self.scale(velocity, dt)), dynamic)
            self.put(predicted, cx.binary('fill', predicted, 0.), self.both(self.ok, self.sub(self.one, valid)))
        cx.issue('copy', data.state_position, data.predicted_position)
        inv_dt2 = emit_recip(cx, self.both(dt, dt))
        cx.issue('fill', data.history_id, data.history_id, -1)
        cx.issue('fill', data.history_endpoints, data.history_endpoints, -1)
        cx.issue('copy', data.history_multiplier, data.migrated)
        rollback = self.both(self.sub(self.one, self.ok), data.has_history)
        for edge in range(self.model.edges):
            live = _row(data.refined_constraint_valid, edge)
            pair = _row(data.refined_endpoints, edge)
            for target, source in ((data.history_id, data.refined_edge_id),
                                   (data.history_endpoints, data.refined_endpoints)):
                self.put(_row(target, edge), _row(source, edge), live)
            masks = [self.matches(pair.cols(side), self.model.particles) for side in range(2)]
            weights = [self.gather(data.refined_inv_mass, match) for match in masks]
            weight = self.add(*weights)
            delta = self.sub(*(self.gather(data.state_position, match) for match in masks))
            length = _normalize(cx, delta)
            solve = self.both(self.ok, live, self.positive(weight), self.positive(length))
            alpha = self.both(_row(data.refined_compliance, edge), inv_dt2)
            multiplier = _row(data.history_multiplier, edge)
            error = self.sub(_row(data.refined_rest_length, edge), length)
            inverse = emit_recip(cx, cx.select(solve, self.add(weight, alpha), 1.))
            change = self.both(self.sub(error, self.both(alpha, multiplier)), inverse)
            self.put(multiplier, self.add(multiplier, change), solve)
            correction = self.scale(delta, change)
            for side, match in enumerate(masks):
                displacement = self.scale(correction, weights[side])
                for index, mask in enumerate(match):
                    point = _row(data.state_position, index)
                    updated = self.sub(point, displacement) if side else self.add(point, displacement)
                    self.put(point, updated, self.both(solve, moving[index], mask))
            for target, old in zip(BINDING.writes[-3:], _OLD, strict=True):
                self.put(_row(cx.fields[target], edge), _row(cx.fields[old], edge), rollback)
        inverse = emit_recip(cx, dt)
        cx.issue('fill', data.state_velocity, data.state_velocity, 0.)
        for index, dynamic in enumerate(moving):
            velocity = _row(data.state_velocity, index)
            step = self.sub(_row(data.state_position, index), _row(data.refined_position, index))
            self.put(velocity, self.scale(step, inverse), dynamic)
            self.put(velocity, _row(data.velocity, index), self.sub(self.one, self.ok))


def emit(cx, model, constants):
    sweep = _Sweep(cx, model)
    sweep.migrate()
    sweep.refine(*sweep.plan())
    sweep.advance()


def build(m, G=1):
    cx = conv.Context(G)
    particles, edges, requests = m
    if min(m) < 0 or not particles or not edges:
        raise ValueError('expected positive chain capacities and nonnegative request count')
    node, vector = (particles, 1), (particles, 3)
    edge, pair = (edges, 1), (edges, 2)
    edit, both = (max(requests, 1), 1), (max(requests, 1), 2)
    chain = (vector, vector, vector, node, node, pair, edge, edge, edge, edge)
    inputs = ((1, 1), *chain, edit, edit, both, both, edit, edge, pair, edge, (1, 1))
    outputs = ((1, 1), edit, edit, *chain, edge, vector, vector, vector, edge, pair, edge)
    integers = _MASKS | _INDICES
    for name, shape in zip(BINDING.reads + BINDING.writes, inputs + outputs, strict=True):
        cx.fields[name] = cx.temp(*shape, nl.int32 if name.removeprefix('refined_') in integers else nl.float32)
    if not requests:
        for name in ('node_slot', 'right_slot'):
            cx.issue('fill', cx.fields[name], cx.fields[name], -1)
    emit(cx, m, ())
    shapes, dtypes, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    targets = tuple(cx.fields[name].slot for name in BINDING.writes)
    cx.instructions['DMA'] += len(inputs) + len(targets)

    @nki.jit
    def refine_kernel(timestep, position, velocity, acceleration, inv_mass, valid, endpoints, edge_id, rest_length,
                      compliance, constraint_valid, parent_slot, ratio, mass_share, child_id, enabled, old_id,
                      old_endpoints, old_multiplier, has_history):
        slots = [nl.ndarray(shapes[index], dtype=dtypes[index], buffer=nl.sbuf) for index in range(len(shapes))]
        for index, field in enumerate((timestep, position, velocity, acceleration, inv_mass, valid, endpoints, edge_id,
                                       rest_length, compliance, constraint_valid, parent_slot, ratio, mass_share,
                                       child_id, enabled, old_id, old_endpoints, old_multiplier, has_history)):
            nisa.dma_copy(dst=slots[index], src=field)
        _execute(slots, ops)
        result = []
        for index in targets:
            output = nl.ndarray(shapes[index], dtype=dtypes[index], buffer=nl.shared_hbm)
            nisa.dma_copy(dst=output, src=slots[index])
            result.append(output)
        return tuple(result)

    types = tuple(np.int32 if name in integers else np.float32 for name in BINDING.reads)
    return conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions, cx.slot_bytes,
                       refine_kernel, shapes[:len(inputs)], types)


def prepare(timestep, chain, requests, previous=None):
    """Pack only structural metadata and input arrays; all selection is device-side."""
    envs, particles = chain.valid.shape
    edges, edits = chain.constraint_valid.shape[1], requests.enabled.shape[1]
    dt = np.asarray(timestep, np.float32)
    if dt.ndim or not np.isfinite(dt) or dt <= 0:
        raise ValueError('expected finite positive timestep')
    history = previous if previous is not None else (
        np.full_like(chain.edge_id, -1), np.full_like(chain.endpoints, -1), np.zeros_like(chain.compliance))
    fields = dict(zip(BINDING.reads, (np.full(envs, dt, np.float32), *chain, *requests, *history,
                                      np.full(envs, previous is not None)), strict=True))
    node, edge, edit = (envs, particles), (envs, edges), (envs, edits)
    shapes = ((envs,), *((*node, 3),) * 3, node, node, (*edge, 2), edge, edge, edge, edge,
              edit, edit, (*edit, 2), (*edit, 2), edit, edge, (*edge, 2), edge, (envs,))
    for name, shape in zip(BINDING.reads, shapes, strict=True):
        if fields[name].shape != shape:
            raise ValueError(f'{name}: expected {shape}')
    for name, array in fields.items():
        if name in _INDICES:
            if array.dtype.kind != 'i' or (array.size and (array.min() < -2**31 or array.max() >= 2**31)):
                raise ValueError(f'{name}: expected signed indices fitting int32')
        elif array.dtype != (np.bool_ if name in _MASKS else np.float32):
            raise TypeError(f'{name}: expected boolean masks and float32 values')
        if array.ndim > 1 and not array.shape[1]:
            fields[name] = np.zeros((envs, 1, *array.shape[2:]), array.dtype)
    return Model(max(particles, 1), max(edges, 1), edits), SimpleNamespace(nenv=envs, **fields)


def unpack(chain, requests, batches):
    """Restore logical shapes, sharing unchanged refined fields with the advanced state."""
    envs, edits = requests.enabled.shape
    arrays = []
    for name, parts in zip(BINDING.writes, zip(*batches, strict=True), strict=True):
        value = np.concatenate(parts, axis=0)
        value = value.reshape(-1, *value.shape[2:])[:envs]
        if value.shape[-1] == 1:
            value = value[..., 0]
        if name == 'committed':
            value = value[:, 0]
        elif name in ('node_slot', 'right_slot'):
            value = value[:, :edits]
        elif name in _REFINED[:5] or name in ('predicted_position', 'state_position', 'state_velocity'):
            value = value[:, :chain.valid.shape[1]]
        else:
            value = value[:, :chain.constraint_valid.shape[1]]
        if name in ('committed', 'refined_valid', 'refined_constraint_valid'):
            value = value.astype(bool)
        arrays.append(value)
    refined = type(chain)(*arrays[3:13])
    state = refined._replace(position=arrays[15], velocity=arrays[16])
    return RefineStep(*arrays[:3], refined, *arrays[13:15], state, EdgeHistory(*arrays[17:]))


def pbd_edge_refine(timestep, chain, requests, previous=None):
    """Simulate one fused kernel per batch of 128 environments."""
    model, data = prepare(timestep, chain, requests, previous)
    leaf = build(model)
    return unpack(chain, requests, [leaf.simulate_batch(*args) for args in leaf.batches(data)])
