"""Runtime-routed, ordered PBD/body projection with one final velocity handoff."""

from types import SimpleNamespace

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.primitives.chol import kernel as _chol
from neuron_sim.runtime import conv as _conv
from neuron_sim.primitives.vector_math import kernel as _math
from neuron_sim.coupling.pbd_rigid.pbd_rigid_attachment import kernel as joint
from neuron_sim.pbd.scheduling.pbd_frame_history.kernel import _scratch
from neuron_sim.primitives.prim_recip import emit_div
from neuron_sim.coupling.pbd_rigid.pbd_rigid_exchange.static import BINDING as BINDING
from neuron_sim.coupling.pbd_rigid.pbd_rigid_exchange.static import Exchange, History
from neuron_sim.coupling.pbd_rigid.pbd_rigid_exchange.static import Spec as Spec
from neuron_sim.coupling.pbd_rigid.pbd_rigid_exchange.static import bind as bind
from neuron_sim.coupling.pbd_rigid.pbd_rigid_exchange.static import _unpack


def _masks(cx, index, count):
    return [cx.binary('le', cx.binary('abs', cx.binary('offset', index, -float(slot))), 0.)
            for slot in range(count)]


def _routes(cx, spec, row):
    route = cx.fields['routes'].rows(row, 1)
    return ([_masks(cx, route.cols(end), spec.particles) for end in range(spec.width)],
            [_masks(cx, route.cols(spec.width), spec.bodies)])


def _put(cx, target, value, mask):
    for col in range(target.shape[1]):
        cx.issue('copy_if', target.cols(col), value.cols(col), mask)


def _gather(cx, source, routes):
    result = cx.temp(len(routes), source.shape[1], cx.dtypes[source.slot])
    for end, masks in enumerate(routes):
        target = result.rows(end, 1)
        cx.issue('copy', target, source.rows(0, 1))
        for slot in range(1, len(masks)):
            _put(cx, target, source.rows(slot, 1), masks[slot])
    return result


def _initialize(cx, spec):
    fields = cx.fields
    state = joint._initialize(cx, SimpleNamespace(bindings=()))
    active = state[-2]
    for row in range(spec.links):
        nodes, body = _routes(cx, spec, row)
        enabled = cx.select(fields['constraint_valid'].rows(row, 1), cx.binary('fill', active.rows(row, 1), 1.), 0.)
        for routes, name in ((nodes, 'valid'), (body, 'body_valid')):
            for route in routes:
                enabled = cx.select(_gather(cx, fields[name], [route]), enabled, 0.)
        cx.issue('copy', active.rows(row, 1), enabled)
    squared = cx.binary('mul', fields['timestep'])
    alpha = emit_div(cx, cx.select(active, fields['compliance'], 0.),
                     cx.binary('mul_rows', cx.binary('fill', active, 1.), squared))
    return (*state[:-1], alpha, cx.binary('fill', active, 0.))


def _local(cx, row, nodes, body, project):
    fields = cx.fields
    local = {name: fields[name].rows(row, 1) for name in ('active', 'weights', 'local_anchor')}
    local['points'] = _gather(cx, fields['points'], nodes)
    for name in ('center', 'quat'):
        local[name] = _gather(cx, fields[name], body)
    if project:
        local.update(alpha=fields['alpha'].rows(row, 1), multiplier=fields['multiplier'].rows(row, 1),
                     inv_mass=_gather(cx, fields['inv_mass'], nodes))
        for name in ('body_inv_mass', 'inv_inertia'):
            local[name] = _gather(cx, fields[name], body)
    return local


def emit(cx, spec, *, anchors=False):
    """Gather from the latest state, project one row, then scatter before the next gather."""
    fields = cx.fields
    trace = {name: cx.temp(spec.links, width, nl.int32 if name == 'no_response' else nl.float32)
             for name, width in zip(joint._TRACE, (9, 3, 3 * spec.width, 3, 3, 1), strict=True)}
    single = SimpleNamespace(bindings=spec.bindings[:1], body_id=(0,))
    if anchors:
        trace['pre_anchor'] = cx.temp(spec.links, 3)
    for row in range(spec.links):
        with _scratch(cx):
            nodes, body = _routes(cx, spec, row)
            local = _local(cx, row, nodes, body, True)
            if anchors:
                arm = _math.emit_rotate(cx, local['local_anchor'], local['quat'])
                cx.issue('add', trace['pre_anchor'].rows(row, 1), local['center'], arm)
            cx.fields = local
            joint._project(cx, single, 0, {name: tile.rows(row, 1) for name, tile in trace.items()})
            cx.fields = fields
            for name, routes in (('points', nodes), ('center', body), ('quat', body)):
                for end, masks in enumerate(routes):
                    for slot, mask in enumerate(masks):
                        _put(cx, fields[name].rows(slot, 1), local[name].rows(end, 1), mask)
            solved = fields['solved'].rows(row, 1)
            skipped = trace['no_response'].rows(row, 1)
            cx.issue('copy', solved, cx.select(skipped, solved, 1.))
    return (*(fields[name] for name in joint._STATE), fields['solved'], *trace.values())


def _canonical(cx, ids, weights):
    pairs = [_math._join(cx, ids.rows(end, 1), weights.cols(end)) for end in range(ids.shape[0])]
    for stop in range(len(pairs) - 1, 0, -1):
        for end in range(stop):
            left, right = pairs[end:end + 2]
            swap = cx.binary('greater', left.cols(0), right.cols(0))
            for col in range(1, 4):
                larger = cx.binary('greater', left.cols(col), right.cols(col))
                smaller = cx.binary('greater', right.cols(col), left.cols(col))
                swap = cx.select(smaller, cx.binary('fill', swap, 0.), cx.select(larger, larger, swap))
            pairs[end] = joint._where(cx, swap, right, left)
            pairs[end + 1] = joint._where(cx, swap, left, right)
    return _math._join(cx, *pairs)


def _recover(cx, spec):
    fields = cx.fields
    outputs = joint._recover(cx, SimpleNamespace(bindings=()))
    material, rigid = outputs[-2:]
    claimed = cx.binary('fill', fields['active'], -1.)
    previous = cx.binary('fill', material, 0.)
    endpoints = cx.temp(max(1, spec.links), 4 + 5 * spec.width)
    cx.issue('fill', endpoints, endpoints, 0.)
    single = SimpleNamespace(bindings=spec.bindings[:1], body_id=(0,))
    for row in range(spec.links):
        nodes, body = _routes(cx, spec, row)
        cx.fields = _local(cx, row, nodes, body, False)
        _, _, point, anchor = joint._anchors(cx, single, 0)
        cx.fields = fields
        cx.issue('copy', material.rows(row, 1), point)
        cx.issue('copy', rigid.rows(row, 1), anchor)
        canonical = _canonical(cx, _gather(cx, fields['node_id'], nodes), fields['weights'].rows(row, 1))
        ends = _math._join(cx, _gather(cx, fields['rigid_id'], body), canonical)
        cx.issue('copy', endpoints.rows(row, 1), ends)
        key = _math._join(cx, fields['identity'].rows(row, 1), ends, fields['local_anchor'].rows(row, 1),
                          fields['compliance'].rows(row, 1))
        width = key.shape[1]
        for slot in range(spec.old_slots):
            with _scratch(cx):
                old = fields['old'].rows(slot, 1)
                difference = cx.binary('sub', key, old.cols(0, width))
                same = cx.binary('le', joint._nonzero(cx, difference), 0.)
                match = cx.binary('mul', same, cx.binary('mul', old.cols(width), fields['solved'].rows(row, 1)))
                cx.issue('copy_if', claimed.rows(row, 1), cx.binary('fill', same, float(slot)), match)
                _put(cx, previous.rows(row, 1), old.cols(width + 1, 3), match)
    return (*outputs, endpoints, claimed, previous)


def _leaf(spec, group, stage, *, anchors=False):
    count = max(1, spec.links)
    layouts = dict(joint._layouts(spec), routes=(count, spec.width + 1), solved=(count, 1),
                   node_id=(spec.particles, 4), rigid_id=(spec.bodies, 4), identity=(count, 8),
                   old=(spec.old_slots, 20 + 5 * spec.width))
    if stage == 'initialize':
        reads = (*joint.BINDING.reads[:12], 'compliance', 'constraint_valid', 'routes')
        writes = (*joint._STATE, 'dynamic', 'moving', 'spinning', 'active', 'alpha', 'solved')
        emitter = _initialize
    elif stage == 'sweep':
        reads = (*joint._STATE, 'inv_mass', 'body_inv_mass', 'inv_inertia', 'weights', 'local_anchor',
                 'active', 'alpha', 'routes', 'solved')
        writes = (*joint._STATE, 'solved', *joint._TRACE)
        if anchors:
            writes += ('pre_anchor',)
        emitter = emit
    else:
        reads = ('timestep', 'position', 'xpos', 'xquat', 'points', 'center', 'quat', 'dynamic', 'moving', 'spinning',
                 'weights', 'local_anchor', 'active', 'routes', 'solved', 'node_id', 'rigid_id', 'identity',
                 'compliance', 'old')
        writes = ('velocity', 'body_velocity', 'omega', 'material_anchor', 'rigid_anchor', 'endpoints',
                  'claimed_slot', 'previous_multiplier')
        emitter = _recover
    cx = _conv.Context(group)
    for name in reads:
        cx.fields[name] = cx.temp(*layouts[name], nl.int32 if name in joint._MASKS else nl.float32)
    result = emit(cx, spec, anchors=True) if anchors and stage == 'sweep' else emitter(cx, spec)
    outputs = tuple(tile.slot for tile in result)
    shapes, dtypes, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    cx.instructions['DMA'] = len(reads) + len(outputs)

    def execute(inputs):
        slots = [nl.ndarray(shapes[index], dtype=dtypes[index], buffer=nl.sbuf) for index in range(len(shapes))]
        for index, value in enumerate(inputs):
            nisa.dma_copy(dst=slots[index], src=value)
        _chol.execute_ops(slots, ops)
        results = []
        for slot in outputs:
            result = nl.ndarray(shapes[slot], dtype=dtypes[slot], buffer=nl.shared_hbm)
            nisa.dma_copy(dst=result, src=slots[slot])
            results.append(result)
        return tuple(results)

    @nki.jit
    def initialize(timestep, position, predicted_position, inv_mass, valid, xpos, xquat, predicted_xpos,
                   predicted_xquat, body_inv_mass, inv_inertia, body_valid, compliance, constraint_valid, routes):
        return execute((timestep, position, predicted_position, inv_mass, valid, xpos, xquat, predicted_xpos,
                        predicted_xquat, body_inv_mass, inv_inertia, body_valid, compliance, constraint_valid, routes))

    @nki.jit
    def sweep(points, center, quat, multiplier, inv_mass, body_inv_mass, inv_inertia, weights, local_anchor,
              active, alpha, routes, solved):
        return execute((points, center, quat, multiplier, inv_mass, body_inv_mass, inv_inertia, weights, local_anchor,
                        active, alpha, routes, solved))

    @nki.jit
    def recover(timestep, position, xpos, xquat, points, center, quat, dynamic, moving, spinning, weights,
                local_anchor, active, routes, solved, node_id, rigid_id, identity, compliance, old):
        return execute((timestep, position, xpos, xquat, points, center, quat, dynamic, moving, spinning, weights,
                        local_anchor, active, routes, solved, node_id, rigid_id, identity, compliance, old))

    function = {'initialize': initialize, 'sweep': sweep, 'recover': recover}[stage]
    types = tuple(np.int32 if name in joint._MASKS else np.float32 for name in reads)
    return _conv.Kernel(f'{BINDING.segment}_{stage}', reads, writes, group, cx.instructions, cx.slot_bytes,
                        function, shapes[:len(reads)], types)


def build(m, G=1):
    initialize = _leaf(m, G, 'initialize')
    sweep = _leaf(m, G, 'sweep') if m.iterations and m.links else None
    recover = _leaf(m, G, 'recover')
    links = m.links

    def run(data, launch):
        batches = []
        for start in range(0, data.nenv, 128 * G):
            indices = np.arange(start, start + 128 * G)
            indices[indices >= data.nenv] = 0
            slots = {}

            def dispatch(leaf, slots=slots, indices=indices):
                for name, shape, dtype in zip(leaf.reads, leaf.shapes, leaf.dtypes, strict=True):
                    if name not in slots:
                        slots[name] = np.ascontiguousarray(getattr(data, name)[indices], dtype=dtype).reshape(shape)
                outputs = launch(leaf, *(slots[name] for name in leaf.reads))
                slots.update(zip(leaf.writes, outputs, strict=True))

            dispatch(initialize)
            traces = {name: [] for name in (*joint._TRACE, 'multiplier')}
            if sweep is not None:
                for _ in range(m.iterations):
                    dispatch(sweep)
                    for name, frames in traces.items():
                        frames.append(slots[name])
            dispatch(recover)
            slots.update(position=slots['points'], xpos=slots['center'], xquat=slots['quat'])
            tails = ((3, 3), (3,), (m.width, 3), (3,), (3,), (), (3,))
            for (name, frames), tail in zip(traces.items(), tails, strict=True):
                shape = (128, G, m.iterations, links, *tail)
                dtype = np.int32 if name == 'no_response' else np.float32
                slots['multiplier_history' if name == 'multiplier' else name] = (
                    np.stack(frames, axis=2).reshape(shape) if frames else np.empty(shape, dtype))
            for name in ('active', 'solved', 'claimed_slot'):
                slots[name] = slots[name][:, :, :links, 0].astype(int if name == 'claimed_slot' else bool)
            for name in ('material_anchor', 'rigid_anchor', 'multiplier', 'previous_multiplier', 'endpoints'):
                slots[name] = slots[name][:, :, :links]
            slots['no_response'] = slots['no_response'].astype(bool)
            batches.append(tuple(slots[name].reshape(128 * G, *slots[name].shape[2:])
                                 for name in (*BINDING.writes[:-1], 'solved', 'endpoints')))
        *values, solved, endpoints = (np.concatenate(parts)[:data.nenv] for parts in zip(*batches, strict=True))
        pairs = endpoints[:, :, 4:].reshape(data.nenv, links, m.width, 5)
        snapshot = History(data.link_id.copy(), data.generation.copy(), _unpack(pairs[0, ..., :4], data.id_types[0]),
                           _unpack(endpoints[0, :, :4], data.id_types[1]), pairs[..., 4].copy(),
                           data.local_anchor[:, :links].copy(), data.compliance[:, :links].copy(), solved,
                           values[BINDING.writes.index('multiplier')].copy())
        return Exchange(*values, snapshot)

    return _conv.LocalPlan(run)


def run(timestep, position, predicted_position, inv_mass, valid, xpos, xquat, predicted_xpos,
        predicted_xquat, body_inv_mass, inv_inertia, body_valid, bindings, weights, body_id,
        local_anchor, compliance, constraint_valid, iterations, node_id, rigid_id, link_id,
        generation, history=None):
    spec, data = bind(timestep, position, predicted_position, inv_mass, valid, xpos, xquat, predicted_xpos,
                      predicted_xquat, body_inv_mass, inv_inertia, body_valid, bindings, weights, body_id,
                      local_anchor, compliance, constraint_valid, iterations, node_id, rigid_id, link_id,
                      generation, history)
    return _conv.run_segment(spec, data, BINDING.segment)[0]


pbd_rigid_exchange = run
