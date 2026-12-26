"""Resident maximal-coordinate wake propagation and single history commit."""

from math import prod
from types import SimpleNamespace

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.runtime.flags import bit
from neuron_sim.runtime.layout import field_shapes
from neuron_sim.runtime import conv as _conv
from neuron_sim.solver.sleep.island_sleep_update import kernel as island_sleep_update
from neuron_sim.solver.sleep.sleep_bridge import kernel as sleep_bridge
from neuron_sim.solver.sleep.sleep_commit import kernel as sleep_commit
from neuron_sim.solver.sleep.sleep_island_remap import kernel as remap
from neuron_sim.solver.sleep.sleep_kinematic_wake import kernel as support
from neuron_sim.solver.sleep.sleep_step.static import BINDING, FIELDS


def _mask(cx, op, left, right):
    result = cx.temp(*left.shape, nl.int32)
    cx.issue(op, result, left, right)
    return result


def _sources(cx, model, velocity):
    fields = cx.fields
    wrench = fields['xfrc_applied']
    zero = support._constant(cx, 1, 1)
    nonzero = remap._issue(cx, 'ne', cx.temp(*wrench.shape), wrench, zero)
    count = cx.temp(model.nbody, 1)
    cx.issue('sum_cols', count, nonzero)
    cx.issue('add', count, count, fields['wake_request'])
    if model.nattachment and model.nsupport:
        spec = SimpleNamespace(nbody=model.nbody, nsupport=model.nsupport, nslot=model.nattachment)
        delta, relative, source, direct = support._points(cx, spec, velocity)
        cx.issue('add', count, count, direct)
        for tile in (delta, relative, source, direct):
            cx.release(tile)
    return _mask(cx, 'ge', count, 1.)


def _graph(cx, model, dynamic, excitation):
    fields = cx.fields
    bodies = model.nbody
    base = support._constant(cx, 4 * bodies, 1, 65535, nl.int32)
    graph = dict(base=base, dynamic=dynamic, old_time=fields['quiet_time'], old_asleep=fields['sleeping'],
                 excitation=excitation, reset=fields['reset'], edges=fields.get('edges'), valid=fields.get('valid'))
    for name in sleep_bridge.BINDING.writes:
        rows = 1 if name == 'nisland' else bodies
        width = bodies if name == 'members' else 1
        graph[name] = cx.temp(rows, width, nl.float32 if name.endswith('_time') else nl.int32)
    cx.fields = graph
    sleep_bridge.emit(cx, model)
    cx.fields = fields
    return graph


def emit(cx, model, constants):
    fields = cx.fields
    bodies = model.nbody
    for name in ('dt', 'linear_threshold', 'angular_threshold', 'sleep_duration'):
        fields[name] = support._constant(cx, 1, 1, float(np.float32(getattr(model, name))))
    dynamic = _mask(cx, 'lt', fields['fixed'], 1)
    bad = _mask(cx, 'mask_bits', fields['flags'], 1 << bit('BAD_STATE'))
    live = _mask(cx, 'lt', cx.binary('add', bad, fields['reset']), 1.)
    eligible = _mask(cx, 'mul_rows', dynamic, live)
    awake = _mask(cx, 'mul', eligible, cx.binary('lt', fields['sleeping'], 1))
    velocity = sleep_commit._masked(cx, fields['qvel'], awake)
    excitation = _sources(cx, model, velocity)
    graph_start = len(cx.ops)
    graph = _graph(cx, model, dynamic, excitation)
    decision_start = len(cx.ops)
    cx.fields = dict(fields, dynamic=eligible, body_island=graph['body_island'], asleep=fields['sleeping'],
                     velocity=velocity.cols(0, 3), omega=velocity.cols(3, 3), wake=graph['wake'],
                     edges=None, valid=None)
    timer, asleep, flags = island_sleep_update.emit(cx, bodies, 0)
    commit_start = len(cx.ops)
    cx.fields = fields
    held = _mask(cx, 'mask_bits', flags, 1 << bit('BAD_STATE'))
    good = _mask(cx, 'lt', held, 1)
    advance = _mask(cx, 'mul_rows', eligible, good)
    active = _mask(cx, 'mul', advance, cx.binary('lt', asleep, 1))
    wake = _mask(cx, 'mul', advance, graph['wake'])
    first = _mask(cx, 'mul', active, fields['sleeping'])
    frozen = _mask(cx, 'mul', asleep, fields['sleeping'])
    protected = _mask(cx, 'lt', advance, 1)
    cx.issue('copy_if', protected, frozen, frozen)
    reset = _mask(cx, 'mul_rows', dynamic, _mask(cx, 'mul', fields['reset'], good))
    fields.update(flags=flags, active=active, wake=wake, first_awake=first,
                  dt=support._constant(cx, bodies, 1, float(np.float32(model.dt))))
    fixed = fields['fixed']
    fields['fixed'] = protected
    sleep_commit.emit(cx, bodies, constants)
    fields['fixed'] = fixed
    for name in ('sleeping', 'qacc_warmstart'):
        tile = fields[name]
        zero = support._constant(cx, *tile.shape, 0, cx.dtypes[tile.slot])
        remap._issue(cx, 'overwrite', tile, zero, reset)
    for name, target in (('body_island', graph['body_island']), ('nisland', graph['nisland']),
                         ('quiet_time', timer)):
        fields[name] = remap._issue(cx, 'overwrite', target, fields[name], held)
    for name in ('reset', 'wake_request', 'xfrc_applied'):
        tile = fields[name]
        zero = support._constant(cx, *tile.shape, 0, cx.dtypes[tile.slot])
        fields[name] = remap._issue(cx, 'overwrite', zero, tile, held)
    return graph_start, decision_start, commit_start


def build(m, G=1):
    if hasattr(m, 'cache'):
        return m.cache((__name__, G), lambda: _build(m, G))
    return _build(m, G)


def _build(model, group):
    params = np.asarray([model.dt, model.linear_threshold, model.angular_threshold, model.sleep_duration], np.float32)
    if not np.isfinite(params).all() or params[0] <= 0 or min(params[1:]) < 0:
        raise ValueError('expected positive dt and nonnegative finite sleep parameters')
    cx = _conv.Context(group)
    for spec in FIELDS:
        if spec.name not in BINDING.reads:
            continue
        shape = field_shapes(spec, model)[0] or (1,)
        if prod(shape):
            dtype = nl.float32 if spec.kind == 'real' else nl.int32
            cx.fields[spec.name] = cx.temp(shape[0], prod(shape[1:]), dtype)
    reads = tuple(cx.fields)
    count = len(reads)
    graph_start, decision_start, commit_start = emit(cx, model, ())
    before = tuple(cx.ops[:graph_start])
    graph = tuple(cx.ops[graph_start:decision_start])
    decision = tuple(cx.ops[decision_start:commit_start])
    commit = tuple(cx.ops[commit_start:])
    outputs = tuple(cx.fields[name].slot for name in BINDING.writes)
    shapes, types = tuple(cx.shapes), tuple(cx.dtypes)
    cx.instructions['DMA'] = count + len(outputs)
    if cx.slot_bytes > _conv.CAPACITY:
        raise _conv.CapacityError(f'{cx.slot_bytes} bytes/partition exceeds {_conv.CAPACITY}')

    @nki.jit
    def kernel(xpos, xquat, qvel, qacc_warmstart, quiet_time, sleeping, body_island, flags, nisland,
               wake_request, xfrc_applied, reset, fixed, qacc, inv_mass, inv_inertia,
               port0=None, port1=None, port2=None, port3=None, port4=None, port5=None, port6=None):
        inputs = (xpos, xquat, qvel, qacc_warmstart, quiet_time, sleeping, body_island, flags, nisland,
                  wake_request, xfrc_applied, reset, fixed, qacc, inv_mass, inv_inertia,
                  port0, port1, port2, port3, port4, port5, port6)
        slots = [nl.ndarray(shape, types[index], buffer=nl.sbuf) for index, shape in enumerate(shapes)]
        for index in range(count):
            nisa.dma_copy(dst=slots[index], src=inputs[index])
        remap.execute_ops(slots, before)
        sleep_bridge._execute(slots, graph)
        island_sleep_update.execute_ops(slots, decision)
        remap.execute_ops(slots, commit)
        result = []
        for index in outputs:
            output = nl.ndarray(shapes[index], types[index], buffer=nl.shared_hbm)
            nisa.dma_copy(dst=output, src=slots[index])
            result.append(output)
        return tuple(result)

    dtypes = tuple(np.float32 if dtype == nl.float32 else np.int32 for dtype in types[:count])
    return _conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, group, cx.instructions, cx.slot_bytes,
                        kernel, shapes[:count], dtypes, input_names=reads)
