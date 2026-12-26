"""Resident cable step advance. Target supplies prescribed poses and payout on its grid."""

from collections import namedtuple

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.ops.operator import Operator
from neuron_sim.runtime import conv as _conv
from neuron_sim.primitives import matvec as _matvec
from neuron_sim.cable.core.cable_full_step import kernel as cable_full_step
from neuron_sim.cable.supports.cable_winch import kernel as cable_winch
from neuron_sim.cable.core.cable_batch_state import kernel as batch
from neuron_sim.cable.core.cable_axial_force.kernel import _unit_and_length
from neuron_sim.cable.core.cable_remesh.kernel import _digits, _scratch
from neuron_sim.cable.core import cable_step_state as schema
from neuron_sim.types import Binding, make_data_class

OPERATOR = Operator(
    name="cable_step_entry",
    summary="One resident cable step: restore the grid, advance the chain and apply winch limits.",
    reference=(),
    kernel=("build", "BINDING", "THERMAL", "WIDTHS", "CABLES", "RESTORED", "binding", "check_controls", "bind",
            "unpack"),
    static=(),
    host=(),
    device_entry=None,
    status="chip",
    internal=False,
)

BINDING = Binding('cable_step_entry', batch.BINDING.reads + ('controls', 'supports'), ('restored', 'diagnostics'))
THERMAL = ('cable_node_temperature', 'cable_previous_temperature')
WIDTHS = {'cable_node_temperature': 1, 'cable_previous_temperature': 1, 'cable_material': 3,
          'cable_plastic_curvature': 2, 'cable_bend_history': 1, 'cable_reel_displacement': 1,
          'cable_reel_speed': 1, 'cable_reel_interval': 2, 'cable_transported': 4}
CABLES = ('cable_reel_interval',)
RESTORED = ('cable_transported',)
_Data = make_data_class(BINDING.reads + BINDING.writes)
_State = namedtuple('_State', schema.BATCH)


def _added(variants):
    """Added step fields the program of ``variants`` reads (node slots, widths ``WIDTHS``)."""
    variants = variants or {}
    names = THERMAL if variants.get('thermal') else ()
    return names + tuple(name for name in dict.fromkeys(variants.get('reads', ())) if name not in names)


def _chained(variants):
    """Added fields of ``variants`` packed per node slot into the dense chain: not the per-cable fields
    ``CABLES`` (one row per cable) or the fields ``RESTORED`` that only the grid restore reads."""
    return tuple(name for name in _added(variants) if name not in CABLES and name not in RESTORED)


def binding(variants=None):
    """The ports of the program ``build`` emits for ``variants``: a thermal insert also reads the node
    temperatures and writes the ones it used as ``cable_previous_temperature``; an insert that keeps added
    state names it in ``variants['reads']`` and ``variants['writes']`` (read, then written per live node, or per
    cable for ``CABLES``)."""
    reads = _added(variants)
    writes = (THERMAL[1:] if variants and variants.get('thermal') else ()) + tuple((variants or {}).get('writes', ()))
    if not reads and not writes:
        return BINDING
    return Binding(BINDING.segment, BINDING.reads + reads, BINDING.writes + writes)


def _route(cx, target, source, matrix):
    for index in range(source.shape[0]):
        cx.ops.append(('copy_point', target.ref(), source.rows(index, 1).ref(), matrix.cols(index).ref()))
        cx.instructions['Vector'] += 1


def _restore(cx, size, variants):
    fields = cx.fields
    count = fields['initial'].shape[0]
    fields['restored'] = restored = cx.binary('copy', fields['initial'])
    fields['response'] = response = cx.temp(count, 8)
    with _scratch(cx):
        source, target = (cx.binary('copy', fields[name]) for name in ('old_ids', 'new_ids'))
        cx.issue('fill', source.cols(7), source.cols(7), 0.)
        indices = cx.temp(count, 1)
        for index in range(count):
            row = indices.rows(index, 1)
            cx.issue('fill', row, row, float(index))
        old = batch._grid(cx, source, fields['old'], indices, size)
        new = batch._grid(cx, target, restored, indices, size)
        claim = batch._match(cx, target, source)
        keep = cx.binary('mul', new.live, cx.binary('le', fields['masks'].cols(1), 0.))
        cx.issue('mul', claim, claim, batch._expand(cx, keep, count))
        cx.issue('mul', claim, claim, _matvec.emit_transpose(cx, batch._expand(cx, old.live, count)))
        with _scratch(cx):
            batch._motion(cx, old, new, claim, restored, source, target)
        with _scratch(cx):
            batch._transfer(cx, old, new, claim, restored, cx.temp(count, count))
        if 'transport' in variants:
            variants['transport'](cx, new, keep, restored)
        batch._advance(cx, new, target, restored, response)
        cx.issue('copy', restored.cols(13), response.cols(0))


def _chain(cx, start, size, iterations, supports, variants, written):
    fields = cx.fields
    history = bool(variants.get('history'))
    thermal = bool(variants.get('thermal'))
    ids, state, response, control, step, out = (
        fields[name].rows(start, size) for name in ('new_ids', 'restored', 'response', 'controls', 'dt', 'diagnostics'))
    live = cx.binary('ge', ids.cols(6), 0.)
    indices = cx.temp(size, 1)
    rank = cx.temp(size, 1)
    for index in range(size):
        row = indices.rows(index, 1)
        cx.issue('fill', row, row, float(index))
        if index:
            cx.issue('add', rank.rows(index, 1), rank.rows(index - 1, 1), live.rows(index - 1, 1))
        else:
            cx.issue('fill', rank.rows(0, 1), row, 0.)
    scatter = batch._pair(cx, 'eq', cx.select(live, rank, -1.), indices)
    gather = _matvec.emit_transpose(cx, scatter)
    moving = _matvec.emit_jv(cx, batch._match(cx, cx.binary('copy', ids.cols(4, 3)), cx.binary('copy', supports)),
                             cx.binary('copy', supports.cols(3)))
    added = (('history', state.cols(12)),) if history else ()
    added += tuple((name, fields[name].rows(start, size)) for name in _chained(variants))
    offsets, width = {}, 26
    for name, value in added:
        offsets[name] = width
        width += value.shape[1]
    packed = cx.temp(size, width)
    for offset, value in ((0, state.cols(1, 7)), (7, response.cols(2, 3)), (10, ids.cols(7)),
                          (11, moving), (12, control), *((offsets[name], value) for name, value in added)):
        cx.issue('copy', packed.cols(offset, value.shape[1]), value)
    dense = cx.binary('fill', packed, 0.)
    _route(cx, dense, packed, gather)
    valid = cx.temp(size, 1, nl.int32)
    cx.issue('copy', valid, batch._reduce(cx, gather))
    fixed = dense.cols(10)
    weights = cx.select(valid, cx.select(fixed, cx.binary('fill', valid, 0.), dense.cols(12)), 1.)
    position, velocity = dense.cols(0, 3), dense.cols(3, 3)
    count = size - 1
    edges = tuple((index, index + 1) for index in range(count))
    edge = cx.binary('copy', valid.rows(1, count))
    params = dense.rows(0, count)
    force = cx.binary('add', dense.cols(7, 3), dense.cols(13, 3))
    cx.fields = dict(position=position, velocity=velocity, inv_mass=weights, external_force=force, dt=step,
                     node_valid=valid, fixed=fixed, rest_length=params.cols(6), stiffness=params.cols(20),
                     damping=params.cols(21), edge_enabled=edge, rest_position=dense.cols(16, 3),
                     bending_stiffness=dense.cols(19), hinge_enabled=valid, moving=dense.cols(11))
    if history:
        cx.fields['history'] = dense.cols(offsets['history'])
    if thermal:
        cx.fields.update(temperature=dense.cols(offsets[THERMAL[0]]),
                         previous_temperature=dense.cols(offsets[THERMAL[1]]))
    for name in _chained(variants):
        cx.fields[name] = dense.cols(offsets[name], WIDTHS[name])
    for name in CABLES:
        if name in variants.get('reads', ()):
            cx.fields[name] = fields[name].rows(start // size, 1)
    if 'chain' in variants:
        variants['chain'](cx, edges, size)
    else:
        cable_full_step.emit(cx, edges, size, advance=variants.get('advance'), axial=variants.get('axial'),
                             node_step=variants.get('node_step'), bending=variants.get('bending'))
    chained = cx.fields
    prediction, force = chained['position'], chained['node_force']
    stretch = chained['history'] if history else None
    inactive = float(np.finfo(np.float32).max)
    limit = cx.select(edge, params.cols(25), inactive)
    cx.fields = dict(initial_position=position, initial_velocity=velocity, inv_mass=weights, external_force=force,
                     dt=step.rows(0, 1), initial_length=cx.select(edge, params.cols(22), inactive),
                     speed=cx.select(edge, params.cols(23), 0.),
                     min_length=cx.select(edge, params.cols(24), inactive), max_length=limit)
    if 'reel' in variants:
        cx.fields.update(predicted=prediction, edge_valid=edge, reverse=ids.cols(3).rows(0, 1),
                         **{name: chained[name] for name in variants.get('reads', ()) if name in chained})
        variants['reel'](cx, edges, iterations)
    else:
        cable_winch.emit(cx, edges, iterations)
    result = cx.fields
    kept = {name: result[name] if name in result else chained[name] for name in variants.get('writes', ())}
    cx.fields = fields
    for axis in range(3):
        cx.issue('copy_if', result['position'].cols(axis), position.cols(axis), fixed)
        cx.issue('copy_if', result['velocity'].cols(axis), velocity.cols(axis), dense.cols(11))
    delta = cx.binary('sub', position.rows(1, count), position.rows(0, count))
    actual, _ = _unit_and_length(cx, delta)
    summary = cx.temp(size, 15)
    cx.issue('fill', summary, summary, 0.)
    for offset, value in ((0, prediction), (3, force), (6, result['reaction'])):
        cx.issue('copy', summary.cols(offset, 3), value)
    for offset, value in enumerate((result['length'], actual, result['tension'], result['actual_change'],
                                    result['work'], result['no_response']), 9):
        cx.issue('copy_if', summary.rows(0, count).cols(offset), cx.binary('copy', value), edge)
    _route(cx, state.cols(1, 3), result['position'], scatter)
    _route(cx, state.cols(4, 3), result['velocity'], scatter)
    if history:
        _route(cx, state.cols(12), stretch, scatter)
    for name, value in kept.items():
        if name in CABLES:
            cx.issue('copy', written[name].rows(start // size, 1), value)
        else:
            _route(cx, written[name].rows(start, size), value, scatter)
    _route(cx, out, summary, scatter)
    has_edge = _matvec.emit_jv(cx, scatter.cols(0, count), edge)
    cx.issue('copy_if', out.cols(9), control.cols(10), cx.binary('le', has_edge, 0.))


def build(model, G=1, *, iterations=3, nmaterial=None, variants=None):
    """Specialize capacities and sweep count only; compact live slots on device."""
    dims = schema.dimensions(model)
    cables, size = int(dims.ncable), int(dims.capacity)
    materials = cables if nmaterial is None else nmaterial
    ports = binding(variants)
    if size < 2 or not cables or any(type(value) is not int or value < 1 for value in (materials, iterations)):
        raise ValueError('expected positive cable, material and sweep counts and at least two node slots')
    count = cables * size
    specs = ((count, 8), (count, 15)) * 2 + ((materials, 3), (materials, 5), (count, 1), (count, 2),
                                             (count, 14), (2 * cables, 4))
    types = (np.int32, np.float32) * 3 + (np.float32, np.int32, np.float32, np.int32)
    extra = ports.reads[len(BINDING.reads):]
    specs += tuple((cables if name in CABLES else count, WIDTHS[name]) for name in extra)
    types += (np.float32,) * len(extra)
    cx = _conv.Context(G)
    for name, shape, dtype in zip(ports.reads, specs, types, strict=True):
        cx.fields[name] = cx.temp(*shape, nl.int32 if dtype == np.int32 else nl.float32)
    _restore(cx, size, variants or {})
    state = cx.fields['restored']
    cx.fields['diagnostics'] = cx.binary('fill', state, 0.)
    written = {name: cx.binary('copy', cx.fields[name]) for name in (variants or {}).get('writes', ())}
    if variants and variants.get('thermal'):
        written[THERMAL[1]] = cx.binary('copy', cx.fields[THERMAL[0]])
    for cable in range(cables):
        with _scratch(cx):
            _chain(cx, cable * size, size, iterations, cx.fields['supports'].rows(2 * cable, 2), variants or {},
                   written)
    if cx.slot_bytes > _conv.CAPACITY:
        raise _conv.CapacityError(f'{cx.slot_bytes} bytes per partition')
    shapes, dtypes, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    outputs = tuple((written[name] if name in written else cx.fields[name]).slot for name in ports.writes)
    cx.instructions['DMA'] += len(specs) + len(outputs)

    def launch(inputs):
        slots = [nl.ndarray(shape, dtypes[index], buffer=nl.sbuf) for index, shape in enumerate(shapes)]
        for index, source in enumerate(inputs):
            nisa.dma_copy(dst=slots[index], src=source)
        batch._execute(slots, ops)
        results = []
        for index in outputs:
            result = nl.ndarray(shapes[index], nl.float32, buffer=nl.shared_hbm)
            nisa.dma_copy(dst=result, src=slots[index])
            results.append(result)
        return tuple(results)

    @nki.jit
    def kernel(old_ids, old, new_ids, initial, keys, materials, dt, masks, controls, supports):
        return launch((old_ids, old, new_ids, initial, keys, materials, dt, masks, controls, supports))

    @nki.jit
    def thermal(old_ids, old, new_ids, initial, keys, materials, dt, masks, controls, supports,
                cable_node_temperature, cable_previous_temperature):
        return launch((old_ids, old, new_ids, initial, keys, materials, dt, masks, controls, supports,
                       cable_node_temperature, cable_previous_temperature))

    # the ten inputs of every program and at most one per added field (WIDTHS names nine)
    if len(specs) > 19:
        raise ValueError(f'cable_step_entry: {len(specs)} inputs, at most 19')

    @nki.jit
    def added(old_ids, old, new_ids, initial, keys, materials, dt, masks, controls, supports,
              arg10=None, arg11=None, arg12=None, arg13=None, arg14=None, arg15=None, arg16=None, arg17=None,
              arg18=None):
        return launch((old_ids, old, new_ids, initial, keys, materials, dt, masks, controls, supports,
                       arg10, arg11, arg12, arg13, arg14, arg15, arg16, arg17, arg18)[:len(specs)])

    function = kernel if not extra else thermal if extra == THERMAL else added
    return _conv.Kernel(ports.segment, ports.reads, ports.writes, G, cx.instructions, cx.slot_bytes,
                        function, shapes[:len(specs)], types)


def check_controls(target, controls, *, label='cable Options.controls', kept=None):
    """Check the controls of :func:`bind` for the grid ``target`` before any frame is bound.

    The names are the keyword parameters of ``bind`` but ``previous`` (resident history, not a control),
    ``cable_step_state.CONTROLS``. Each value must convert to float32 and broadcast to the shape ``bind`` writes it
    into: per node ``(env, cable, node)`` for ``inv_mass`` and ``bending_stiffness``, ``(env, cable, node, 3)`` for
    ``external_force`` and ``rest_position``, per segment ``(env, cable, node - 1)`` for the others. Values in
    float32 must be finite (``max_length`` may be +inf), ``inv_mass``, ``stiffness``, ``damping``,
    ``bending_stiffness`` and ``min_length`` nonnegative, and ``min_length <= max_length`` (the one of the pair
    left out taken from ``kept``, else its default). The check is ``cable_step_state.check_controls``, which
    imports no device toolchain.

    Raises
    ------
    OptionsError
        A control is unknown, does not convert or broadcast, or has a value outside its range; the message
        names the control and the value.
    """
    return schema.check_controls(target, controls, label=label, kept=kept)


def bind(model, target, bindings, dt, *, previous=None, inv_mass=1, external_force=0, rest_position=0,
         stiffness=0, damping=0, bending_stiffness=0, speed=0, min_length=0, max_length=np.inf):
    """Pack cable step state dictionaries. Omit previous for a fresh or unchanged grid."""
    schema.validate(model, target)
    if previous is not None:
        schema.validate(model, previous)
    initial = _State(*(target[name] for name in schema.BATCH))
    old = initial if previous is None else _State(*(previous[name] for name in schema.BATCH))
    if any(key >= 0 and key not in bindings for key in initial.cable_id.flat):
        raise ValueError('missing material binding')
    if any(not 0 < value < np.inf for value in np.asarray(dt, np.float32).flat):
        raise ValueError('expected positive finite dt')
    packed = batch.bind(bindings, old, initial, dt, reset=previous is None)
    controls = np.zeros((*initial.arc.shape, 14), np.float32)
    controls[..., 0] = inv_mass
    controls[..., 1:4] = external_force
    controls[..., 4:7] = rest_position
    controls[..., 7] = bending_stiffness
    for column, value in enumerate((stiffness, damping, target['length'], speed, min_length, max_length), 8):
        controls[..., :-1, column] = value
    supports = np.empty((*target['endpoint_id'].shape, 4), np.int32)
    supports[..., :3] = np.moveaxis(_digits(target['endpoint_id']), 1, -1)
    supports[..., 3] = target['moving']
    return _Data(packed.nenv, np.float32, *(getattr(packed, name) for name in batch.BINDING.reads),
                 controls, supports, np.empty_like(packed.initial), np.empty_like(packed.initial))


def unpack(model, target, result):
    """Return independent, writable cable step state arrays, including untouched identities.

    The structure is checked, not the values: a row whose cable diverged (NaN or Inf) is returned as it is,
    so the rest of the batch can be read and that row reset (``cable_step_state.nonfinite_rows``)."""
    state, out = result.restored, result.diagnostics
    segments = state[..., :-1, :]
    values = dict(target, arc=state[..., 0], position=state[..., 1:4], velocity=state[..., 4:7],
                  reference_length=segments[..., 7], mass=segments[..., 8], momentum=segments[..., 9:12],
                  plastic_stretch=segments[..., 12], internal_extension=segments[..., 13],
                  temperature=segments[..., 14], predicted_position=out[..., :3],
                  node_force=out[..., 3:6], reaction=out[..., 6:9])
    for column, name in enumerate(('length', 'actual_length', 'tension', 'actual_change', 'work', 'no_response'), 9):
        values[name] = out[..., :-1, column]
    data = {name: value.astype(target[name].dtype, order='C', copy=True) for name, value in values.items()}
    schema.validate(model, data, finite=False)
    return data
