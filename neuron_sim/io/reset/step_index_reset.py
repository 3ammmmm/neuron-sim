"""Indexed reset at the batch boundary, before the first assembly of a step."""

from copy import copy
from math import prod
from numbers import Integral
from typing import NamedTuple

import numpy as np

from neuron_sim.ops.operator import Operator
from neuron_sim.runtime.device_names import canonical
from neuron_sim.runtime.step_extension import bind_batch, declarations
from neuron_sim.io.reset.indexed_reset_step.static import EMPTY_STEP

OPERATOR = Operator(
    name="step_index_reset",
    summary="Indexed reset of a batch or a Sim at the batch boundary, before the first assembly of a step.",
    reference=(),
    kernel=(),
    static=(),
    host=("Receipt", "reset_batch", "reset", "reset_and_step"),
    device_entry=None,
    status="chip",
    internal=True,
)


class Receipt(NamedTuple):
    selected: np.ndarray
    request_index: np.ndarray


def reset_batch(model, data, env_ids=None, *, device, initial=None, keyframe=None, qpos=None, qvel=None,
                history_fields=None):
    """Return the indexed reset step's new batch and receipt without running forward.

    By default all step-extension state is reset. Pass an explicit subset to preserve
    other extensions. Initial must be a full batch from the same model.
    """
    device = canonical(device)
    if device == 'reference':
        from neuron_sim.io.reset.indexed_reset_step.reference import indexed_reset_step
    elif device == 'sim':
        from neuron_sim.io.reset.indexed_reset_step.kernel import indexed_reset_step
    else:
        raise ValueError('indexed reset requires reference or simulator')

    data = bind_batch(model, data)
    defaults = {spec.name: spec.zero for item in declarations(model) for spec in getattr(item, 'state', ())}
    if history_fields is None:
        history_fields = tuple(defaults)
    elif isinstance(history_fields, str):
        raise TypeError('expected a sequence of history field names')
    else:
        history_fields = tuple(history_fields)
        if not set(history_fields).issubset(defaults):
            raise ValueError('history fields must belong to the enabled step extensions')
    result = indexed_reset_step(model, data, env_ids, initial=initial, keyframe=keyframe, qpos=qpos, qvel=qvel,
                                history_fields=history_fields)
    for name in history_fields:
        if name not in EMPTY_STEP and defaults[name] != 0:
            getattr(result.data, name)[result.selected] = defaults[name]
    return result


def reset(sim, env_ids=None, **request):
    """Commit a reset before the next ordinary Sim.step rebuilds derived fields.

    On trn, IDs must be unique and initial must be resident. Extension history
    stays resident and unchanged unless explicitly named in history_fields; a named
    field spread over several partitions per environment (the wide FEM path) is
    reset after the program by host writes of the selected environments' rows.
    An enabled pose stream publishes the selected rows as a new generation.
    State placed with several environments per partition, or split across
    cores, is reset row by row through host copies of the selected rows; a
    pose stream needs one environment per partition.
    """
    if sim._device == 'trn':
        return _resident_reset(sim, env_ids, **request)
    data, selected, order = reset_batch(sim._model, sim._data, env_ids, device=sim._device, **request)
    sim._data = data
    return Receipt(selected, order)


def _bridge(model, fields, packed, unpack, fills=()):
    """Move physical words without casting; group inputs to fit fixed NKI signatures."""
    import nki
    import nki.isa as nisa
    import nki.language as nl

    from neuron_sim.runtime import conv as _conv, device as _device
    from neuron_sim.runtime import resident_plan as resident

    if not unpack and len(fields) > 16:
        steps, blocks = [], {}
        for start in range(0, len(fields), 16):
            group = dict(tuple(fields.items())[start:start + 16])
            name = f'block_{start}'
            blocks[name] = resident.Tensor((sum(prod(spec.shape) for spec in group.values()),), np.int32)
            leaf, = _bridge(model, group, blocks[name], False).steps
            steps.append(resident.Leaf(name, model, leaf.kernel, leaf.inputs, {'current': name}))
        final = _bridge(model, blocks, packed, False)
        slots = {**{name: name for name in blocks}, **final.slots}
        return resident.Program((*steps, *final.steps), {**fields, **final.specs}, slots, final.commits)

    spans = []
    offset = 0
    for spec in fields.values():
        width = prod(spec.shape)
        spans.append((offset, width, nl.float32 if spec.dtype.kind == 'f' else nl.int32))
        offset += width
    rows = _device._ROWS
    if offset != prod(packed.shape):
        raise ValueError('incompatible packed reset layout')

    @nki.jit
    def pack(port0, port1=None, port2=None, port3=None, port4=None, port5=None, port6=None, port7=None,
             port8=None, port9=None, port10=None, port11=None, port12=None, port13=None, port14=None, port15=None):
        arrays = (port0, port1, port2, port3, port4, port5, port6, port7,
                  port8, port9, port10, port11, port12, port13, port14, port15)
        result = nl.ndarray((rows, offset), nl.int32, buffer=nl.shared_hbm)
        for index, (start, width, dtype) in enumerate(spans):
            tile = nl.ndarray((rows, width), dtype, buffer=nl.sbuf)
            nisa.dma_copy(dst=tile, src=arrays[index])
            nisa.dma_copy(dst=result[:, start:start + width], src=tile.view(nl.int32))
        return result

    @nki.jit
    def split(current, selected=None):
        results = []
        if fills:
            mask = nl.ndarray((rows, 1), nl.int32, buffer=nl.sbuf)
            nisa.dma_copy(dst=mask, src=selected)
        for index, (start, width, dtype) in enumerate(spans):
            tile = nl.ndarray((rows, width), nl.int32, buffer=nl.sbuf)
            nisa.dma_copy(dst=tile, src=current[:, start:start + width])
            for position, value in fills:
                if position == index:
                    default = nl.ndarray((rows, width), dtype, buffer=nl.sbuf)
                    nisa.memset(dst=default, value=value)
                    nisa.tensor_copy_predicated(dst=tile, src=default.view(nl.int32),
                                                predicate=mask.view(nl.uint32).broadcast(1, width))
            result = nl.ndarray((rows, width), dtype, buffer=nl.shared_hbm)
            nisa.dma_copy(dst=result, src=tile.view(dtype))
            results.append(result)
        return tuple(results)

    inputs, outputs = fields, {'current': packed}
    if unpack:
        inputs, outputs = outputs, inputs
        if fills:
            inputs['selected'] = resident.Tensor((1, 1, 1), np.int32)
    name = 'indexed_reset_unpack' if unpack else 'indexed_reset_pack'
    shapes = tuple((rows, prod(spec.shape)) for spec in inputs.values())
    counts = {'DMA': 2 * len(fields) + bool(fills), 'Vector': 2 * len(fills)}
    extra = int(bool(fills)) + sum(spans[index][1] for index, _ in fills)
    kernel = _conv.Kernel(name, tuple(inputs), tuple(outputs), 1, counts, (offset + extra) * 4,
                          split if unpack else pack, shapes, tuple(spec.dtype for spec in inputs.values()))
    reads = {port: port for port in inputs}
    writes = {port: port for port in outputs}
    leaf = resident.Leaf(name, model, kernel, reads, writes)
    return resident.Program((leaf,), {**inputs, **outputs}, writes, writes)


def _convert(sim, data, names, packed, result=None, defaults=None):
    from neuron_sim.runtime import device as _device
    from neuron_sim.runtime import resident_plan as resident

    fields = {}
    for name in names:
        shape, dtype = data.fields[name]
        if prod(shape):
            fields[name] = resident.Tensor(shape, _device._physical_dtype(dtype))
    unpack = result is not None
    fills = tuple((index, defaults[name]) for index, name in enumerate(fields)
                  if defaults and defaults.get(name) and name not in EMPTY_STEP)
    key = (__name__, tuple(fields.items()), packed, unpack, fills)
    program = sim._model.cache(key, lambda: _bridge(sim._model, fields, packed, unpack, fills))
    tensors = {name: data.tensors[name].copy() for name in fields}
    tensors['current'] = result.tensors['current'] if unpack else [None] * len(range(0, data.nenv, _device._ROWS))
    specs = {**data.fields, 'current': (packed.shape, packed.dtype)}
    if fills:
        tensors['selected'] = result.tensors['selected']
        specs['selected'] = result.fields['selected']
    view = data.replace(fields=specs, tensors=tensors, workspaces={}, written=set())
    launches = _device._LaunchLog()
    transfers = dict(bytes_in=0, uploads=0)
    _device._resident_launch(program, view, launches, transfers)
    if transfers['uploads']:
        sim._recorder.transfer('in', transfers['bytes_in'], transfers['uploads'])
    for step in program.steps:
        _record(sim, step.kernel, [event for event in launches if event['path'] == step.path])
    return {name: tensors[name] for name in fields} if unpack else tensors['current']


def _record(sim, kernel, launches):
    from neuron_sim.runtime import device as _device

    for event in launches:
        rows = min(_device._ROWS, sim._data.nenv - event['batch'] * _device._ROWS)
        sim._recorder.record(kernel.segment, 'trn', event['seconds'], kernel=kernel.segment, nenv=rows,
                             instructions=kernel.instructions, sbuf_peak=kernel.sbuf_peak)


def _validate_initial(data, initial, names):
    """Refuse an initial state that is not placed like ``data``, before any device access.

    State split across cores is checked core by core: ``initial`` must be split into the same row ranges.
    """
    from neuron_sim.runtime import device as _device

    if not isinstance(initial, _device.DeviceData) or initial.nenv != data.nenv:
        raise ValueError('expected matching resident initial state')
    parts = data.shards or ((0, data),)
    others = initial.shards or ((0, initial),)
    if [(start, part.nenv) for start, part in parts] != [(start, part.nenv) for start, part in others]:
        raise ValueError('expected matching resident initial state')
    handles = set()
    for (_, part), (_, other) in zip(parts, others, strict=True):
        rows = getattr(part, 'batch_rows', _device._ROWS)
        batches = len(range(0, part.nenv, rows))
        for name in names:
            shape, dtype = data.fields[name]
            tensors = other.tensors.get(name, ())
            if other.fields.get(name) != (shape, dtype) or len(tensors) != (batches if prod(shape) else 0):
                raise ValueError(f'{name}: incompatible initial layout')
            for tensor in tensors:
                if tensor is None and name in other.initial:
                    continue
                ref = getattr(tensor, 'tensor_ref', None)
                if (ref is None or tensor.shape != (rows, *shape)
                        or tensor.dtype != _device._physical_dtype(dtype) or id(ref) in handles):
                    raise ValueError(f'{name}: invalid resident initial tensor')
                handles.add(id(ref))


def _scatter_receipt(nenv, ids, result):
    """Spread the receipt of a reset over rows ``ids`` (one row each, in request order) to all ``nenv`` rows.

    Row ``ids[i]`` takes ``result.selected[i]`` and ``result.request_index[i]``; every other row is not
    selected and has request index -1.
    """
    selected = np.zeros(nenv, bool)
    request_index = np.full(nenv, -1, np.intp)
    selected[ids] = result.selected
    request_index[ids] = result.request_index
    return Receipt(selected, request_index)


def _packed_reset(sim, ids, *, initial, keyframe, overrides, history):
    """Reset rows ``ids`` of state that packs several environments per partition or is split across cores.

    The indexed reset programs need one environment per partition on one core, so the selected rows are copied to a
    host batch of ``len(ids)`` rows in request order, reset there by the reference implementation and
    written back in their stored dtype. Fields stored as two uint32 words per uint64 value are joined on
    the way in and split on the way out. The receipt covers every row of the batch.
    """
    from neuron_sim.runtime import device as _device
    from neuron_sim.runtime import loader
    from neuron_sim.io.reset.indexed_reset_step import static as contract

    data = sim._data
    names = tuple(name for name in contract.FIELDS + history if prod(data.fields[name][0]))
    _check_packed_layout(data, names)
    if initial is not None:
        _check_packed_layout(initial, tuple(name for name in contract.STATE if name in names))
    model = sim._model
    count = len(ids)
    host = bind_batch(model, loader.make_data(model, count, np.float32))
    wide = {name for name in names if getattr(host, name).dtype == np.uint64}

    def rows(source, name):
        values = _device.read(source, name, ids, sim._recorder)
        if name in wide:
            values = np.ascontiguousarray(values).view(np.uint64)[..., 0]
        return values

    current = {name: rows(data, name) for name in names}
    host = host.replace(**current)
    start = None
    if initial is not None:
        start = loader.make_data(model, count, np.float32)
        start = start.replace(**{name: rows(initial, name) for name in contract.STATE if name in names})
    result = reset_batch(model, host, None, device='reference', initial=start, keyframe=keyframe,
                         history_fields=history, **overrides)
    for name in names:
        values = getattr(result.data, name)
        if values.tobytes() == current[name].tobytes():
            continue
        if name in wide:
            values = np.ascontiguousarray(values)[..., None].view(np.uint32)
        _device.write(data, name, ids, np.asarray(values, data.fields[name][1]), sim._recorder)
    return _scatter_receipt(data.nenv, ids, result)


def _check_packed_layout(data, names):
    """Refuse fields whose stored batches do not hold ``batch_rows`` rows, before any device access.

    Host reads and writes of a row find its batch by ``batch_rows``; a field stored in batches of another
    size would be read from and written to the wrong rows. A field that spans several partitions per
    environment (``DeviceData.placements``) is refused by name, since some of its layouts keep 128 rows.
    """
    for _, part in data.shards or ((0, data),):
        placements = getattr(part, 'placements', None) or {}
        for name in names:
            if name in placements:
                raise ValueError(f'{name}: stored with {placements[name].partitions} partitions per environment')
            for tensor in part.tensors.get(name, ()):
                if tensor is not None and tuple(tensor.shape)[:1] != (part.batch_rows,):
                    raise ValueError(f'{name}: stored batches do not hold {part.batch_rows} rows')


def _resident_reset(sim, env_ids, *, initial=None, keyframe=None, qpos=None, qvel=None, history_fields=None):
    from neuron_sim.io.reset import reset_pose_publication
    from neuron_sim.render.export import step_pose_export
    from neuron_sim.runtime import device as _device
    from neuron_sim.io.reset.indexed_reset_step import static as contract

    data = sim._data
    ids = sim._env_ids(env_ids)
    if env_ids is not None and not isinstance(env_ids, np.ndarray) and any(
            isinstance(item, (bool, np.bool_)) for item in env_ids):
        raise TypeError('expected integer environment IDs')
    if len(np.unique(ids)) != len(ids):
        raise ValueError('duplicate environment IDs')
    overrides = sim._values(ids, {name: value for name, value in (('qpos', qpos), ('qvel', qvel))
                                  if value is not None})
    if keyframe is not None:
        if initial is not None:
            raise ValueError('conflicting reset sources')
        if isinstance(keyframe, (bool, np.bool_)) or not isinstance(keyframe, Integral):
            raise TypeError('expected integer keyframe')
        if not 0 <= keyframe < sim._model.nkey:
            raise IndexError('keyframe out of range')
    if initial is not None:
        _validate_initial(data, initial, contract.STATE)
    extensions = declarations(sim._model)
    pose = any(isinstance(item, step_pose_export._Export) for item in extensions)
    defaults = {spec.name: spec.zero for item in extensions if not pose for spec in getattr(item, 'state', ())}
    history = () if history_fields is None else tuple(history_fields)
    if isinstance(history_fields, str) or not set(history).issubset(defaults) or len(set(history)) != len(history):
        raise ValueError('invalid history fields')
    if not len(ids):
        return Receipt(np.zeros(data.nenv, bool), np.full(data.nenv, -1, np.intp))
    if getattr(data, 'envs_per_partition', 1) > 1 or getattr(data, 'shards', ()):
        # The indexed reset programs need one core and one environment per partition. Packed state and state
        # split across cores (which holds physics fields only, so never a pose stream) are reset on the host.
        if pose:
            from neuron_sim.errors import UnsupportedSettingError

            raise UnsupportedSettingError('indexed reset with a pose stream needs envs_per_partition 1')
        return _packed_reset(sim, ids, initial=initial, keyframe=keyframe, overrides=overrides, history=history)
    # Fields spread over several partitions per environment (the wide FEM fields) cannot enter the one-partition
    # bridge programs; they are reset after the program, on the selected rows, through the host (_reset_placed).
    placed = _placed(data, history)
    history = tuple(name for name in history if name not in placed)
    layout = tuple((name, *data.fields[name]) for name in history)
    # the reset program (NKI kernels) only here: the host paths above need no toolchain
    from neuron_sim.io.reset import indexed_reset_resident

    plan = indexed_reset_resident.build(sim._model, capacity=max(256, len(ids)), history=layout)
    current = _convert(sim, data, contract.FIELDS + history, plan.inputs['current'])
    if initial is not None:
        initial = _convert(sim, initial, contract.STATE, plan.inputs['initial'])
    bound = indexed_reset_resident.bind(plan, data.nenv, current, ids, initial=initial, keyframe=keyframe, **overrides)
    for name, spec in plan.inputs.items():
        if name != 'current' and not (name == 'initial' and initial is not None):
            sim._recorder.transfer('in', spec.size * len(current), len(current))
    _record(sim, bound.program.steps[0].kernel, bound.run())
    tensors = bound.data.tensors
    values = _convert(sim, data, contract.FIELDS + history, plan.inputs['current'], bound.data, defaults)
    receipt = []
    for name in contract.RECEIPT:
        receipt.append(_device.read_field(bound.data, name).reshape(-1))
        sim._recorder.transfer('out', plan.values[name].size * len(current), len(current))
    staged = copy(sim)
    staged._data = data.replace(tensors={**data.tensors, **values}, written=data.written.union(values))
    if pose:
        reset_pose_publication._resident_publish(staged, tensors['selected'])
    sim._data = staged._data
    selected = receipt[0].astype(bool)
    _reset_placed(sim, placed, np.flatnonzero(selected), defaults)
    return Receipt(selected, receipt[1].astype(np.intp))


def _placed(data, names):
    """The fields of ``names`` that ``data`` stores over several partitions per environment, in order."""
    placements = getattr(data, 'placements', None) or {}
    return tuple(name for name in names if name in placements and placements[name].partitions > 1)


def _reset_placed(sim, names, rows, defaults):
    """Reset placed fields ``names`` on environment ``rows`` to their declared zero, through the host.

    A field spread over P partitions per environment is written as each environment's laid-out rows
    (``runtime.device.write`` lays them out by the field's placement), the value the indexed reset step gives a
    selected row of a history field. The other environments keep their rows.
    """
    from neuron_sim.runtime import device as _device

    data = sim._data
    for name in names:
        shape, dtype = data.fields[name]
        if not prod(shape) or not len(rows):
            continue
        values = np.full((len(rows), *shape), defaults[name], _device._physical_dtype(dtype))
        _device.write(data, name, rows, values, sim._recorder)


def reset_and_step(sim, env_ids=None, *, ctrl=None, **request):
    """Publish reset and one complete public step together, optionally supplying full-batch controls."""
    staged = copy(sim)
    receipt = reset(staged, env_ids, **request)
    if ctrl is not None:
        staged.write(ctrl=ctrl)
    staged.step()
    sim._data = staged._data
    return receipt
