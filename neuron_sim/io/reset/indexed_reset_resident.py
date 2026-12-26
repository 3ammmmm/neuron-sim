"""Standalone indexed reset over resident packed row handles."""

from dataclasses import replace
from numbers import Integral

import nki.language as nl
import numpy as np

from neuron_sim.ops.operator import Operator
from neuron_sim.runtime import conv as _conv, device as _device
from neuron_sim.io.reset.indexed_reset_step import kernel as indexed_reset_step
from neuron_sim.runtime import resident_plan as resident
from neuron_sim.io.reset.indexed_reset_step import static as contract

OPERATOR = Operator(
    name="indexed_reset_resident",
    summary="Standalone indexed reset over resident packed row handles.",
    reference=(),
    kernel=("build", "BINDING", "bind"),
    static=(),
    host=(),
    device_entry=None,
    status="chip",
    internal=True,
    pattern="resident",
)

BINDING = contract.BINDING
_INPUTS = ('current', 'rows', 'requests', 'initial', 'options', 'overrides')
_OUTPUTS = ('result', *contract.RECEIPT)


def build(model, G=1, *, capacity=256, history=()):
    """Declare a typed packed subplan. History uses the indexed reset step's (name, tail, dtype) triples."""
    history = tuple(history)
    for name, _, dtype in history:
        if name in contract.EMPTY_STEP and np.dtype(dtype).kind != 'i':
            raise TypeError('step IDs must be signed')
    kernel = indexed_reset_step.build(model, G, capacity=capacity, history=history)
    kernel = replace(kernel, input_names=_INPUTS, output_names=_OUTPUTS)
    inputs = {name: resident.Tensor(shape[1:], np.int32)
              for name, shape in zip(_INPUTS, kernel.shapes, strict=True)}
    values = dict(result=inputs['current'], selected=inputs['rows'], request_index=inputs['rows'])
    stage = resident.Stage(BINDING.segment, kernel, {name: name for name in inputs},
                           {name: name for name in values}, model, {**inputs, **values})
    return resident.Plan(inputs, values, (stage,), dict(current='result', selected='selected',
                                                        request_index='request_index'))


def _program(plan):
    """Lower the auxiliary root directly: these ports are not public layout fields."""
    stage, = plan.steps
    specs = {**plan.inputs, **plan.values}
    leaf = resident._leaf(stage, stage.model, stage.name, stage.inputs, stage.outputs, specs)
    return resident.Program((leaf,), specs, {name: name for name in plan.values}, plan.outputs)


def bind(plan, nenv, current, env_ids=None, *, initial=None, keyframe=None, qpos=None, qvel=None):
    """Bind one request stream; current and initial are sequences of resident handles.

    After run(), bound.data.tensors holds current, selected and request_index by
    batch. Pass the committed current handles to the next transaction. The caller
    owns the packed layout and must use the same model and history order.
    """
    program = _program(plan)
    kernel = program.steps[0].kernel
    model = kernel.model
    if type(nenv) is not int or not 0 <= nenv <= 2**31:
        raise ValueError('expected a nonnegative batch with int32 row IDs')
    starts = range(0, nenv, nl.tile_size.pmax)
    if len(current) != len(starts) or initial is not None and len(initial) != len(starts):
        raise ValueError('expected one resident handle per batch')
    capacity = kernel.shapes[2][-1]
    if env_ids is None and nenv > capacity:
        raise _conv.CapacityError('request count exceeds reset capacity')
    ids = np.arange(nenv) if env_ids is None else np.asarray(env_ids)
    if ids.ndim != 1 or (ids.size and ids.dtype.kind not in 'iu') or (
            env_ids is not None and not isinstance(env_ids, np.ndarray)
            and any(isinstance(item, (bool, np.bool_)) for item in env_ids)):
        raise ValueError('expected one-dimensional integer IDs')
    if (ids < 0).any() or (ids >= nenv).any():
        raise IndexError('environment ID outside batch')
    if len(ids) > capacity:
        raise _conv.CapacityError('request count exceeds reset capacity')
    if keyframe is not None:
        if initial is not None:
            raise ValueError('conflicting reset sources')
        if isinstance(keyframe, (bool, np.bool_)) or not isinstance(keyframe, Integral):
            raise TypeError('expected integer keyframe')
        if not 0 <= keyframe < model.nkey:
            raise IndexError('keyframe out of range')

    requests = np.full((2, capacity), -1, np.int32)
    requests[0, :len(ids)] = ids
    requests[1] = np.arange(capacity)
    options = np.array([-1 if keyframe is None else keyframe, initial is not None,
                        qpos is not None, qvel is not None], np.int32)
    overrides = np.zeros(kernel.shapes[-1][-2:], np.int32)
    for value, start, width in ((qpos, 0, model.nq), (qvel, model.nq, model.nv)):
        if value is not None:
            if not isinstance(value, np.ndarray) or value.dtype != np.float32:
                raise TypeError('expected float32 override array')
            if value.shape != (len(ids), width):
                raise ValueError('expected one override per request')
            overrides[start:start + width, :len(ids)] = value.view(np.int32).T

    fields = {name: (spec.shape, spec.dtype) for name, spec in plan.inputs.items()}
    fields.update({name: fields['rows'] for name in contract.RECEIPT})
    tensors = {name: [] for name in fields}
    tensors['current'] = list(current)
    for batch, start in enumerate(starts):
        rows = np.arange(start, start + nl.tile_size.pmax)
        rows[rows >= nenv] = -2
        controls = dict(rows=rows.reshape(kernel.shapes[1]), requests=requests,
                        options=options, overrides=overrides)
        if initial is None:
            controls['initial'] = np.int32(0)
        else:
            tensors['initial'].append(initial[batch])
        for name, value in controls.items():
            block = np.broadcast_to(value, (nl.tile_size.pmax, *fields[name][0]))
            tensors[name].append(_device._upload_batch(block, name, None))
        for name in contract.RECEIPT:
            tensors[name].append(None)
    return resident.Bound(program, _device.DeviceData(nenv, np.float32, fields, tensors, {}))
