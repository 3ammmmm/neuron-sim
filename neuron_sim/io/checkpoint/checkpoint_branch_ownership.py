"""Independent Sim branches from the existing integration checkpoint format."""

from copy import copy

import numpy as np
from numpy.lib.array_utils import byte_bounds

from neuron_sim.ops.operator import Operator
from neuron_sim.runtime import launcher, layout, loader, plan
from neuron_sim.runtime.accounting import Recorder
from neuron_sim.runtime.render_chain import RenderChain
from neuron_sim.io.checkpoint.checkpoint_step_extension import _render_inputs, identity_fields, restore_state

OPERATOR = Operator(
    name="checkpoint_branch_ownership",
    summary="Restores independent Sim branches from one checkpoint and rejects shared Data storage.",
    reference=(),
    kernel=(),
    static=(),
    host=("check_branch_ownership", "restore_branch", "restore_branches"),
    device_entry=None,
    status="chip",
    internal=False,
)


def _owner(array):
    while True:
        base = array.obj if isinstance(array, memoryview) else getattr(array, 'base', None)
        if base is None:
            return array
        array = base


def _buffers(sim):
    model, data = sim._model, sim._data
    specs = layout.table(model)
    for item in plan.declarations(model):
        # Step extension state and render chain inputs are per-Sim writable storage; a render chain has no
        # state of its own.
        declared = item.inputs if isinstance(item, RenderChain) else item.state
        specs.update((spec.name, spec) for spec in declared)
    kinds = {'real': data.dtype, 'int': np.int32, 'bool': np.bool_, 'uint32': np.uint32, 'uint64': np.uint64}
    for name, spec in specs.items():
        value = getattr(data, name, None)
        shape = (data.nenv, *layout.field_shapes(spec, model)[0])
        if not isinstance(value, np.ndarray) or value.shape != shape or value.dtype != kinds[spec.kind]:
            raise ValueError(f'missing or incompatible field: {name}')
        if not value.flags.writeable:
            if layout._constant(value):
                # A read-only broadcast of one row (a large field loader.make_data has not filled yet) is never
                # written in place: a writer replaces it with its own array first, so nothing is shared through it.
                continue
            raise ValueError(f'read-only branch field: {name}')
        yield name, value


def _resident_owners(data):
    yield id(data)
    for slots in data.tensors.values():
        yield id(slots)
        for tensor in slots:
            if tensor is not None:
                yield id(tensor.tensor_ref)
    for tensor in data.spare.values():
        if hasattr(tensor, 'tensor_ref'):
            yield id(tensor.tensor_ref)
    for _, shard in data.shards:
        yield from _resident_owners(shard)


def check_branch_ownership(left, right):
    """Reject shared Data storage, including disjoint views and cross-field aliases.

    The model, declarations and field names are shared metadata. All Data fields
    are potential write targets, including reset workspaces and extension state.
    Check live buffers, not the detached snapshots returned by Sim.read.
    """
    if left._recorder is right._recorder:
        raise ValueError('shared recorder')
    if left._device == right._device == 'trn':
        if set(_resident_owners(left._data)).intersection(_resident_owners(right._data)):
            raise ValueError('shared resident storage')
        return
    owners = {}
    spans = []
    for label, branch in (('left', left), ('right', right)):
        for name, value in _buffers(branch):
            field = f'{label}.{name}'
            owner = id(_owner(value))
            if owner in owners:
                raise ValueError(f'shared storage: {owners[owner]} and {field}')
            owners[owner] = field
            if value.size:
                spans.append((*byte_bounds(value), field))
    spans.sort()
    for previous, current in zip(spans, spans[1:], strict=False):
        if previous[1] > current[0]:
            raise ValueError(f'overlapping storage: {previous[2]} and {current[2]}')


def _own_containers(value):
    """A copy of a set, dict or list held in ``DeviceData.spare``; any other value (a tuple, a tensor) as it is."""
    return type(value)(value) if type(value) in (set, dict, list) else value


def _empty_resident(data, recorder):
    """A copy of an empty trainium batch (no rows) with its own containers.

    A restore writes no row of an empty batch, so the branch would otherwise keep the template's Data object
    and share its mutable containers (the reset table, the written set). An empty batch holds no tensor, so
    copying the containers is enough. Workspace slots (spare entries that are tensors) are left out: a launch
    allocates them again when they are missing.
    """
    return data.replace(
        fields=dict(data.fields), placements=dict(data.placements),
        tensors={name: list(slots) for name, slots in data.tensors.items()},
        spare={key: _own_containers(value) for key, value in data.spare.items() if not hasattr(value, 'tensor_ref')},
        written=set(data.written), initial=dict(data.initial), workspaces={},
        shards=tuple((start, _empty_resident(shard, recorder)) for start, shard in data.shards), recorder=recorder,
    )


def _branch(template, path, env_ids):
    """One full batch restored from ``path`` into a shallow copy of ``template`` with its own Data and recorder."""
    branch = copy(template)
    branch._recorder = Recorder()
    if template._device == 'trn' and not template._data.nenv:
        branch._data = _empty_resident(template._data, branch._recorder)
    if template._device != 'trn':
        # The constraint row keys are not saved and no step writes them: rows the restore leaves out keep
        # their reset value, as Sim.reset gives it.
        fresh = template._with_row_keys(
            loader.make_data(template._model, template._data.nenv, template._data.dtype),
            np.arange(template._data.nenv))
        # Render-chain inputs (raster_uv with texture) are not saved state: the branch starts with copies of
        # the template's.
        inputs, _ = _render_inputs(template)
        # The environment identities of topic state (cloth and FEM env_id) are the template's: a restore
        # keeps the destination rows' own (checkpoint_step_extension.identity_fields).
        identities = {name: getattr(template._data, name).copy() for name in identity_fields(template)}
        branch._data = launcher.bind_batch(template._model, fresh, **inputs, **identities)
    restore_state(branch, path, env_ids=env_ids)
    return branch


def restore_branch(template, path, *, env_ids=None):
    """One independent branch restored from ``path`` in target ID order; the template is unchanged.

    The branch shares the model and the Sim-level attributes of the template
    (a shallow copy) but owns all of its Data storage and its recorder:
    check_branch_ownership(template, branch) passes. Configure the template
    with the target device, precision, batch size and extensions.
    """
    try:
        branch = _branch(template, path, env_ids)
        check_branch_ownership(template, branch)
        return branch
    finally:
        launcher.set_recorder(template._recorder)


def restore_branches(template, path, *, env_ids=None):
    """Restore two full batches in target ID order without changing template.

    Configure the template with the target device, precision, batch size and
    extensions. Keep the checkpoint file stable for the duration of both reads.
    """
    try:
        left, right = _branch(template, path, env_ids), _branch(template, path, env_ids)
        check_branch_ownership(left, right)
        return left, right
    finally:
        launcher.set_recorder(template._recorder)
