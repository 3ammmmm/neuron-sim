"""Opt-in post-integration publication for Sim. Use write() for versioned edits."""

from copy import copy
from dataclasses import dataclass, replace
from functools import cached_property
from hashlib import sha256
from math import prod
from time import perf_counter

import numpy as np

from neuron_sim import ops
from neuron_sim.ops.operator import Operator
from neuron_sim.runtime import launcher, layout, plan, step_extension
from neuron_sim.rigid.core.com_pos import static as com_pos
from neuron_sim.rigid.core.com_vel import static as com_vel
from neuron_sim.contact.core.contact_assemble import static as contact_assemble
from neuron_sim.rigid.core.kinematics import static as kinematics
from neuron_sim.io.state.batch_view_step.static import BINDING as VIEW
from neuron_sim.io.state.batch_view_step.static import BODY_FIELDS, CONTACT_FIELDS
from neuron_sim.types import Binding, make_data_class

OPERATOR = Operator(
    name="step_batch_views",
    summary="Step extension that publishes versioned batch views after integration and on every edit.",
    reference=(),
    kernel=(),
    static=(),
    host=("BINDING", "declare", "declared", "scope", "run", "build", "device_extensions", "enable", "publish", "reset",
          "write", "snapshot"),
    device_entry=None,
    status="chip",
    internal=True,
    pattern="host",
)

_REFRESH = (kinematics.BINDING, com_pos.BINDING, com_vel.BINDING, contact_assemble.BINDING)
_INPUTS = tuple(dict.fromkeys((*VIEW.reads, *(name for part in _REFRESH for name in part.reads + part.writes))))
_OUTPUTS = ('view_values', 'view_header')
_UNSET = object()
BINDING = Binding('step_batch_views', _INPUTS + _OUTPUTS, _OUTPUTS)
_State = make_data_class(VIEW.reads)
_IDS = CONTACT_FIELDS[:2]
_REAL = tuple(name for name in VIEW.reads if name not in _IDS)


def _matrix(data, names):
    return np.concatenate([getattr(data, name).reshape(data.nenv, prod(getattr(data, name).shape[1:]))
                           for name in names], axis=1)


def _snapshot(model, data, device):
    size = data.nenv
    padding = max(128, (size + 127) // 128 * 128) - size
    values, header = (np.pad(array, ((0, padding), (0, 0))) for array in (data.view_values, data.view_header))
    fields = {}
    for source, names, start in ((values, _REAL, 0), (header, _IDS, 10)):
        for name in names:
            shape = getattr(data, name).shape
            end = start + prod(shape[1:])
            fields[name] = source[:size, start:end].reshape(shape)
            start = end
    state = _State(size, data.dtype, **fields)
    if device == 'sim':
        from neuron_sim.io.state.batch_view_step import kernel as impl

        metadata = impl._metadata(header[:size])
        result = impl.StateSnapshot(model, state, **metadata, _values=values, _header=header, _launch=impl._launch)
    else:
        from neuron_sim.io.state.batch_view_step import reference as impl

        tags = header[:size, :8].astype('<u2').view('<i8')
        metadata = dict(generation=tags[:, 0], frame=tags[:, 1], ready=header[:size, 8].astype(bool),
                        committed=header[:size, 9].astype(bool))
        result = impl.StateSnapshot(model, state, **metadata)
    for array in (values, header, *fields.values(), *metadata.values()):
        array.flags.writeable = False
    return result


def _com_pass(items):
    """The item of ``items`` that replaces the centre-of-mass pass (randomized body mass, centre of mass or
    inertia, ``ns.rigid.Options(body_override=...)``), or None."""
    return next((item for item in items if isinstance(item, plan.StepExtension) and item.phase == 'replace_com_pos'),
                None)


@dataclass(frozen=True)
class _Views:
    """The batch views of a step that replaces the centre-of-mass pass.

    ``BINDING`` also reads the body records of that pass, so the refresh after each step uses them in place of
    the model's ``body_mass``, ``body_ipos`` and ``body_inertia``, as the step does.
    """

    BINDING: Binding

    def run(self, model, data):
        return _publish(model, data, 'reference')

    def build(self, model, G=1):
        return build(model, G)


def declare(items):
    """The binding of the batch views of a step that declares ``items``; registers its segment.

    Without a centre-of-mass pass among ``items`` this is :data:`BINDING`. With one, the binding has its own
    segment and also reads the body records that pass reads, so the views refresh ``cvel`` (and the contact
    rows) with the same centres of mass as the step.

    Raises
    ------
    UnsupportedSettingError
        The centre-of-mass pass stores a body record port under another batch field name (also a
        NotImplementedError).
    """
    item = _com_pass(items)
    if item is None:
        this = ops.own_module(__name__)
        for role in ('reference', 'kernel'):
            if ops.provide(BINDING.segment, role, this) is not this:
                raise RuntimeError(f'conflicting batch view adapter: {ops.label(BINDING.segment, role)}')
        return BINDING
    extra = tuple(port for port in item.binding.reads if port not in _INPUTS)
    renamed = sorted(port for port, _ in item.stored_as if port in extra)
    if renamed:
        from neuron_sim.errors import UnsupportedSettingError

        raise UnsupportedSettingError(f'batch views: the centre-of-mass pass {item.binding.segment!r} stores '
                                      f'{", ".join(renamed)} under another field name; the views read them by '
                                      'their port names')
    binding = Binding(f'{BINDING.segment}_{item.binding.segment}', _INPUTS + extra + _OUTPUTS, _OUTPUTS)
    adapter = _Views(binding)
    for role in ('reference', 'kernel'):
        if ops.provide(binding.segment, role, adapter) != adapter:
            raise RuntimeError(f'conflicting batch view adapter: {ops.label(binding.segment, role)}')
    return binding


def declared(model):
    """The binding of the batch views ``model`` declares on the host, or None."""
    prefix = BINDING.segment + '_'
    return next((item.binding for item in plan.declarations(model) if isinstance(item, plan.StepExtension)
                 and (item.binding == BINDING or (item.binding.segment.startswith(prefix)
                                                  and item.binding.writes == _OUTPUTS))), None)


def scope(model, items):
    """``model`` declaring the centre-of-mass pass of ``items`` and the items that declare its body records.

    The resident view stages are built against it before ``Sim.attach`` declares every item, so they run that
    pass, with its records, in place of ``com_pos``. ``model`` itself when ``items`` has no such pass.
    """
    item = _com_pass(items)
    if item is None:
        return model
    reads = {plan.batch_field(item, port) for port in item.binding.reads}
    needed = tuple(other for other in items if isinstance(other, plan.StepExtension)
                   and (other is item or any(spec.name in reads for spec in other.state)))
    return step_extension.with_extensions(model, *needed)


def _refresh_parts(model):
    collision = any(step.group == 'collision' for step in plan.build_plan(model).steps)
    item = _com_pass(plan.declarations(model))
    parts = _REFRESH if item is None else tuple(item.binding if part == com_pos.BINDING else part
                                                for part in _REFRESH)
    return parts if collision else parts[:-1]


def _publish(model, data, device, *, launch=None, **versions):
    previous = _snapshot(model, data, device)
    if 'frame' not in versions:
        if np.any(previous.frame == np.iinfo(np.int64).max):
            raise OverflowError('batch view frame exhausted')
        versions['frame'] = previous.frame + 1
    versions.setdefault('generation', previous.generation)
    versions.setdefault('ready', np.ones(data.nenv, bool))
    refreshed = data
    for part in model.cache((__name__, 'refresh'), lambda: _refresh_parts(model)):
        refreshed = launcher.run_segment(model, refreshed, part.segment, device=device)
    if device == 'sim':
        from neuron_sim.io.state.batch_view_step.kernel import batch_view_step

        if launch is not None:
            versions['launch'] = launch
        result = batch_view_step(model, refreshed, nenv=data.nenv, previous=previous, **versions)
        return data.replace(view_values=result._values[:data.nenv], view_header=result._header[:data.nenv])

    from neuron_sim.io.state.batch_view_step.reference import batch_view_step

    result = batch_view_step(model, refreshed, nenv=data.nenv, previous=previous, **versions)
    header = data.view_header.copy()
    header[:, :8] = np.stack((result.generation, result.frame), axis=1).astype('<i8').view('<u2')
    header[:, 8] = result.ready
    header[:, 9] = result.committed
    if data.contact_cand.shape[1]:
        header[:, 10:] = _matrix(result.data, _IDS)
    return data.replace(view_values=_matrix(result.data, _REAL), view_header=header)


def run(model, data):
    return _publish(model, data, 'reference')


def build(model, G=1):
    from neuron_sim.runtime import conv as _conv

    if G != 1:
        raise ValueError('batch views require G=1')
    return _conv.LocalPlan(lambda data, launch: _publish(model, data, 'sim', launch=launch))


def _clock(columns, overrides=()):
    import nki
    import nki.isa as nisa
    import nki.language as nl

    from neuron_sim.runtime import conv as _conv
    from neuron_sim.io.state.batch_view_step.kernel import _execute, _vector

    context = _conv.Context(1)
    history = context.temp(1, columns, nl.int32)
    supplied = context.temp(1, 9, nl.int32) if overrides else None
    tags = context.temp(1, 9, nl.int32)
    versions = context.temp(len(VIEW.reads), 8, nl.int32)
    context.issue('copy', tags.cols(0, 4), history.cols(0, 4))
    context.issue('fill', tags.cols(8), tags.cols(8), 1)
    carry = tags.cols(8)
    for digit in range(4, 8):
        total = context.binary('add', history.cols(digit), carry)
        if digit < 7:
            carry = context.binary('ge', total, 65536)
            context.issue('sub', tags.cols(digit), total, context.binary('scale', carry, 65536.))
        else:
            context.issue('copy', tags.cols(digit), total)
    for name, start, width in (('generation', 0, 4), ('frame', 4, 4), ('ready', 8, 1)):
        if name in overrides:
            context.issue('copy', tags.cols(start, width), supplied.cols(start, width))
    _vector(context, 'expand', versions, tags.cols(0, 8))
    shapes, types, ops = tuple(context.shapes), tuple(context.dtypes), tuple(context.ops)
    targets = tags.slot, versions.slot
    names = ('view_header', 'override') if overrides else ('view_header',)
    context.instructions['DMA'] = len(names) + 2

    @nki.jit
    def kernel(header, override=None):
        tiles = [nl.ndarray(shapes[index], types[index], buffer=nl.sbuf) for index in range(len(shapes))]
        nisa.dma_copy(dst=tiles[0], src=header)
        if override is not None:
            nisa.dma_copy(dst=tiles[1], src=override)
        _execute(tiles, ops)
        result = [nl.ndarray(shapes[index], nl.int32, buffer=nl.shared_hbm) for index in targets]
        for index in range(2):
            nisa.dma_copy(dst=result[index], src=tiles[targets[index]])
        return tuple(result)

    return _conv.Kernel('view_clock', names, ('tags', 'versions'), 1, context.instructions, context.slot_bytes,
                        kernel, shapes[:len(names)], (np.int32,) * len(names), names, ('tags', 'versions'))


@dataclass(frozen=True)
class _Stage:
    BINDING: Binding

    def build(self, model, G=1):
        if G != 1:
            raise ValueError('batch views require G=1')
        return _stages(model)[1][self.BINDING.segment]


def _stages(model):
    return model.cache((__name__, 'stages'), lambda: _build_stages(model))


def _build_stages(model):
    from neuron_sim.runtime import conv as _conv
    from neuron_sim.io.state import batch_views_resident

    fields = layout.table(model)
    resident = batch_views_resident.build(model, nenv=1)
    pack, commit = resident.publication.steps
    width, columns, count = (shape[-1] for shape in commit.kernel.shapes[:3])
    extensions, kernels, aliases = [], [], {}

    def stage(kernel, inputs, outputs, specs):
        suffix = sha256(repr((inputs, outputs)).encode()).hexdigest()[:12]
        segment = f'views_{kernel.segment}_{suffix}'
        binding = Binding(segment, inputs, outputs)
        module = _Stage(binding)
        if ops.provide(segment, 'kernel', module) != module:
            raise RuntimeError(f'conflicting resident adapter: {segment}')
        extensions.append(plan.StepExtension(binding, 'advance', tuple(specs)))
        kernels.append(replace(kernel, segment=segment, reads=inputs, writes=outputs,
                               input_names=inputs, output_names=outputs))

    def private(name, shape, kind='real'):
        return layout.FieldSpec(name, shape, kind, 'advance', name)

    for part in _refresh_parts(model):
        if part == contact_assemble.BINDING:
            from neuron_sim.runtime import resident_plan as _resident_plan
            from neuron_sim.contact.core.contact_assemble import kernel as assembly

            program = _resident_plan.build(model, assembly.build_resident(model))
            for leaf in program.steps:
                kernel = leaf.kernel
                inputs = tuple(aliases.get(leaf.inputs[name], leaf.inputs[name]) for name in kernel.input_names)
                values = tuple(leaf.outputs[name] for name in kernel.output_names)
                outputs = tuple('view_' + value for value in values)
                aliases.update(zip(values, outputs, strict=True))
                stage(replace(kernel, segment=kernel.segment.replace('+', '_')), inputs, outputs,
                      (private(aliases[value], program.specs[value].shape, fields[name].kind)
                       for name, value in zip(kernel.output_names, values, strict=True)))
            aliases.update({name: aliases[value] for name, value in program.commits.items()})
            continue
        # A declared centre-of-mass pass (randomized or overridden body records) runs its own code.
        kernel = (launcher._implementation(model, part.segment) or ops.locate(part.segment, 'kernel')).build(model, G=1)
        if not isinstance(kernel, _conv.Kernel):
            raise launcher.MissingSegment(f'{part.segment}: resident view refresh required')
        inputs = tuple(aliases.get(name, name) for name in kernel.input_names)
        # That pass also writes xipos, which kinematics wrote before it: its copy gets a field of its own.
        taken = set(aliases.values())
        outputs = tuple(f'view_{part.segment}_{name}' if 'view_' + name in taken else 'view_' + name
                        for name in kernel.output_names)
        aliases.update(zip(kernel.output_names, outputs, strict=True))
        stage(kernel, inputs, outputs, (private(aliases[name], layout.field_shapes(fields[name], model)[0],
                                                fields[name].kind)
                                        for name in kernel.output_names))
    stage(_clock(columns), ('view_header',), ('view_tags', 'view_versions'),
          (private('view_tags', (9,), 'int'), private('view_versions', (len(VIEW.reads), 8), 'int')))
    stage(pack.kernel, tuple(aliases.get(name, name) for name in pack.kernel.input_names),
          ('view_candidate', 'view_ids'), (private('view_candidate', (width,)), private('view_ids', (count,), 'int')))
    stage(commit.kernel, ('view_candidate', 'view_header', 'view_ids', 'view_tags', 'view_versions', 'view_values'),
          _OUTPUTS, (private('view_values', (width,)), private('view_header', (columns,), 'int')))
    return tuple(extensions), {kernel.segment: kernel for kernel in kernels}, (kernels[:-3], aliases), columns


def device_extensions(model, nenv):
    """Declare the resident advance stages and unpublished reset state for step_extension.enable."""
    extensions, _, _, columns = _stages(model)
    return extensions, dict(view_header=_initial_header(nenv, columns))


def _enable_device(sim):
    extensions, initial = device_extensions(sim._model, sim._data.nenv)
    stages = _stages(sim._model)
    step_extension.enable(sim, *extensions, **initial)
    sim._model.cache((__name__, 'stages'), lambda: stages)
    sim._model.cache((__name__, 'refresh'), lambda: stages[2])


def _initial_header(size, columns):
    header = np.zeros((size, columns), np.int32)
    header[:, 4:7] = 65535
    header[:, 7] = -1
    header[:, 10:] = -1
    return header


def enable(sim):
    """Register this dual-entry adapter under the two dispatch names."""
    if sim._device == 'trn':
        candidate = copy(sim)
        _enable_device(candidate)
        publish(candidate)
        sim._model, sim._data = candidate._model, candidate._data
        return
    this = ops.own_module(__name__)
    for role in ('reference', 'kernel'):
        if ops.provide(BINDING.segment, role, this) is not this:
            raise RuntimeError(f'conflicting batch view adapter: {ops.label(BINDING.segment, role)}')
    data = sim._data
    width = sum(prod(getattr(data, name).shape[1:]) for name in _REAL)
    columns = 10 + max(1, 3 * data.contact_cand.shape[1])
    specs = (layout.FieldSpec('view_values', (width,), 'real', 'advance', 'view_values'),
             layout.FieldSpec('view_header', (columns,), 'int', 'advance', 'view_header'))
    candidate = copy(sim)
    step_extension.enable(candidate, plan.StepExtension(BINDING, 'advance', specs),
                          view_header=_initial_header(data.nenv, columns))
    publish(candidate)
    sim._model, sim._data = candidate._model, candidate._data


def _check(sim):
    if sim._device == 'trn' and (__name__, 'refresh') in sim._model._tables:
        return
    if declared(sim._model) is None:
        raise ValueError('batch views not enabled')


@dataclass(frozen=True)
class _Launch:
    model: object
    recorder: object

    def upload(self, array, name):
        from neuron_sim.sim import Sim

        return Sim._buffers(self.recorder).write(array=array, name=name)

    def download(self, tensor):
        from neuron_sim.sim import Sim

        array = Sim._buffers(self.recorder).read(tensor)
        return array.reshape(array.shape[0], -1)

    def __call__(self, kernel, *args):
        handles = [self.upload(value, name) if isinstance(value, np.ndarray) else value
                   for name, value in zip(kernel.input_names, args, strict=True)]
        return self._execute(kernel, handles)

    def _execute(self, kernel, handles):
        from neuron_sim.runtime import device as _device

        runtime, session = _device._runtime()
        executable, sources, targets = self.model.cache((__name__, kernel.build_key), lambda: _device._compile(kernel))
        ports = dict(zip(kernel.input_names, handles, strict=True))
        inputs = {key: ports[name].tensor_ref for key, name in sources.items()}
        outputs = {}
        for key, name in targets.items():
            info = executable.output_tensors_info[key]
            ref = session.allocate_tensor(size=info.size, core_id=_device._CORE, name=name)
            shape = (info.shape[0], prod(info.shape[1:]))
            outputs[name] = runtime.NrtpyTensor(ref, shape, np.dtype(info.dtype), name)
        start = perf_counter()
        session.execute(executable.model_ref, inputs, {key: outputs[name].tensor_ref for key, name in targets.items()})
        self.recorder.record(kernel.segment, 'trn', perf_counter() - start, instructions=kernel.instructions,
                             sbuf_peak=kernel.sbuf_peak)
        return tuple(outputs[name] for name in kernel.output_names)


def _current(sim):
    from neuron_sim.io.state import batch_views_resident

    resident = batch_views_resident.build(sim._model, nenv=sim._data.nenv)
    pairs = zip(*(sim._data.tensors[name] for name in _OUTPUTS), strict=True)
    return batch_views_resident.Publication(resident, tuple(pairs))


def _version_ports(sim, launch, options):
    from neuron_sim.io.state.view_snapshot_publish.kernel import _words

    data = sim._data
    size = data.nenv
    columns, = data.fields['view_header'][0]
    explicit = options.pop('field_versions', None)
    overrides = tuple(options)
    clock = sim._model.cache((__name__, 'clock', overrides), lambda: _clock(columns, overrides))

    def words(value):
        vector = np.asarray(value)
        if vector.shape != (size,) or vector.dtype.kind != 'i':
            raise ValueError('expected signed version vector')
        return _words(vector)

    def batches(array, name):
        rows = np.arange((size + 127) // 128 * 128)
        rows[size:] = 0
        return [launch.upload(array[indices], name) for indices in rows.reshape(-1, 128)]

    inputs = [(header,) for header in data.tensors['view_header']]
    if overrides:
        supplied = np.zeros((size, 9), np.int32)
        if 'generation' in options:
            supplied[:, :4] = words(options['generation'])
            if np.any(supplied[:, 3] < 0):
                raise ValueError('invalid generation')
        if 'frame' in options:
            supplied[:, 4:8] = words(options['frame'])
        if 'ready' in options:
            ready = np.asarray(options['ready'])
            if ready.shape != (size,) or ready.dtype != bool:
                raise ValueError('invalid readiness')
            supplied[:, 8] = ready
        inputs = zip(data.tensors['view_header'], batches(supplied, 'override'), strict=True)
    tags, versions = zip(*(launch(clock, *ports) for ports in inputs), strict=True)
    if explicit is not None:
        if explicit.keys() != set(VIEW.reads):
            raise ValueError('expected one version per field')
        stamps = [np.column_stack((words(epoch), words(frame))) for epoch, frame in
                  (explicit[name] for name in VIEW.reads)]
        versions = batches(np.stack(stamps, axis=1), 'versions')
    return dict(tags=tags, versions=versions)


def _publish_device(sim, options):
    previous = _current(sim)
    launch = _Launch(sim._model, sim._recorder)
    fields = _version_ports(sim, launch, options)
    refresh, aliases = sim._model._tables[__name__, 'refresh']
    private = {name: [None] * previous.plan.batches for name in aliases.values()}
    scratch = sim._data.replace(tensors=sim._data.tensors | private, written=set(), spare={})
    launcher.set_recorder(sim._recorder)
    for kernel in refresh:
        launcher.run_segment(sim._model, scratch, kernel.segment, device='trn')
    for name in previous.plan.publication.steps[0].kernel.input_names:
        fields[name] = scratch.tensors[aliases.get(name, name)]
    result = previous.plan.publish(fields, previous, launch)
    updated = dict(zip(_OUTPUTS, map(list, zip(*result.batches, strict=True)), strict=True))
    sim._data = sim._data.replace(tensors=sim._data.tensors | updated, written=sim._data.written.union(_OUTPUTS))


def _copy_fields(sim, fields):
    data = sim._data
    tensors = data.tensors.copy()
    for name in fields:
        target = 'view_copy_' + name
        tensors[target] = [None] * len(tensors[name])
        tensors[name] = tensors[name].copy()
        scratch = data.replace(fields=data.fields | {target: data.fields[name]}, tensors=tensors,
                               written=set(), spare={})
        move = plan.Step('copy', f'{target} <- {name}', 'integrate', 'advance')
        launcher.run_segment(sim._model, scratch, move, device='trn')
        tensors[name] = tensors.pop(target)
    return data.replace(tensors=tensors, written=data.written.copy())


def publish(sim, *, frame=None, generation=None, ready=None, field_versions=None):
    """Publish a stable external edit, optionally with explicit batch-view version ports."""
    _check(sim)
    versions = dict(frame=frame, generation=generation, ready=ready, field_versions=field_versions)
    if sim._device == 'trn':
        _publish_device(sim, {name: value for name, value in versions.items() if value is not None})
    elif any(value is not None for value in versions.values()):
        sim._data = _publish(sim._model, sim._data, sim._device,
                             **{name: value for name, value in versions.items() if value is not None})
    else:
        sim._data = launcher.run_segment(sim._model, sim._data, declared(sim._model).segment, device=sim._device)


def reset(sim, env_ids=None, **overrides):
    """Reset live rows without discarding their last publication before the next commit.

    ``Sim.reset`` restores every declared field; the publication (view_values, view_header) is kept.
    """
    _check(sim)
    if sim._device != 'trn':
        ids = sim._env_ids(env_ids)
        kept = {name: getattr(sim._data, name)[ids].copy() for name in _OUTPUTS}
        sim.reset(env_ids=ids, **overrides)
        for name, value in kept.items():
            getattr(sim._data, name)[ids] = value
        return
    data = sim._data
    defaults = {name: value for name, value in data.spare['reset'].items() if name not in _OUTPUTS}
    staged = data.replace(spare=data.spare | {'reset': defaults})
    live = copy(sim)
    live._data = staged
    live.reset(env_ids=env_ids, **overrides)
    # The device rows were written in place. Carry back what Sim.reset rebound on the copy (the reset
    # counts, and on any path that rebinds them, the episode records and the data), with the full set of
    # reset defaults put back.
    for name, value in vars(live).items():
        if name != '_data' and vars(sim).get(name, _UNSET) is not value:
            setattr(sim, name, value)
    if live._data is not staged:
        sim._data = live._data.replace(spare=live._data.spare | {'reset': data.spare['reset']})


def write(sim, env_ids=None, **fields):
    """Commit a public Sim.write and its refreshed publication together."""
    _check(sim)
    candidate = copy(sim)
    if sim._device == 'trn':
        launcher.set_recorder(sim._recorder)
        sim._values(sim._env_ids(env_ids), fields)
        candidate._data = _copy_fields(sim, fields)
    else:
        candidate._data = sim._data.replace(**{name: getattr(sim._data, name).copy() for name in fields
                                              if name in sim._fields})
    candidate.write(env_ids=env_ids, **fields)
    publish(candidate)
    sim._data = candidate._data


@dataclass(frozen=True)
class _DeviceSnapshot:
    saved: object
    launch: _Launch

    @property
    def model(self):
        return self.saved.plan.model

    @cached_property
    def _header(self):
        header = self.launch.download(self.saved.header)[:self.saved.plan.nenv]
        header.flags.writeable = False
        return header

    @cached_property
    def _metadata(self):
        from neuron_sim.io.state.batch_view_step import kernel as impl

        metadata = impl._metadata(self._header)
        for array in metadata.values():
            array.flags.writeable = False
        return metadata

    generation = property(lambda self: self._metadata['generation'])
    frame = property(lambda self: self._metadata['frame'])
    ready = property(lambda self: self._metadata['ready'])
    committed = property(lambda self: self._metadata['committed'])

    @cached_property
    def data(self):
        from neuron_sim.io.state.batch_view_step import kernel as impl

        resident = self.saved.plan
        shapes = impl._layout(self.model, resident.slots)
        values = self.launch.download(self.saved.values)[:resident.nenv]
        values.flags.writeable = False
        fields = {}
        for source, names, start in ((values, _REAL, 0), (self._header, _IDS, 10)):
            for name in names:
                end = start + prod(shapes[name])
                fields[name] = source[:, start:end].reshape(resident.nenv, *shapes[name])
                start = end
        return _State(resident.nenv, np.dtype(np.float32), **fields)

    def read(self, *, env_ids=None, joint_ids=None, body_ids=None, slot_ids=None):
        from neuron_sim.io.state.batch_view_step import kernel as impl

        resident = self.saved.plan
        rows = impl._indices(env_ids, resident.nenv)
        axes = (impl._indices(joint_ids, self.model.njnt), impl._indices(body_ids, self.model.nbody),
                impl._indices(slot_ids, resident.slots))
        count = max(1, *map(len, axes))
        pairs = resident.read(self.saved, self.launch, env_ids=rows, joint_ids=axes[0], body_ids=axes[1],
                              slot_ids=axes[2])
        widths = impl._view_shapes()
        offsets, width = impl._columns(widths, _REAL)

        def collect(index, columns, dtype):
            if not pairs:
                return np.empty((0, count, columns), dtype)
            array = np.concatenate([self.launch.download(pair[index]) for pair in pairs])
            return array[:len(rows) * count].reshape(len(rows), count, columns)

        values, status = collect(0, width, np.float32), collect(1, 44, np.int32)
        view = impl._metadata(status[:, 0])
        view['env_ids'] = status[:, 0, 43].astype(np.int64)
        view['time'] = values[:, 0, 0].copy()
        for axis, name in enumerate(('joint_ids', 'body_ids', 'slot_ids')):
            view[name] = status[0, :len(axes[axis]), 40 + axis].astype(np.int64) if len(rows) else axes[axis]
        joints, bodies, contacts = map(len, axes)
        for name, base in (('qpos', 10), ('qvel', 17)):
            size = max((impl._width(self.model, name, idx) for idx in axes[0]), default=0) if len(rows) else 0
            view[name] = values[:, :joints, offsets[name]:offsets[name] + size].copy()
            view[name + '_adr'] = status[:, :joints, base:base + size].astype(np.int64)
            view[name + '_valid'] = status[:, :joints, base + 13:base + 13 + size].astype(bool)
        view['body_valid'] = status[:, :bodies, 8].astype(bool)
        view['contact_valid'] = status[:, :contacts, 39].astype(bool)
        view['contact_cand'] = status[:, :contacts, 36].copy()
        view['contact_geom'] = status[:, :contacts, 37:39].copy()
        if 'geom_source' in self.model.arrays:
            # Decomposed meshes: the step stores piece ids; contacts are reported on the MJCF (source) geoms.
            from neuron_sim.contact.wiring.nonconvex_mesh import source_geoms

            view['contact_geom'] = source_geoms(self.model, view['contact_geom'])
        for name in (*BODY_FIELDS, *CONTACT_FIELDS[2:]):
            length = bodies if name in BODY_FIELDS else contacts
            start = offsets[name]
            part = values[:, :length, start:start + prod(widths[name])]
            view[name] = part.reshape(len(rows), length, *widths[name]).copy()
        return view


def snapshot(sim):
    """Return an independent batch-view snapshot; read() uses its device's gather."""
    _check(sim)
    if sim._device == 'trn':
        current = _current(sim)
        launch = _Launch(sim._model, sim._recorder)
        return _DeviceSnapshot(current.plan.snapshot(current, launch), launch)
    return _snapshot(sim._model, sim._data, sim._device)
