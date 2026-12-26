"""Publish an initial frame and every integrated endpoint through the render pose export.

Call enable after initialization, then use Sim.step and read. Use reset here
instead of plain Sim.reset to publish a new generation at the reset endpoint.

The camera poses are refreshed at the endpoint with the centre-of-mass pass of the step: next to randomized
body records (``ns.randomize.Options``) or ``ns.rigid.Options(body_override=...)``, cameras that track a centre
of mass (TRACKCOM, TARGETBODYCOM) follow the per-environment records, as ``sim.forward`` does (``declare``).
"""

from dataclasses import dataclass, replace
from functools import partial
from types import ModuleType

import numpy as np

from neuron_sim import ops
from neuron_sim.ops.operator import Operator
from neuron_sim.runtime import launcher, layout, plan, step_extension
from neuron_sim.runtime.layout import FieldSpec
from neuron_sim.rigid.core.camlight import static as camlight
from neuron_sim.rigid.core.com_pos import static as com_pos
from neuron_sim.rigid.core.kinematics import static as kinematics
from neuron_sim.render.export.render_pose_export import static as exchange
from neuron_sim.types import Binding

OPERATOR = Operator(
    name="step_pose_export",
    summary="Publish an initial frame and every integrated endpoint as retained render poses.",
    reference=(),
    kernel=(),
    static=(),
    host=("BINDING", "declare", "declared", "run", "build", "enable", "reset", "read"),
    device_entry=None,
    status="chip",
    internal=False,
    pattern="host",
)

_REFRESH = (kinematics.BINDING, com_pos.BINDING, camlight.BINDING)
_PORTS = tuple(dict.fromkeys(name for item in _REFRESH for name in item.reads + item.writes))
_OUTPUTS = tuple('pose_' + name for name in exchange.BINDING.writes)
BINDING = Binding('step_pose_export', ('time', *_PORTS, 'pose_reset', *('pose_' + name for name in exchange.STATE)),
                  _OUTPUTS)
_TAGS = ('generation', 'frame', 'pending_frame')


@dataclass(frozen=True)
class _Export(step_extension.StepExtension):
    objects: tuple = ()


@dataclass(frozen=True)
class _Adapter:
    """The pose export of a step that replaces the centre-of-mass pass.

    ``BINDING`` also reads the body records of that pass (``com``), so the endpoint refresh runs it in place of
    ``com_pos``, with the same records as the step.
    """

    BINDING: Binding
    com: Binding

    def run(self, model, data):
        return run(model, data, com=self.com)

    def build(self, model, G=1):
        return build(model, G, com=self.com)


def _provide(binding, module):
    for role in ('reference', 'kernel'):
        if ops.provide(binding.segment, role, module) != module:
            raise ImportError(f'conflicting step adapter: {ops.label(binding.segment, role)}')


def declare(items):
    """The binding of the pose export of a step that declares ``items``; registers its segment.

    Without a centre-of-mass pass among ``items`` this is :data:`BINDING`. With one (randomized body mass,
    centre of mass or inertia, ``ns.rigid.Options(body_override=...)``), the binding has its own segment and also
    reads the body records of that pass, so the cameras that track a centre of mass are published from the
    same centres of mass as the step uses.

    Raises
    ------
    UnsupportedSettingError
        The centre-of-mass pass stores a body record port under another batch field name (also a
        NotImplementedError).
    """
    item = plan.com_pass(items)
    if item is None:
        _provide(BINDING, ops.own_module(__name__))
        return BINDING
    extra = plan.com_records(item, BINDING.reads, 'pose export')
    binding = Binding(f'{BINDING.segment}_{item.binding.segment}', (*BINDING.reads, *extra), _OUTPUTS)
    _provide(binding, _Adapter(binding, item.binding))
    return binding


def _export(model):
    for item in step_extension.declarations(model):
        if isinstance(item, _Export):
            return item
    raise ValueError('pose export is not enabled')


def declared(model):
    """The binding of the pose export ``model`` declares on devices "cpu" and "simulator", or None."""
    prefix = BINDING.segment + '_'
    return next((item.binding for item in step_extension.declarations(model) if isinstance(item, _Export)
                 and (item.binding == BINDING or (item.binding.segment.startswith(prefix)
                                                  and item.binding.writes == _OUTPUTS))), None)


def _objects(model):
    return _export(model).objects


def _encode(name, value):
    """Step extension integer fields are int32; retain both words of signed tags."""
    if name in _TAGS:
        return np.ascontiguousarray(value).view(np.int32).reshape(*value.shape, 2)
    if name == 'front':
        return value.astype(np.int32)
    return value


def _decode(name, value):
    if name in _TAGS:
        return value.view(np.int64)[..., 0]
    if name == 'front':
        return value.astype(np.int64)
    return value


def _publish(model, data, device, execute, com=com_pos.BINDING):
    objects = _objects(model)
    state = exchange.RenderPoseState(objects, **{
        name: _decode(name, getattr(data, 'pose_' + name)) for name in exchange.STATE})
    reset_ids = np.flatnonzero(data.pose_reset)
    if not reset_ids.size:
        if np.any(state.frame == np.iinfo(np.int64).max):
            raise OverflowError('pose frame exhausted')
        frame, generation = state.frame + 1, state.generation
    else:
        frame, generation = state.frame.copy(), state.generation.copy()
        frame[reset_ids] = 0
        generation[reset_ids] += 1
    refreshed = data
    # ``com`` is the centre-of-mass pass of the step: com_pos, or the pass of the declared body records
    for item in ((kinematics.BINDING, com, camlight.BINDING) if model.ncam else _REFRESH[:1]):
        refreshed = launcher.run_segment(model, refreshed, item.segment, device=device)
    entry = exchange.make_exchange(model, refreshed, state, frame, generation, reset_ids=reset_ids)
    result = execute(entry)
    return data.replace(**{'pose_' + name: _encode(name, getattr(result, name))
                           for name in exchange.BINDING.writes})


def run(model, data, *, com=com_pos.BINDING):
    from neuron_sim.render.export.render_pose_export import reference as render_pose_export

    return _publish(model, data, 'reference', lambda entry: render_pose_export.run(model, entry), com)


def build(model, G=1, *, com=com_pos.BINDING):
    from neuron_sim.runtime import conv as _conv
    from neuron_sim.render.export.render_pose_export import kernel as render_pose_export

    keys = [(obj.kind, obj.model_id) for obj in _objects(model)]
    kernel = render_pose_export.build(model, G, keys=keys)

    def advance(data, launch):
        return _publish(model, data, 'sim', lambda entry: kernel.run(entry, lambda *args: launch(kernel, *args)),
                        com)

    return _conv.LocalPlan(advance)


def _scratch(name):
    return 'pose_refresh_' + name


def _resident_leaf(binding, path, reset_only, model, G=1):
    from neuron_sim.render.export import pose_export_resident

    if G != 1:
        raise ValueError('resident pose export requires G=1')
    keys = [(obj.kind, obj.model_id) for obj in _objects(model)]
    program = pose_export_resident.build(model, keys=keys, reset_only=reset_only).program
    leaf = next(step for step in program.steps if step.path == path)
    names = {value: _scratch(value) for value in program.slots}
    names.update({value: port for port, value in program.commits.items()})
    inputs = tuple(names.get(value, value) for value in leaf.inputs.values())
    outputs = tuple(names[value] for value in leaf.outputs.values())
    return replace(leaf.kernel, segment=binding.segment, reads=binding.reads, writes=binding.writes,
                   input_names=inputs, output_names=outputs)


def _register(binding, path, reset_only=False):
    _register_build(binding, partial(_resident_leaf, binding, path, reset_only))


def _register_build(binding, build):
    module = ModuleType(ops.label(binding.segment, 'kernel'))
    module.BINDING = binding
    module.build = build
    if getattr(ops.provide(binding.segment, 'kernel', module), 'BINDING', None) != binding:
        raise ImportError(f'conflicting step adapter: {module.__name__}')


def _com_names(com):
    """Port renames of the refresh leaf of the centre-of-mass pass ``com`` on trn: ``(inputs, outputs)``.

    It reads the kinematics poses of the refresh (their scratch fields) and the body records under their own
    names. It writes scratch fields; its ``xipos`` gets a field of its own, since the kinematics leaf of the
    refresh writes ``xipos`` too.
    """
    def source(port):
        return _scratch(port) if port in com_pos.BINDING.reads else port

    def target(port):
        return _scratch(f'{com.segment}_{port}') if port in plan.COM_POS_EXTRA else _scratch(port)

    return source, target


def _com_leaf(binding, com, model, G=1):
    """The resident kernel of the centre-of-mass pass ``com`` on the ports of the refresh leaf ``binding``."""
    if G != 1:
        raise ValueError('resident pose export requires G=1')
    source, target = _com_names(com)
    kernel = (launcher._implementation(model, com.segment) or ops.locate(com.segment, 'kernel')).build(model, G=1)
    reads = kernel.reads if kernel.input_names is None else kernel.input_names
    writes = kernel.writes if kernel.output_names is None else kernel.output_names
    return replace(kernel, segment=binding.segment, reads=binding.reads, writes=binding.writes,
                   input_names=tuple(map(source, reads)), output_names=tuple(map(target, writes)))


def _resident_items(model, nenv, keys, com=None):
    """The pose export items on trn: ``(items, initial arrays, objects)``.

    One refresh leaf per kinematics, centre-of-mass and camera stage of the resident program, then the
    publication. With a centre-of-mass pass ``com`` declared (randomized or overridden body records), that
    pass runs in place of the program's ``com_pos`` leaf, reading the same records as the step.
    """
    from neuron_sim.render.export import pose_export_resident

    resident = pose_export_resident.build(model, keys=keys)
    fields = layout.table(model)
    items = []
    for leaf in resident.program.steps[:-1]:
        kernel = leaf.kernel
        if com is not None and leaf.path == com_pos.BINDING.segment:
            source, target = _com_names(com)
            binding = Binding(_scratch(com.segment), tuple(map(source, com.reads)), tuple(map(target, com.writes)))
            specs = tuple(FieldSpec(target(name), fields[name].shape, 'real', 'advance', target(name))
                          for name in com.writes)
            _register_build(binding, partial(_com_leaf, binding, com))
            items.append(step_extension.StepExtension(binding, 'advance', specs))
            continue
        reads = kernel.reads if leaf.path == 'kinematics' else tuple(map(_scratch, kernel.reads))
        binding = Binding(_scratch(leaf.path), reads, tuple(map(_scratch, kernel.writes)))
        specs = tuple(FieldSpec(_scratch(name), fields[name].shape, 'real', 'advance', _scratch(name))
                      for name in kernel.writes)
        _register(binding, leaf.path)
        items.append(step_extension.StepExtension(binding, 'advance', specs))
    initial = resident.initial_state(nenv)
    specs = [FieldSpec(name, value.shape[1:], 'int' if value.dtype.kind == 'i' else 'real', 'advance', name)
             for name, value in initial.items()]
    sources = tuple(map(_scratch, exchange.SOURCES[1:]))
    if not any(obj.kind == 'cam' for obj in resident.objects):
        for name in exchange.SOURCES[-2:]:
            specs.append(FieldSpec(_scratch(name), fields[name].shape, 'real', 'advance', _scratch(name)))
    reads = ('time', 'pose_reset', *('pose_' + name for name in exchange.STATE), *sources)
    binding = Binding('step_pose_publish', reads, _OUTPUTS)
    _register(binding, 'publish')
    items.append(_Export(binding, 'advance', tuple(specs), objects=resident.objects))
    return tuple(items), initial, resident.objects


def _items(model):
    """The declared pose export items: the publication and, on trn, its refresh leaves."""
    prefix = _scratch('')
    return tuple(item for item in step_extension.declarations(model)
                 if isinstance(item, _Export) or item.binding.segment.startswith(prefix))


def _endpoint(sim, reset_only=False, items=None):
    """Run the pose export items once on trn (``items``, default every declared one), not the other extensions."""
    launcher.set_recorder(sim._recorder)
    own = _items(sim._model) if items is None else tuple(items)
    for item in step_extension.declarations(sim._model):
        if not any(item is mine for mine in own):
            continue
        binding = item.binding
        if reset_only and isinstance(item, _Export):
            binding = replace(binding, segment='step_pose_reset')
            _register(binding, 'publish', True)
            item = replace(item, binding=binding)
        step = plan.Step('extension', binding.segment, 'integrate', 'advance', item)
        ports = launcher._resident_kernel(sim._model, sim._data, binding)
        launcher._run_extension(sim._model, sim._data, step, {}, False, ports)


def _enable_resident(sim, keys):
    com = plan.com_pass(step_extension.declarations(sim._model))
    if com is not None:
        # the refresh leaf reads the body records by their port names, as on the host (``declare``)
        plan.com_records(com, BINDING.reads, 'pose export')
    items, initial, _ = _resident_items(sim._model, sim._data.nenv, keys, None if com is None else com.binding)
    step_extension.enable(sim, *items, **initial)
    _endpoint(sim)


def enable(sim, keys=None):
    """Select unique (kind, model_id) pairs in publication order; default all."""
    if sim._device == 'trn':
        return _enable_resident(sim, keys)
    state = exchange.initial_state(sim._model, sim._data, keys)
    specs = [FieldSpec('pose_reset', (), 'bool', 'advance', 'pose_reset')]
    for name in exchange.BINDING.writes:
        if name == 'updated':
            shape, kind = (), 'bool'
        else:
            source = name.replace('render_', 'pending_')
            shape = getattr(state, source).shape[1:]
            if name in _TAGS:
                shape = (*shape, 2)
            kind = 'int' if name in _TAGS or name == 'front' else 'real'
        port = 'pose_' + name
        zero = -1 if name in ('frame', 'pending_frame') else 0
        specs.append(FieldSpec(port, shape, kind, 'advance', port, zero=zero))
    binding = declare(step_extension.declarations(sim._model))
    item = _Export(binding, 'advance', tuple(specs), objects=state.objects)
    step_extension.enable(sim, item)
    sim._data = launcher.run_segment(sim._model, sim._data, binding.segment, device=sim._device)


def _history(model):
    """Declared pose fields that a reset keeps: the publication history (``pose_reset`` is an input)."""
    item = next(item for item in step_extension.declarations(model) if isinstance(item, _Export))
    return tuple(spec.name for spec in item.state if spec.name != 'pose_reset')


def reset(sim, env_ids=None, **values):
    """Reset selected rows and publish frame zero only for those rows.

    ``Sim.reset`` restores every declared field; the pose history is kept here (the generation of a
    reset row counts up), every other declared field, other topics' included, is restored.
    """
    _objects(sim._model)
    ids = sim._env_ids(env_ids)
    kept = _history(sim._model)
    if sim._device == 'trn':
        storage = sim._data.spare['reset']
        sim._data.spare['reset'] = {name: value for name, value in storage.items() if name not in kept}
        try:
            sim.reset(ids, **values)
        finally:
            sim._data.spare['reset'] = storage
        if ids.size:
            sim.write(ids, pose_reset=np.ones(ids.size, np.int32))
            try:
                _endpoint(sim, reset_only=True)
            finally:
                sim.write(ids, pose_reset=np.zeros(ids.size, np.int32))
        return
    history = {name: getattr(sim._data, name)[ids].copy() for name in kept}
    sim.reset(ids, **values)
    for name, value in history.items():
        getattr(sim._data, name)[ids] = value
    if ids.size:
        mask = np.zeros(sim._data.nenv, bool)
        mask[ids] = True
        batch = sim._data.replace(pose_reset=mask)
        segment = _export(sim._model).binding.segment
        result = launcher.run_segment(sim._model, batch, segment, device=sim._device)
        sim._data = result.replace(pose_reset=sim._data.pose_reset)


def read(sim, env_ids=None):
    """Return a detached RenderPoseFrame in the requested environment order."""
    from neuron_sim.render.export.render_pose_export.reference import RenderPoseFrame

    objects = _objects(sim._model)
    ids = sim._env_ids(env_ids)
    names = ('generation', 'frame', 'updated', 'render_time', 'render_xpos', 'render_xmat')
    if sim._device == 'trn':
        values = sim.read(*('pose_' + name for name in names), env_ids=ids)
        for tag in ('pose_generation', 'pose_frame'):
            values[tag] = values[tag].astype(np.int64) @ np.array([1, 1 << 16, 1 << 32, 1 << 48], np.int64)
        values['pose_updated'] = values['pose_updated'].astype(bool)
        return RenderPoseFrame(objects, *(values['pose_' + name] for name in names))
    return RenderPoseFrame(objects, *(_decode(name, getattr(sim._data, 'pose_' + name))[ids] for name in names))
